"""AI VIEW LIVE - overlay "AI view" per video in auto.

  python aiview.py cameras
  python aiview.py calibrate --source 1
  python aiview.py live --source 1 [--record]
  python aiview.py process clip.mp4 [-o out.mp4]
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # before cv2 is imported
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # faster webcam open

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from aiview.pipeline import DEFAULT_CONFIG, ROOT, Pipeline, load_config
from aiview.sources import FrameSource, expand_inputs, list_cameras
from aiview.speed import SpeedConfig, SpeedEstimator
from aiview.stream import PhoneFeed, StreamServer, load_or_create_token
from aiview.tailscale import TailscaleError, TailscaleServe
from aiview.writer import FfmpegWriter, RealtimeRecorder

WINDOW = "AI VIEW LIVE"
PHONE_SOURCES = {"phone", "iphone", "safari"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _privacy_guard(pipe: Pipeline, no_blur: bool) -> bool:
    """True if saving video is allowed."""
    if no_blur or pipe.safe_to_save:
        return True
    print("ERRORE: la sfocatura delle targhe non è attiva, quindi non salvo video.")
    if pipe.privacy.plates_error:
        print("  motivo:", pipe.privacy.plates_error)
    print("  Risolvi il problema oppure usa --no-blur (sconsigliato se pubblichi il video).")
    return False


# ---------------------------------------------------------- phone as camera
def _is_phone(spec) -> bool:
    return str(spec).strip().lower() in PHONE_SOURCES


class PhoneLink:
    """iPhone camera through Safari: local server + HTTPS address from Tailscale."""

    def __init__(self, cfg, port: int | None = None):
        scfg, pcfg = cfg.get("stream", {}), cfg.get("phone", {})
        self.feed = PhoneFeed()
        self.server = StreamServer(port or int(scfg.get("port", 8080)),
                                   scfg.get("quality", 70), scfg.get("max_width", 960),
                                   token=load_or_create_token(ROOT / ".stream_token"),
                                   host="127.0.0.1",  # only reachable through tailscale serve
                                   phone=self.feed, phone_cfg=pcfg)
        try:
            self.ts = TailscaleServe(self.server.port, int(pcfg.get("https_port", 443)))
        except BaseException:
            self.server.close()
            raise
        self.url = f"{self.ts.url}?k={self.server.token}"

    def close(self) -> None:
        self.ts.close()
        self.server.close()


def _open_phone(cfg, port=None) -> PhoneLink | None:
    try:
        return PhoneLink(cfg, port)
    except OSError as e:
        print(f"ERRORE: la porta locale è occupata ({e}). Usa --port con un altro numero.")
    except TailscaleError as e:
        print("ERRORE:", e)
        print("Safari dà la fotocamera solo a pagine https, che qui arrivano da Tailscale.")
    return None


def _print_phone_help(link: PhoneLink) -> None:
    print("\nSull'iPhone, con Tailscale acceso, apri in Safari (o inquadra il QR nella finestra):")
    print("  ", link.url)
    print("Quando Safari chiede la fotocamera, consenti.\n")


def _phone_wait_screen(url: str, w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), (18, 14, 10), np.uint8)
    qr = cv2.QRCodeEncoder.create().encode(url)
    side = 380
    qr = cv2.resize(qr, (side, side), interpolation=cv2.INTER_NEAREST)
    x0, y0, pad = 70, (h - side) // 2, 24
    cv2.rectangle(img, (x0 - pad, y0 - pad), (x0 + side + pad, y0 + side + pad), (255, 255, 255), -1)
    img[y0:y0 + side, x0:x0 + side] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    tx, font = x0 + side + 80, cv2.FONT_HERSHEY_SIMPLEX
    lines = [("AI VIEW // LIVE", 1.1, (255, 220, 120), 2),
             ("", 0.5, None, 1),
             ("Inquadra il codice con la Fotocamera dell'iPhone", 0.7, (235, 235, 235), 1),
             ("oppure apri in Safari:", 0.7, (235, 235, 235), 1),
             (url, 0.6, (120, 255, 200), 1),
             ("", 0.5, None, 1),
             ("Tailscale deve essere acceso sull'iPhone.", 0.6, (170, 170, 170), 1),
             ("Consenti la fotocamera quando Safari lo chiede.", 0.6, (170, 170, 170), 1),
             ("", 0.5, None, 1),
             ("In attesa dell'iPhone...", 0.8, (80, 200, 255), 2)]
    y = h // 2 - 150
    for text, scale, color, thick in lines:
        if text:
            cv2.putText(img, text, (tx, y), font, scale, color, thick, cv2.LINE_AA)
        y += int(46 * max(scale, 0.6))
    return img


# --------------------------------------------------------------------- cameras
def cmd_cameras(args):
    cams = list_cameras(args.max)
    if not cams:
        print("Nessuna telecamera trovata.")
        return 1
    print(f"{'SORGENTE':<10} {'RISOLUZIONE':<12} NOME")
    for c in cams:
        res = f"{c['width']}x{c['height']}" if c["ok"] else "non va"
        print(f"{c['source']:<10} {res:<12} {c['name']}")
    phone = next((c for c in cams if c["ok"] and re.search(r"droidcam|camo|iphone", c["name"] or "", re.I)), None)
    if phone:
        print(f"\niPhone trovato:  python aiview.py live --source {phone['source']}")
    else:
        print("\nUsa la colonna SORGENTE con:  python aiview.py live --source <SORGENTE>")
    print("(risoluzione predefinita: il live chiede quella di config.yaml, es. 1280x720)")
    return 0


# ------------------------------------------------------------------- calibrate
def _update_camera_section(path: Path, values: dict) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_cam = False
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):
            in_cam = line.startswith("camera:")
            continue
        if not in_cam:
            continue
        m = re.match(r"^(\s+)(\w+):(\s*)([^#\n]*?)(\s*#.*)?(\r?\n)?$", line)
        if m and m.group(2) in values:
            v = values[m.group(2)]
            new_val = f"{v:.3f}" if isinstance(v, float) else str(v)
            pad = m.group(5) or ""
            lines[i] = f"{m.group(1)}{m.group(2)}:{m.group(3) or ' '}{new_val}{pad}{m.group(6) or ''}"
    path.write_text("".join(lines), encoding="utf-8")


def _phone_still(cfg) -> np.ndarray | None:
    """One frame from the phone camera, taken after it has been streaming for a
    moment (auto-exposure settled)."""
    link = _open_phone(cfg)
    if link is None:
        return None
    _print_phone_help(link)
    wait_img = _phone_wait_screen(link.url)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    frame, first = None, None
    try:
        while True:
            ok, f, _ = link.feed.read()
            if ok:
                frame = f
                first = first or time.monotonic()
                link.server.publish(f)  # the phone page shows what the PC receives
                view = f.copy()
                cv2.putText(view, "Ricevo dall'iPhone...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (80, 200, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, view)
                if time.monotonic() - first > 2.0:
                    return frame
            elif not link.feed.connected:
                first = None
                cv2.imshow(WINDOW, wait_img)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
    except KeyboardInterrupt:
        return None
    finally:
        link.close()


def cmd_calibrate(args, cfg):
    frame = None
    if _is_phone(args.source):
        frame = _phone_still(cfg)
    else:
        src = FrameSource(args.source, cfg.get("live", {}).get("width"), cfg.get("live", {}).get("height"))
        if src.is_file:
            src.cap.set(cv2.CAP_PROP_POS_MSEC, args.at * 1000)
            ok, frame, _ = src.read()
        else:
            for _ in range(20):  # let auto-exposure settle
                ok, f, _ = src.read()
                if ok:
                    frame = f
        src.release()
    if frame is None:
        print("Nessun frame dalla sorgente.")
        return 1

    cam = dict(cfg.get("camera", {}))
    sp = cfg.get("speed", {})
    h, w = frame.shape[:2]
    state = {"horizon": cam.get("horizon_frac", 0.45), "hood": cam.get("hood_frac", 0.9)}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["horizon"] = y / h
        elif ev == cv2.EVENT_RBUTTONDOWN:
            state["hood"] = y / h

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(w, 1280), int(min(w, 1280) * h / w))
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("Clic SINISTRO sull'orizzonte (dove la strada piatta sparisce),")
    print("clic DESTRO sul bordo del cofano/cruscotto. INVIO = salva, ESC = annulla.")
    while True:
        view = frame.copy()
        est = SpeedEstimator(SpeedConfig.from_dict(
            {**cam, "horizon_frac": state["horizon"], "hood_frac": state["hood"]}, sp))
        est._geometry(est.cfg.proc_width, int(round(h * est.cfg.proc_width / w)))
        roi = cv2.resize(est._roi, (w, h), interpolation=cv2.INTER_NEAREST)
        green = view.copy()
        green[roi > 0] = (0, 200, 0)
        cv2.addWeighted(green, 0.3, view, 0.7, 0, dst=view)
        yh, yd = int(state["horizon"] * h), int(state["hood"] * h)
        cv2.line(view, (0, yh), (w, yh), (255, 255, 0), 2)
        cv2.line(view, (0, yd), (w, yd), (0, 140, 255), 2)
        cv2.putText(view, "ORIZZONTE (clic sx)", (10, max(20, yh - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(view, "COFANO (clic dx)", (10, max(20, yd - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
        cv2.putText(view, "Verde = strada usata per la velocita'. INVIO salva, ESC annulla",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(WINDOW, view)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            cv2.destroyAllWindows()
            print("Annullato.")
            return 1
        if k in (13, 10):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 1
    cv2.destroyAllWindows()

    def ask(label, cur):
        s = input(f"{label} [{cur}]: ").strip().replace(",", ".")
        return float(s) if s else float(cur)

    height = ask("Altezza dell'iPhone dalla strada in metri", cam.get("camera_height_m", 1.25))
    fov = ask("Campo visivo orizzontale in gradi", cam.get("hfov_deg", 68.0))
    vals = {"horizon_frac": round(state["horizon"], 3), "hood_frac": round(state["hood"], 3),
            "camera_height_m": float(height), "hfov_deg": float(fov)}
    _update_camera_section(Path(args.config), vals)
    print("Salvato in", args.config, vals)
    return 0


# ------------------------------------------------------------------------ live
def cmd_live(args, cfg):
    live = cfg.get("live", {})
    out_cfg = cfg.get("output", {})
    phone = _is_phone(args.source)
    link = server = None
    if phone:  # the iPhone is camera and screen, through Safari
        link = _open_phone(cfg, args.port)
        if link is None:
            return 1
        src, server = link.feed, link.server
        pcfg = cfg.get("phone", {})
        up_w = int(pcfg.get("upload_width", 1280))
        size0 = up_w, up_w * 9 // 16
    else:
        src = FrameSource(args.source, live.get("width"), live.get("height"))
        size0 = int(live.get("width", 1280)), int(live.get("height", 720))
    cloud = None
    if phone:  # Claude refines the cards shown on the phone; the CLOUD button switches it on/off
        from aiview.cloud import CloudRecognizer
        cloud = CloudRecognizer(cfg.get("cloud", {}) or {})  # nothing is sent while it is off
    pipe = Pipeline(cfg, blur=not args.no_blur, cloud=cloud,
                    weather=phone and bool(cfg.get("phone", {}).get("weather", True)))
    if phone:  # the phone asks for these directly
        server.gallery = pipe.scene.gallery_list
        server.crop = pipe.scene.crop
        server.on_gps = pipe.scene.set_gps
    print("Avvio dei modelli...")
    pipe.warmup(*size0)

    if phone:
        _print_phone_help(link)
    elif args.serve:
        scfg = cfg.get("stream", {})
        port = args.port or int(scfg.get("port", 8080))
        try:
            server = StreamServer(port, scfg.get("quality", 70), scfg.get("max_width", 960),
                                  token=load_or_create_token(ROOT / ".stream_token"),
                                  host=args.host or "0.0.0.0")
        except OSError as e:
            print(f"ERRORE: la porta {port} è occupata ({e}). Usa --port con un altro numero.")
            src.release()
            return 1
        print("\nApri sull'iPhone (Safari, stessa rete Wi-Fi o hotspot):")
        for u in server.urls():
            print("  ", u)
        print("Se Windows chiede di consentire Python sulle reti private, consenti.\n")

    show = not args.no_window
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("Privacy:", pipe.privacy_state, "| tasti: q esci, r registra, h HUD, s screenshot")
    else:
        print("Privacy:", pipe.privacy_state, "| senza finestra: Ctrl+C per uscire")
    wait_img = _phone_wait_screen(link.url) if phone else None

    state = {"recorder": None, "want_record": args.record}

    def toggle_record():
        rec = state["recorder"]
        if rec is None:
            state["want_record"] = True
        else:
            rec.close()
            print("Registrazione salvata:", rec.path)
            state["recorder"] = None

    def screenshot(img):
        sdir = ROOT / live.get("screenshot_dir", "screenshots")
        sdir.mkdir(parents=True, exist_ok=True)
        p = sdir / f"aiview_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(p), img)
        print("Screenshot:", p)

    fps = None
    last = None
    last_img = None
    seen_breaks = 0
    try:
        while True:
            ok, frame, t = src.read()
            img = None
            if not ok:
                if not phone:
                    print("Sorgente terminata o disconnessa.")
                    break
                # phone: nothing new yet. Keep the window alive; after a while show the QR.
                if not src.connected:
                    img = wait_img
                    fps = last = None
            else:
                if phone and src.discontinuities != seen_breaks:
                    # page reloaded or phone paused: start tracking and speed afresh
                    seen_breaks = src.discontinuities
                    pipe.reset()
                    fps = last = None
                now = time.perf_counter()
                if last is not None and now > last:
                    dt = now - last
                    fps = 1 / dt if fps is None else fps + 0.1 * (1 / dt - fps)
                last = now

            if ok and state["want_record"] and state["recorder"] is None:
                state["want_record"] = False
                if _privacy_guard(pipe, args.no_blur):
                    rdir = ROOT / live.get("record_dir", "recordings")
                    path = rdir / f"aiview_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    h, w = frame.shape[:2]
                    state["recorder"] = RealtimeRecorder(
                        path, w, h, float(live.get("record_fps", 30)),
                        encoder=out_cfg.get("encoder", "auto"),
                        quality=int(out_cfg.get("quality", 20)) + 2)
                    print("REC ->", path)

            if ok:
                recording = state["recorder"] is not None
                res = pipe.process(frame, t, fps=fps, recording=recording, with_state=phone,
                                   render=not phone or show or recording)
                img = last_img = res.image
                if recording:
                    state["recorder"].write(img, t)
                if phone:  # the phone draws everything itself: send it the analysis
                    src.set_result(src.current_id, _phone_payload(pipe, res, frame, fps, args.no_blur))
                elif server is not None:
                    server.publish(img)

            if server is not None:
                while not server.commands.empty():
                    c = server.commands.get()
                    if c == "rec":
                        toggle_record()
                    elif c == "hud":
                        pipe.hud.visible = not pipe.hud.visible
                    elif c == "shot" and last_img is not None:
                        screenshot(last_img)
                    elif c in ("cloud_on", "cloud_off") and pipe.scene.cloud is not None:
                        pipe.scene.cloud.set_on(c == "cloud_on")

            if show:
                if img is not None:
                    cv2.imshow(WINDOW, img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("r"):
                    toggle_record()
                elif k == ord("h"):
                    pipe.hud.visible = not pipe.hud.visible
                elif k == ord("s") and last_img is not None:
                    screenshot(last_img)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        print("\nInterrotto.")
    finally:
        if state["recorder"] is not None:
            state["recorder"].close()
            print("Registrazione salvata:", state["recorder"].path)
        if link is not None:
            link.close()
        else:
            if server is not None:
                server.close()
            src.release()
        pipe.close()
        if show:
            cv2.destroyAllWindows()
    return 0


def _phone_payload(pipe: Pipeline, res, frame: np.ndarray, fps, no_blur: bool) -> bytes:
    """Analysis of one phone frame, as the phone page expects it. Boxes and
    blur areas are fractions of the frame, so the phone can map them onto its
    own (bigger) camera picture."""
    h, w = frame.shape[:2]
    blur = [[round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]
            for x1, y1, x2, y2 in res.regions]
    payload = dict(res.state or {})
    payload.update({"w": w, "h": h, "blur": blur,
                    "fps": round(fps, 1) if fps else None,
                    "priv": pipe.privacy_state,
                    "save_ok": bool(no_blur or pipe.safe_to_save)})
    if pipe.scene.cloud is not None:
        payload["cloud"] = pipe.scene.cloud.state()
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# --------------------------------------------------------------------- process
def _creation_time(path: Path) -> datetime | None:
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                            "-of", "default=nw=1:nk=1", str(path)],
                           capture_output=True, text=True, timeout=15)
        s = p.stdout.strip()
        if s:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def cmd_process(args, cfg):
    from tqdm import tqdm

    inputs = expand_inputs(args.input)
    if not inputs or not inputs[0].exists():
        print("Nessun video trovato in", args.input)
        return 1
    out_cfg = cfg.get("output", {})
    pipe = Pipeline(cfg, blur=not args.no_blur)
    if not _privacy_guard(pipe, args.no_blur):
        return 2

    for inp in inputs:
        if args.output and len(inputs) == 1 and Path(args.output).suffix:
            out = Path(args.output)
        else:
            out_dir = Path(args.output) if args.output else inp.parent
            out = out_dir / f"{inp.stem}_aiview.mp4"
        src = FrameSource(str(inp))
        ok, frame, t = src.read()
        if not ok:
            print("Impossibile leggere", inp)
            continue
        h, w = frame.shape[:2]
        start = _creation_time(inp)
        writer = FfmpegWriter(out, w, h, src.fps, audio_from=inp,
                              encoder=out_cfg.get("encoder", "auto"),
                              quality=int(out_cfg.get("quality", 20)))
        pipe.reset()
        total = src.frame_count or None
        if args.seconds and total:
            total = min(total, int(args.seconds * src.fps))
        bar = tqdm(total=total, desc=inp.name, unit="fr")
        t_start = time.perf_counter()
        n = 0
        try:
            while ok:
                if args.seconds and t > args.seconds:
                    break
                clock = (start + timedelta(seconds=t)).strftime("%H:%M:%S") if start else None
                res = pipe.process(frame, t, fps=src.fps, recording=False, clock=clock)
                writer.write(res.image)
                if args.preview:
                    cv2.imshow(WINDOW, res.image)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
                n += 1
                bar.update(1)
                ok, frame, t = src.read()
        finally:
            bar.close()
            src.release()
            writer.close()
        el = time.perf_counter() - t_start
        print(f"-> {out}  ({n} frame, {n / max(el, 1e-6):.1f} fps di elaborazione)")
    if args.preview:
        cv2.destroyAllWindows()
    return 0


# ------------------------------------------------------------------------ main
# ----------------------------------------------------------------------- bench
def cmd_bench(args, cfg):
    """Serve the benchmark page: the iPhone runs the models by itself in Safari."""
    from aiview.webmodels import BenchLog, prepare
    print("Preparo i modelli per l'iPhone (la prima volta servono alcuni minuti)...")
    try:
        manifest = prepare()
    except Exception as e:  # network, export...
        print("ERRORE nel preparare i modelli:", e)
        return 1
    results = BenchLog(ROOT / "bench_results")

    def on_result(rep: dict) -> None:
        try:
            results.add(rep)
        except OSError as e:  # disk full, file locked...
            print("ERRORE nel salvare i risultati:", e)

    scfg, pcfg = cfg.get("stream", {}), cfg.get("phone", {})
    try:
        server = StreamServer(args.port or int(scfg.get("port", 8080)),
                              token=load_or_create_token(ROOT / ".stream_token"),
                              host="127.0.0.1", bench={"manifest": manifest, "on_result": on_result})
    except OSError as e:
        print(f"ERRORE: la porta locale è occupata ({e}). Usa --port con un altro numero.")
        return 1
    try:
        ts = TailscaleServe(server.port, int(pcfg.get("https_port", 443)))
    except TailscaleError as e:
        server.close()
        print("ERRORE:", e)
        return 1
    print("\nSull'iPhone, con Tailscale acceso, apri in Safari:")
    print("  ", f"{ts.url}bench?k={server.token}")
    mb = sum(m["bytes"] for m in manifest if m.get("on")) / 1e6
    print(f"I modelli si scaricano sull'iPhone una volta sola (circa {mb:.0f} MB con quelli già spuntati: meglio col Wi-Fi).")
    print("Ogni risultato arriva qui da solo, appena pronto. Ctrl+C per uscire.\n")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        ts.close()
        server.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI VIEW LIVE - overlay AI per video in auto")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="file di configurazione")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cameras", help="elenca le telecamere (trova l'indice dell'iPhone)")
    p.add_argument("--max", type=int, default=6)

    p = sub.add_parser("calibrate", help="imposta orizzonte, cofano, altezza e FOV")
    p.add_argument("--source", required=True,
                   help="'phone' (iPhone in Safari), indice camera, file video o URL")
    p.add_argument("--at", type=float, default=1.0, help="secondo del video da usare")

    p = sub.add_parser("live", help="overlay in tempo reale")
    p.add_argument("--source", default="0",
                   help="'phone' = fotocamera dell'iPhone in Safari (via Tailscale), "
                        "oppure indice camera (es. msmf:1 per DroidCam), o URL rtsp/http")
    p.add_argument("--record", action="store_true", help="inizia subito a registrare")
    p.add_argument("--no-blur", action="store_true", help="disattiva la sfocatura privacy")
    p.add_argument("--serve", action="store_true",
                   help="manda il video con l'overlay al telefono (Safari) sulla rete locale")
    p.add_argument("--port", type=int, help="porta locale del server (default da config.yaml, 8080)")
    p.add_argument("--host",
                   help="indirizzo su cui ascoltare per --serve (default: tutte le reti; "
                        "con --source phone sempre 127.0.0.1)")
    p.add_argument("--no-window", action="store_true",
                   help="nessuna finestra sul PC (si guarda solo dal telefono); Ctrl+C per uscire")

    p = sub.add_parser("process", help="elabora clip registrate in MP4 con overlay")
    p.add_argument("input", help="file video o cartella")
    p.add_argument("-o", "--output", help="file o cartella di uscita")
    p.add_argument("--seconds", type=float, help="elabora solo i primi N secondi")
    p.add_argument("--preview", action="store_true", help="mostra l'anteprima durante l'elaborazione")
    p.add_argument("--no-blur", action="store_true", help="disattiva la sfocatura privacy")

    p = sub.add_parser("bench", help="prova se l'iPhone ce la fa da solo (modelli in Safari, senza PC)")
    p.add_argument("--port", type=int, help="porta locale del server (default da config.yaml, 8080)")

    args = ap.parse_args(argv)
    if args.cmd == "cameras":
        return cmd_cameras(args)
    cfg = load_config(args.config)
    return {"calibrate": cmd_calibrate, "live": cmd_live, "process": cmd_process,
            "bench": cmd_bench}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
