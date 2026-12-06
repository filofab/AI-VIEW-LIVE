"""AI VIEW LIVE - overlay "AI view" per video in auto.

  python aiview.py cameras
  python aiview.py calibrate --source 1
  python aiview.py live --source 1 [--record]
  python aiview.py process clip.mp4 [-o out.mp4]
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # before cv2 is imported

import argparse
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from aiview.pipeline import DEFAULT_CONFIG, ROOT, Pipeline, load_config
from aiview.sources import FrameSource, expand_inputs, list_cameras
from aiview.speed import SpeedConfig, SpeedEstimator
from aiview.writer import FfmpegWriter, RealtimeRecorder

WINDOW = "AI VIEW LIVE"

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


# --------------------------------------------------------------------- cameras
def cmd_cameras(args):
    cams = list_cameras(args.max)
    if not cams:
        print("Nessuna telecamera trovata.")
        return 1
    print(f"{'IDX':<4} {'RISOLUZIONE':<12} {'FPS':<6} NOME")
    for c in cams:
        res = f"{c['width']}x{c['height']}" if c["ok"] else "(no frame)"
        print(f"{c['index']:<4} {res:<12} {c['fps']:<6.1f} {c['name']}")
    print("\nUsa l'indice dell'iPhone con:  python aiview.py live --source <IDX>")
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


def cmd_calibrate(args, cfg):
    src = FrameSource(args.source, cfg.get("live", {}).get("width"), cfg.get("live", {}).get("height"))
    frame = None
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
    src = FrameSource(args.source, live.get("width"), live.get("height"))
    pipe = Pipeline(cfg, blur=not args.no_blur)
    print("Avvio dei modelli...")
    pipe.warmup(int(live.get("width", 1280)), int(live.get("height", 720)))
    print("Privacy:", pipe.privacy_state, "| tasti: q esci, r registra, h HUD, s screenshot")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    recorder = None
    want_record = args.record
    fps = None
    last = time.perf_counter()
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                print("Sorgente terminata o disconnessa.")
                break
            now = time.perf_counter()
            dt = now - last
            last = now
            if dt > 0:
                fps = 1 / dt if fps is None else fps + 0.1 * (1 / dt - fps)

            if want_record and recorder is None:
                want_record = False
                if _privacy_guard(pipe, args.no_blur):
                    rdir = ROOT / live.get("record_dir", "recordings")
                    path = rdir / f"aiview_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    h, w = frame.shape[:2]
                    recorder = RealtimeRecorder(path, w, h, float(live.get("record_fps", 30)),
                                                encoder=out_cfg.get("encoder", "auto"),
                                                quality=int(out_cfg.get("quality", 20)) + 2)
                    print("REC ->", path)

            res = pipe.process(frame, t, fps=fps, recording=recorder is not None)
            if recorder is not None:
                recorder.write(res.image, t)
            cv2.imshow(WINDOW, res.image)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                if recorder is None:
                    want_record = True
                else:
                    recorder.close()
                    print("Registrazione salvata:", recorder.path)
                    recorder = None
            elif k == ord("h"):
                pipe.hud.visible = not pipe.hud.visible
            elif k == ord("s"):
                sdir = ROOT / live.get("screenshot_dir", "screenshots")
                sdir.mkdir(parents=True, exist_ok=True)
                p = sdir / f"aiview_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(p), res.image)
                print("Screenshot:", p)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder is not None:
            recorder.close()
            print("Registrazione salvata:", recorder.path)
        src.release()
        cv2.destroyAllWindows()
    return 0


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
def main(argv=None):
    ap = argparse.ArgumentParser(description="AI VIEW LIVE - overlay AI per video in auto")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="file di configurazione")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cameras", help="elenca le telecamere (trova l'indice dell'iPhone)")
    p.add_argument("--max", type=int, default=6)

    p = sub.add_parser("calibrate", help="imposta orizzonte, cofano, altezza e FOV")
    p.add_argument("--source", required=True, help="indice camera, file video o URL")
    p.add_argument("--at", type=float, default=1.0, help="secondo del video da usare")

    p = sub.add_parser("live", help="overlay in tempo reale")
    p.add_argument("--source", default="0", help="indice camera (es. iPhone), o URL rtsp/http")
    p.add_argument("--record", action="store_true", help="inizia subito a registrare")
    p.add_argument("--no-blur", action="store_true", help="disattiva la sfocatura privacy")

    p = sub.add_parser("process", help="elabora clip registrate in MP4 con overlay")
    p.add_argument("input", help="file video o cartella")
    p.add_argument("-o", "--output", help="file o cartella di uscita")
    p.add_argument("--seconds", type=float, help="elabora solo i primi N secondi")
    p.add_argument("--preview", action="store_true", help="mostra l'anteprima durante l'elaborazione")
    p.add_argument("--no-blur", action="store_true", help="disattiva la sfocatura privacy")

    args = ap.parse_args(argv)
    if args.cmd == "cameras":
        return cmd_cameras(args)
    cfg = load_config(args.config)
    return {"calibrate": cmd_calibrate, "live": cmd_live, "process": cmd_process}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
