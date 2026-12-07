"""HTTPS for the phone page through Tailscale.

Safari only lets a web page use the camera over https. ``tailscale serve``
gives this PC a real certificate (https://<pc>.<tailnet>.ts.net) and forwards
the requests to the local server, reachable only from your own devices.

It runs in the foreground, tied to this program: when the program exits the
address goes away. On Windows a job object makes sure the ``tailscale``
helper process is killed even if Python is killed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time

IS_WIN = sys.platform == "win32"


class TailscaleError(RuntimeError):
    pass


def tailscale_exe() -> str | None:
    exe = shutil.which("tailscale")
    if exe:
        return exe
    if IS_WIN:
        p = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Tailscale", "tailscale.exe")
        if os.path.exists(p):
            return p
    return None


def https_hostname(exe: str) -> str:
    """This PC's Tailscale name with a usable HTTPS certificate, or TailscaleError."""
    try:
        p = subprocess.run([exe, "status", "--json"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=15)
        st = json.loads(p.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        raise TailscaleError(f"impossibile leggere lo stato di Tailscale ({e})") from e
    if st.get("BackendState") != "Running":
        raise TailscaleError("Tailscale non è connesso su questo PC: aprilo e accedi.")
    name = ((st.get("Self") or {}).get("DNSName") or "").rstrip(".")
    if not name:
        raise TailscaleError("MagicDNS non è attivo nel tuo tailnet (console di Tailscale › DNS).")
    if name not in (st.get("CertDomains") or []):
        raise TailscaleError("i certificati HTTPS non sono attivi nel tuo tailnet: "
                             "console di Tailscale › DNS › HTTPS Certificates › Enable.")
    return name


def _kill_with_parent(proc: subprocess.Popen) -> object | None:
    """Windows: put proc in a job that is killed when this process exits."""
    if not IS_WIN:
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # ExtendedLimitInformation
    if ok and k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
        return job  # keep the handle open for our whole lifetime
    k32.CloseHandle(job)
    return None


class TailscaleServe:
    """``tailscale serve --https=<https_port> http://127.0.0.1:<local_port>`` for
    as long as this object lives."""

    def __init__(self, local_port: int, https_port: int = 443, timeout: float = 20.0):
        exe = tailscale_exe()
        if not exe:
            raise TailscaleError("Tailscale non è installato su questo PC (https://tailscale.com/download).")
        host = https_hostname(exe)
        self.url = f"https://{host}/" if https_port == 443 else f"https://{host}:{https_port}/"
        self.proc = subprocess.Popen(
            [exe, "serve", f"--https={https_port}", f"http://127.0.0.1:{local_port}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WIN else 0)
        self._job = _kill_with_parent(self.proc)
        self._lines: list[str] = []

        def pump():
            for line in self.proc.stdout:
                self._lines.append(line.rstrip())

        threading.Thread(target=pump, daemon=True).start()
        # Ready when it prints "Press Ctrl+C to exit". If instead it exits, or
        # waits for something to be enabled in the Tailscale console, report its text.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.proc.poll() is None and not self._started():
            time.sleep(0.1)
        if not self._started() or self.proc.poll() is not None:
            time.sleep(0.3)
            self.close()
            out = " ".join(l for l in self._lines if l).strip() or "nessun messaggio"
            raise TailscaleError(f"'tailscale serve' non è partito: {out}")

    def _started(self) -> bool:
        return any("Ctrl+C" in line for line in self._lines)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
