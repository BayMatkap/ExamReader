"""Windows device discovery and a latest-frame preview independent of Tk."""
from shutil import which
from struct import unpack_from
import subprocess
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np


def cameras():
    from cv2_enumerate_cameras import enumerate_cameras

    devices = enumerate_cameras(cv2.CAP_DSHOW)
    paths = {device.path.casefold() for device in devices if device.path}
    for device in enumerate_cameras(cv2.CAP_MSMF):
        if not device.path or device.path.casefold() not in paths:
            devices.append(device)
    return devices


class Preview:
    """One reader owns the device until release, even on disconnect or switch."""

    def __init__(self, device, open_device=cv2.VideoCapture):
        self.stopped = Event()
        self.latest = None
        self.process = None
        self.error = "Bağlantı yok. Tekrar açın."
        self.started = monotonic()
        self.reader = Thread(target=self.read, args=(device, open_device), daemon=True)
        self.reader.start()

    def read(self, device, open_device):
        try:
            self.read_opencv(device, open_device)
            if self.latest is None and not self.stopped.is_set() and device.backend == cv2.CAP_DSHOW:
                self.read_directshow(device.name)
        except (cv2.error, OSError, RuntimeError):
            pass
        finally:
            self.stopped.set()

    def read_opencv(self, device, open_device):
        capture = None
        try:
            capture = open_device(device.index, device.backend)
            if not capture.isOpened():
                return
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            while not self.stopped.is_set():
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    break
                self.latest = monotonic(), frame
        except (cv2.error, OSError, RuntimeError):
            pass
        finally:
            if capture is not None:
                capture.release()

    def read_directshow(self, name):
        ffmpeg = which("ffmpeg")
        if ffmpeg is None:
            self.error = "DirectShow bağlantısı açılamadı. FFmpeg bulunamadı."
            return
        # FFmpeg selects by name. Refuse an ambiguous match rather than opening a different camera.
        if sum(d.name == name and d.backend == cv2.CAP_DSHOW for d in cameras()) != 1:
            return
        command = [
            ffmpeg, "-nostdin", "-loglevel", "error", "-f", "dshow", "-i", f"video={name}",
            "-an", "-vf", "fps=15", "-c:v", "bmp", "-pix_fmt", "bgr24", "-f", "image2pipe", "pipe:1",
        ]
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW) as process:
            self.process = process
            try:
                while not self.stopped.is_set():
                    header = process.stdout.read(14)
                    if len(header) != 14 or header[:2] != b"BM":
                        break
                    size = unpack_from("<I", header, 2)[0] - len(header)
                    if not 0 < size <= 64 * 1024 * 1024:
                        break
                    pixels = process.stdout.read(size)
                    if len(pixels) != size:
                        break
                    frame = cv2.imdecode(np.frombuffer(header + pixels, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        break
                    self.latest = monotonic(), frame
            finally:
                process.kill()
                self.process = None

    def current(self):
        latest = self.latest
        if self.stopped.is_set():
            return None
        if latest is None:
            if monotonic() - self.started > 12:
                self.stop()
            return None
        timestamp, frame = latest
        if monotonic() - timestamp > 2:
            self.stop()
            return None
        return frame

    def stop(self):
        self.stopped.set()
        process = self.process
        if process is not None:
            process.kill()
