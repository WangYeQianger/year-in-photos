"""Select a working local FFmpeg by round-tripping a tiny, synthetic movie."""

import shutil
import subprocess as sp
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2 as cv

MUSIC = Path(__file__).resolve().parents[1] / "assets" / "Daybreak.flac"


def candidates():
    executable = shutil.which("ffmpeg")
    if executable:
        yield executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        packaged = get_ffmpeg_exe()
        if packaged != executable:
            yield packaged
    except (ImportError, OSError, RuntimeError):
        pass


@lru_cache(1)
def ffmpeg():
    # Check the actual codecs and OpenCV decoder, even without ffprobe on PATH.
    for exe in candidates():
        try:
            with tempfile.TemporaryDirectory() as folder:
                movie = str(Path(folder) / "probe.mp4")
                sp.run(
                    [
                        exe,
                        "-v",
                        "error",
                        "-f",
                        "rawvideo",
                        "-s",
                        "16x16",
                        "-pix_fmt",
                        "bgr24",
                        "-r",
                        "30",
                        "-i",
                        "pipe:0",
                        "-i",
                        str(MUSIC),
                        "-t",
                        "0.2",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        movie,
                    ],
                    input=bytes(16 * 16 * 3 * 6),
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
                sp.run(
                    [
                        exe,
                        "-v",
                        "error",
                        "-xerror",
                        "-i",
                        movie,
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
                cap = cv.VideoCapture(movie)
                try:
                    if cap.read()[0]:
                        return exe
                finally:
                    cap.release()
        except (OSError, sp.SubprocessError, cv.error):
            continue
    raise RuntimeError("Need FFmpeg with FLAC, libx264 and AAC, plus an OpenCV video decoder.")
