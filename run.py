#!/usr/bin/env python3
"""Offline launcher. Only an explicit --setup may fetch Python or packages."""

import argparse
import secrets
import shutil
import subprocess as sp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = Path.home() / ".cache" / "year-in-photos" / "daybreak-v07"
PYTHON = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
PROBE = """
import album, space, encoder
encoder.ffmpeg()
from PIL import ImageFont
space.network()
space.faces_net()
for font in ('BodoniModa.ttf', 'Italianno-Regular.ttf'):
    ImageFont.truetype(str(album.MEDIA / font), 32)
"""


def check_bundle():
    files = ["requirements.txt"]
    files += [
        "scripts/" + name + ".py"
        for name in (
            "album",
            "compose",
            "encoder",
            "foley",
            "lettering",
            "titles",
            "look",
            "panels",
            "plan",
            "space",
        )
    ]
    files += [
        "assets/" + name
        for name in (
            "Daybreak.flac",
            "BodoniModa.ttf",
            "Italianno-Regular.ttf",
            "depth.onnx",
            "yunet.onnx",
        )
    ]
    for name in files:
        if not (ROOT / name).is_file() or not (ROOT / name).stat().st_size:
            sys.exit("Missing Skill file: " + name + ". Extract the complete folder.")


def ready(python):
    prefix = python if isinstance(python, list) else [str(python)]
    try:
        return (
            sp.run(
                [*prefix, "-B", "-c", PROBE], cwd=ROOT / "scripts", capture_output=True, timeout=60
            ).returncode
            == 0
        )
    except (OSError, sp.TimeoutExpired):
        return False


def interpreter(setup):
    if not setup and ready(sys.executable):
        return sys.executable
    if not setup and PYTHON.is_file() and ready(PYTHON):
        return str(PYTHON)
    if not setup and shutil.which("uv"):
        # Reuse a compatible cached environment on machines whose default
        # Python lacks OpenCV. --offline prevents a silent first-run download.
        prefix = [
            "uv",
            "run",
            "--offline",
            "--no-project",
            "--no-config",
            "--python",
            "3.12",
            "--with-requirements",
            str(ROOT / "requirements.txt"),
            "python",
        ]
        if ready(prefix):
            # The virtual environment lives only as long as uv run.
            # Execute the same prefix again for the actual render.
            return prefix
    if not setup:
        sys.exit(
            "Check Python packages, FFmpeg (FLAC, libx264, AAC), and assets. "
            "Optional online setup: python3 run.py --setup"
        )
    if shutil.which("uv"):
        if not PYTHON.is_file():
            sp.run(["uv", "venv", "--no-config", "--python", "3.12", str(ENV)], check=True, cwd=ROOT)
        install = ["uv", "pip", "install", "--no-config", "--python", str(PYTHON)]
    else:
        if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12), (3, 13)):
            sys.exit("Setup needs uv or Python 3.10–3.13 with venv and pip. Recommend 3.12.")
        if not PYTHON.is_file():
            sp.run([sys.executable, "-m", "venv", str(ENV)], check=True, cwd=ROOT)
        install = [str(PYTHON), "-m", "pip", "install"]
    sp.run([*install, "--only-binary", ":all:", "-r", "requirements.txt"], check=True, cwd=ROOT)
    if not ready(PYTHON):
        sys.exit("Setup failed. Check FFmpeg, Python packages and bundled assets.")
    return str(PYTHON)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", metavar="INPUT", type=Path, nargs="?")
    p.add_argument("--out", type=Path, help="new folder outside INPUT; default: unique sibling")
    p.add_argument("--year", help="four digits, optional")
    p.add_argument("--size", choices=["360", "540", "720", "1080", "1440"], default="1080")
    p.add_argument(
        "--aspect", choices=["auto", "2:3", "3:4", "9:16", "4:3", "16:9", "1:1"], default="auto"
    )
    p.add_argument("--order", choices=["auto", "date", "name"], default="auto")
    p.add_argument("--notes", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--check", action="store_true", help="test the runtime without reading photos")
    mode.add_argument(
        "--setup", action="store_true", help="allow setup in a dedicated local environment; no render"
    )
    a = p.parse_args()
    if not a.input and not (a.check or a.setup):
        p.error("Provide INPUT or use --check.")
    if a.year is not None and not (a.year.isascii() and a.year.isdigit() and len(a.year) == 4):
        p.error("Expected a four-digit year.")
    check_bundle()
    python = interpreter(a.setup)
    if a.check or a.setup:
        print("Ready: Python, fonts, ONNX, FFmpeg, FLAC, H.264 and AAC. No album read.")
        return
    folder = a.input.expanduser().resolve()
    if not folder.is_dir():
        p.error("Cannot read INPUT folder.")
    out = a.out.expanduser() if a.out else folder.parent / ("year-film-" + secrets.token_hex(6))
    if out.is_symlink() or out.exists() or folder in out.resolve().parents:
        p.error("Choose a new output directory outside INPUT.")
    out = out.resolve()
    cmd = [
        *(python if isinstance(python, list) else [python]),
        "-B",
        "-X",
        "utf8",
        "scripts/album.py",
        str(folder),
        str(out),
        "--size",
        a.size,
        "--aspect",
        a.aspect,
        "--order",
        a.order,
    ]
    if a.year:
        cmd += ["--year", a.year]
    if a.notes:
        cmd += ["--notes", str(a.notes.expanduser().resolve())]
    if a.plan_only:
        cmd += ["--plan-only"]
    # Decoder warnings and tracebacks can contain original photo names.
    result = sp.run(cmd, cwd=ROOT, capture_output=True)
    if result.returncode:
        if (out / "inputs.json").is_file():
            print("Inspect the local report:", out / "inputs.json", file=sys.stderr)
        sys.exit("Album failed. Check readable photos, notes, output permissions and disk space.")
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        if " stills, " in line or line.startswith("Decoded and checked "):
            print(line)
    if b"Inspect inputs.json" in result.stderr:
        print("Check inputs.json locally for exceptions before claiming coverage.", file=sys.stderr)
    print(out / ("timeline.json" if a.plan_only else "album.mp4"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, sp.CalledProcessError):
        sys.exit("Command failed. Check permissions, disk space and the requested runtime.")
