"""Plan a complete photo cut. Every readable path is a separate shot."""

import datetime as dt
import hashlib
import json
import stat
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from compose import read_cues
from panels import panels
from PIL import Image, ImageOps
from space import depth
from space import faces as find_faces

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "assets"
FPS = 30
VIDEO = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mts"}
SKIP = {".ds_store", "thumbs.db", "desktop.ini"}
IMAGE_EXT = {
    ".heic",
    ".heif",
    ".avif",
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
    ".gif",
    ".jpe",
    ".jfif",
    ".dng",
    ".raw",
    ".cr2",
    ".cr3",
    ".nef",
    ".arw",
    ".rw2",
    ".orf",
    ".raf",
    ".jxl",
    ".ico",
    ".eps",
    ".svg",
    ".psd",
    ".hif",
    ".apng",
    ".mpo",
    ".jp2",
    ".jpf",
    ".hdr",
    ".exr",
    ".ppm",
    ".pgm",
    ".dib",
    ".qoi",
    ".tga",
}


def read(file):
    try:
        with Image.open(file) as im:
            taken = im.getexif().get(36867)
            if not taken:
                try:
                    taken = im.getexif().get_ifd(34665).get(36867)
                except Exception:
                    pass
            im = ImageOps.exif_transpose(im)
            if "A" in im.getbands() or "transparency" in im.info:
                im = im.convert("RGBA")
                matte = Image.new("RGB", im.size, (247, 244, 238))
                matte.paste(im, mask=im.getchannel("A"))
                im = matte
            return cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR), taken
    except Exception:
        if sys.platform != "darwin" or file.suffix.lower() not in {".heic", ".heif", ".hif"}:
            raise
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "decoded.png"
            subprocess.run(
                ["sips", "-s", "format", "png", str(file), "--out", str(png)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            return read(png)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(path, base):
    a, exif = read(path)
    h, w = a.shape[:2]
    cells = traits(a)
    original = a
    r = 540 / max(w, h)
    a = cv.resize(a, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv.INTER_AREA)
    faces = find_faces(a)
    z = cv.resize(depth(a), (80, 80))
    rim = float(np.mean(np.hstack((z[:, :7], z[:, -7:]))) - np.mean(z[16:64, 21:59]))
    center = float(np.mean(z[22:49, 23:53]))
    small = cv.resize(a, (72, 72), interpolation=cv.INTER_AREA)
    lum = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    sat = cv.cvtColor(small, cv.COLOR_BGR2HSV)[:, :, 1]
    edge = cv.Canny(lum, 36, 90) / 255.0
    b, g, red = cv.mean(small)[:3]
    digest = file_hash(path)
    try:
        date = dt.datetime.strptime(str(exif), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        date = None
    frame = target_frame(original, faces) if not cells else None
    cues = read_cues(a, faces, cells, frame)
    return dict(
        **cues,
        file=path.relative_to(base).as_posix(),
        sha256=digest,
        cells=cells,
        frame=frame,
        pixels=[w, h],
        rim=round(rim, 4),
        near=round(center, 4),
        high=round(float(z[:21].mean()), 4),
        bottom=round(float(z[-17:].mean()), 4),
        ratio=round(w / h, 4),
        date=date,
        faces=sorted(faces),
        light=round(float(lum.mean() / 255), 4),
        warm=round((red - b) / 255, 4),
        sat=round(float(sat.mean() / 255), 4),
        detail=round(float(edge.mean()), 4),
        sky=round(float(edge[:35, :].mean()), 4),
        color=[round(x / 255, 3) for x in (red, g, b)],
    )


def scan(base):
    found = []
    issues = []
    other = []

    def visit(d):
        try:
            listing = sorted(d.iterdir(), key=lambda p: p.name)
        except OSError as e:
            issues.append([d.relative_to(base).as_posix(), type(e).__name__])
            return
        for path in listing:
            name = path.relative_to(base).as_posix()
            if path.name.lower() in SKIP or path.name.startswith("._"):
                continue
            try:
                linked = path.is_symlink() or (
                    sys.platform == "win32"
                    and getattr(path.lstat(), "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT
                )
            except OSError as e:
                issues.append([name, type(e).__name__])
                continue
            if linked:
                other.append([name, "未跟随链接"])
                continue
            if path.is_dir():
                if (path / ".year-in-photos-output").is_file():
                    other.append([name, "旧导出目录"])
                    continue
                visit(path)
                continue
            if not path.is_file():
                continue
            if path.suffix.lower() in VIDEO:
                issues.append([name, "当前版本仅剪照片，视频未入片"])
                continue
            if path.suffix.lower() not in IMAGE_EXT:
                # Detect images with uncommon extensions without parsing document formats.
                try:
                    with path.open("rb") as f:
                        head = f.read(16)
                    if not (
                        head.startswith(
                            (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"MM\x00*", b"II*\x00", b"BM")
                        )
                        or head[8:12] in (b"WEBP", b"heic", b"avif")
                    ):
                        other.append([name, "其他文件，请确认非照片"])
                        continue
                except OSError as e:
                    issues.append([name, type(e).__name__])
                    continue
            try:
                found.append(inspect(path, base))
            except Exception as e:
                issues.append([name, type(e).__name__ + " 无法完整解码"])

    visit(base)
    return found, issues, other


# Musical time is counted in 12-frame quarter notes at 150 bpm.
# Sections are assembled from the same recorded performance.


TAGS = ("open", "travel", "play", "action", "gather", "souvenir", "portrait", "gesture", "candid")


def traits(a):
    h, w = a.shape[:2]
    ratio = 720 / max(w, h)
    sm = cv.resize(a, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv.INTER_AREA)
    cells = panels(sm) if min(sm.shape[:2]) >= 60 else []
    # A single seam close to the rim is often an edge of a real print.
    if len(cells) == 2 and min((r - left) * (b - t) for left, t, r, b in cells) < 0.24:
        cells = []
    return [[round(float(u), 5) for u in z] for z in cells]


def target_frame(bgr, faces):
    # Require a real, compact quadrilateral surrounded by background and
    # containing a face. Flat posters and bare rectangles are not reliable.
    if not faces:
        return None
    h, w = bgr.shape[:2]
    k = 720 / max(w, h)
    a = cv.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv.INTER_AREA)
    h, w = a.shape[:2]
    if min(h, w) < 100:
        return None
    hue = cv.cvtColor(a, cv.COLOR_BGR2HSV)[:, :, 0]
    edges = cv.Canny(cv.GaussianBlur(hue, (3, 3), 0.6), 16, 32)
    join = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((2, 2), "uint8"))
    for c in cv.findContours(join, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(c)
        if not 0.035 < area / (h * w) < 0.24:
            continue
        p = cv.approxPolyDP(c, 0.035 * cv.arcLength(c, True), True)
        if len(p) != 4 or not cv.isContourConvex(p) or not 0.84 < area / cv.contourArea(p) < 1.16:
            continue
        q = np.float32(p.reshape(4, 2))
        if cv.contourArea(q, oriented=True) < 0:
            q = q[::-1]
        q = np.roll(q, -np.argmin(q.sum(axis=1)), axis=0)
        vectors = np.roll(q, -1, axis=0) - q
        length = np.linalg.norm(vectors, axis=1)
        if length.min() < 0.09 * min(w, h):
            continue
        if not (1.27 < length[0] / length[1] < 2.75 or 0.37 < length[0] / length[1] < 0.8):
            continue
        vec = vectors / length[:, None]
        if abs((vec * np.roll(vec, 1, axis=0)).sum(1)).max() > 0.35:
            continue
        xy = q / [w, h]
        if xy.min() < 0.036 or xy.max() > 0.964:
            continue
        if not any(
            cv.pointPolygonTest(q, (x * w, y * h), True) > length.min() * 0.13 for x, y, fw, fh in faces
        ):
            continue
        # Inset slightly so that the bezel remains visible.
        return (xy.mean(0) + 0.955 * (xy - xy.mean(0))).round(5).tolist()
    return None


def notes(images, path):
    data = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if not isinstance(data, dict):
        raise ValueError("Expected an object keyed by the relative paths in the folder")
    if set(data) - {a["file"] for a in images}:
        raise ValueError("Unmatched photos in notes")
    for s in images:
        note = data.get(s["file"], {})
        if not isinstance(note, dict) or set(note) - {"tag", "frame", "accent", "focus", "single"}:
            raise ValueError("Unknown visual cue, see SKILL.md")
        if "tag" in note and note["tag"] not in TAGS:
            raise ValueError("Unknown image tag")
        if note.get("single"):
            s["cells"] = []
            for key in ("frame", "border", "focus", "accent"):
                s.pop(key, None)
        for key, kind in [("frame", (4, 2)), ("accent", None), ("focus", (2,))]:
            if key not in note:
                continue
            p = np.array(note[key], np.float32)
            if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or (kind and kind != p.shape):
                raise ValueError("Use normalized coordinates in notes")
            if key == "frame":
                if not cv.isContourConvex(p) or not 0.025 < cv.contourArea(p, oriented=True) < 0.87:
                    raise ValueError("Expected screen corners clockwise from the top left")
                s["cells"] = []
            if key == "accent" and (p.ndim != 2 or p.shape[1] != 2 or len(p) > 8):
                raise ValueError("Use up to eight points")
            s[key] = note[key]
        if "tag" in note:
            s["tag"] = note["tag"]


def infer(s):
    if s.get("tag"):
        return s["tag"]
    nf = len(s["faces"])
    if s.get("frame"):
        return "travel"
    if s.get("border"):
        return "souvenir"
    if len(s.get("accent", [])) >= 3 and nf <= 1:
        return "candid"
    if s["cells"] and nf <= 1:
        return "travel"
    if s["cells"] and len(s["cells"]) >= 5:
        return "action"
    if s.get("close_pair") and nf <= 5:
        return "play"
    if not nf and s["near"] > 0.36 and s["rim"] < -0.09 and s["ratio"] < 0.98:
        return "portrait"
    if s["cells"]:
        return "gather" if nf > 5 else "play"
    if s["near"] < 0.19 and not nf:
        return "open"
    if nf >= 2:
        return "gather"
    if nf and s["near"] > 0.45 and s["rim"] < -0.1:
        return "gesture"
    if nf:
        return "portrait"
    if s["warm"] > 0.09:
        return "souvenir"
    return "action" if s["detail"] > 0.28 else "travel"


def organize(images, mode):
    if mode == "name":
        return sorted(images, key=lambda image: image["file"])
    if mode == "date":
        return sorted(images, key=lambda i: (i["date"] is None, i["date"] or "", i["file"]))
    # No source path, sequence number or user-specific image as a preference.
    pool = sorted(images, key=lambda a: a["sha256"])

    def pop(score):
        best = max(range(len(pool)), key=lambda j: score(pool[j]))
        return pool.pop(best)

    start = pop(
        lambda s: (
            3 * (s["role"] == "open")
            + s["rim"]
            - 0.6 * s["sky"]
            - 0.22 * len(s["faces"])
            - 2 * bool(s["cells"])
            - 1 * bool(s.get("frame"))
        )
    )
    if not pool:
        return [start]
    end = pop(
        lambda s: (
            4 * (s["role"] == "candid")
            + 0.55 * (len(s.get("accent", [])) >= 3 and bool(s["faces"]))
            + 0.72 * (s["role"] == "gather")
            + 0.6 * s["warm"]
            + 0.15 * min(2, len(s["faces"]))
            - 0.4 * s["sky"]
            - 1.6 * bool(s["cells"])
            - 0.9 * bool(s.get("frame"))
            + 0.24 * (s["sha256"] != start["sha256"])
        )
    )
    if len(pool) < 4:
        return [start] + pool + [end]
    hero = pop(
        lambda s: (
            3 * (s["role"] == "gesture")
            + min(1, len(s["faces"])) * 0.32
            + 0.35 * s["near"]
            - 0.18 * s["light"]
            - 0.85 * bool(s["cells"])
            - 0.5 * bool(s.get("frame"))
        )
    )
    bridge = pop(
        lambda s: (
            3.6 * bool(s.get("border"))
            + 2 * (s["role"] == "souvenir")
            + 0.85 * (s["role"] == "gather")
            + 0.33 * min(len(s["faces"]), 3)
            + s["warm"]
            - 0.95 * bool(s["cells"])
            - 0.75 * bool(s.get("frame"))
        )
    )
    # The rest falls into short visual phrases. Balance similar images by
    # distance, prioritising yet unused material over an identical neighbour.
    rank = {
        "open": 0,
        "travel": 1,
        "play": 2,
        "action": 3,
        "souvenir": 4,
        "gather": 5,
        "portrait": 6,
        "gesture": 6,
        "candid": 4,
    }
    recent = [start]
    while pool:
        a = recent[-1]
        panel_run = int(bool(a["cells"])) + 0.5 * int(len(recent) > 1 and bool(recent[-2]["cells"]))

        def score(s):
            sim = sum(abs(x - y) for x, y in zip(s["color"], a["color"]))
            same = max(
                [1.0 / j for j, q in enumerate(reversed(recent[-9:]), 1) if q["sha256"] == s["sha256"]]
                + [0]
            )
            # A frame in a picture gets a large, simple destination.
            return (
                -rank[s["role"]]
                - 3.6 * panel_run * bool(s["cells"])
                - 0.64 * bool(s["shot"] == a["shot"] and a["shot"] not in ("print", "portrait"))
                + 8.0
                * bool(a.get("frame"))
                * (max((face[3] for face in s["faces"]), default=0.0) if not s["cells"] else -0.32)
                - 1.23 * bool(s.get("frame") and len(recent) == 1 and len(pool) > 2)
                + 0.7 * bool(a.get("close_pair") and s.get("close_pair"))
                + 0.15 * min(sim, 1.0)
                - 0.27 * s["light"]
                + 0.42 * bool(s["cells"])
                - 0.12 * bool(s.get("frame"))
                - 11 * same
                + 0.8 * bool(a.get("frame")) * (len(s["faces"]) >= 2 and not s["cells"])
            )

        recent.append(pop(score))
    return recent + [hero, end], bridge


def units(a):
    if a.get("frame"):
        return 4
    if a["cells"]:
        return 4 if len(a["cells"]) <= 4 else 5
    if a["shot"] == "relief":
        return 4
    return 2


def spread(arr, beats):
    d = [units(a) for a in arr]
    while sum(d) < beats:

        def extra(i):
            a = arr[i]
            w = (
                0.14 * min(6, len(a["faces"]))
                + 0.075 * len(a["cells"])
                + 0.28 * bool(a.get("frame"))
                + 1.54 * bool(a.get("focus") and a["role"] == "play")
                + 3.05 * (a["role"] == "gesture")
            )
            return w - 1.8 * (d[i] - units(a)) - 0.23 * d[i]

        d[max(range(len(d)), key=extra)] += 1
    return d


def arrange(images, mode="auto"):
    for s in images:
        s["role"] = infer(s)
        ar = s["ratio"]
        nf = len(s["faces"])
        s["shot"] = (
            "portal"
            if s.get("frame")
            else "panels"
            if s["cells"]
            else "relief"
            if s["role"] == "gesture" and s["near"] > 0.16
            else "print"
            if s["role"] == "souvenir"
            else "group"
            if nf >= 2
            else "portrait"
            if nf
            else "window"
            if s["rim"] > 0.45 and s["near"] < 0.2
            else "panorama"
            if ar >= 1.24
            else "tall"
            if ar < 0.64
            else "vista"
            if s["near"] < 0.18
            else "glide"
        )
    n = len(images)
    result = organize(images, mode)
    seq, bridge = result if isinstance(result, tuple) else (result, None)
    spans = [(0, 48)]
    if n < 6:
        # For very small folders use a shorter introduction and coda.
        main = seq[:-1]
        if main:
            spans.append((48, 48 + 48 * len(main)))
        lens = [4] * len(main) + [4]
        spans.append((720, 768))
        pause = -1
        if n == 1:
            lens[0] = 8
        else:
            lens[0] += 4
    else:
        # Reserve the calm break for an intimate photo and the end for a
        # single surprise. Extend in full two-bar phrases if coverage requires.
        fixed_split = None
        if bridge is None:
            index = min(n - 3, max(2, round(0.54 * (n - 2))))
            bridge = seq.pop(index)
            # A musical pause must not move a frame in an explicitly ordered album.
            if mode != "auto":
                fixed_split = index - 1
        opening = seq[0]
        last = seq[-1]
        middle = seq[1:-1]
        lengths = [units(a) for a in middle]
        options = []
        for j in [fixed_split] if fixed_split is not None else range(1, len(middle)):
            need = sum(lengths[:j])
            r = sum(lengths[j:])
            extra = max(0, (need - 28 + 7) // 8)
            extra2 = max(0, (r - 22 + 7) // 8)
            left = 28 + extra * 8
            right = 22 + extra2 * 8
            if n <= 20:
                left = max(8, 28 - 8 * ((28 - need) // 8))
                right = max(6, 22 - 8 * ((22 - r) // 8))
            if n <= 9:
                left = max(4, 4 * ((need + 3) // 4))
                right = max(6, 2 + 4 * ((r - 2 + 3) // 4))
            gap = (left - need) + (right - r)
            penalty = (
                (left - need) ** 2
                + (right - r) ** 2
                + 2 * bool(middle[j - 1].get("frame"))
                + 8 * (max(0, left - 28) + max(0, right - 22))
                + 0.3 * abs(need - r - 5)
            )
            options.append((gap * 16 + penalty, j, left, right))
        _, j, L, R = min(options)
        seq = [opening] + middle[:j] + [bridge] + middle[j:] + [last]
        pause = j + 1

        def verse(total, lo, hi):
            # Subtracting whole bars preserves pulse at joins.
            while total > hi - lo:
                # Alternate full eight-beat phrases instead of repeating one fill.
                offsets = (0, 8, 16) if lo == 4 else (0, 8)
                src = lo + offsets[(len(spans) - 1) % len(offsets)]
                spans.append((src * 12, (src + 8) * 12))
                total -= 8
            spans.append(((hi - total) * 12, hi * 12))

        verse(L, 4, 32)
        spans.append((384, 432))
        # Full intensity immediately after the break. Keep the last two beats
        # before the button free for a brief reprise.
        verse(R + 2, 36, 60)
        spans.append((720, 768))
        d = spread(middle[j:], R)
        d[-1] += 2
        lens = [4] + spread(middle[:j], L) + [4] + d + [4]
    t = 0
    for i, (s, beats) in enumerate(zip(seq, lens)):
        s.update(
            start=t,
            end=t + beats * 12,
            section="end"
            if i == n - 1
            else "first"
            if i == 0
            else "pause"
            if i == pause
            else "peak"
            if i == n - 2
            else "lift"
            if i > pause >= 0
            else "life",
        )
        t += beats * 12
    assert len(lens) == n and t == sum(b - a for a, b in spans)
    for i, s in enumerate(seq):
        prev = seq[i - 1] if i else None
        if not i:
            cut = "title"
        elif prev.get("frame"):
            cut = "enter"
        elif i == n - 1:
            cut = "button"
        elif s["section"] == "pause":
            cut = "snap"
        elif s["section"] == "peak":
            cut = "burst"
        elif prev["shot"] == "window":
            cut = "through"
        elif prev["section"] == "pause":
            cut = "lift"
        elif s["cells"]:
            cut = "shuffle"
        elif s["shot"] == "relief":
            cut = "pop"
        elif s["shot"] == "portal":
            cut = "tilt"
        elif prev["cells"] and s["role"] == "portrait":
            cut = "deal"
        elif prev["cells"]:
            cut = "slide"
        elif s["role"] == prev["role"] == "portrait":
            cut = "deal"
        elif prev["shot"] == "group" and s["shot"] == "group" and prev.get("transition") != "reel":
            cut = "reel"
        elif s["role"] == prev["role"] and s["faces"] and prev["faces"]:
            cut = "match"
        elif s["ratio"] < 0.9 < prev["ratio"]:
            cut = "tilt"
        elif s["role"] == "portrait":
            cut = "deal"
        elif prev["near"] > 0.35:
            cut = "depth"
        else:
            cut = "sweep"
        if cut == "deal" and s["shot"] not in ("portrait", "tall", "glide", "vista", "window"):
            cut = "slide"
        s["transition"] = cut
    return seq, spans
