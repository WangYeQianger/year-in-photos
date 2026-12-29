"""Light, camera, paper mounts and transitions for the Daybreak cut."""

import math
from bisect import bisect_right
from functools import lru_cache
from math import pi, sin

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plan import MEDIA, file_hash, read
from space import depth
from titles import Bookends


def unit(t):
    return min(1, max(0, t))


def ease(t):
    t = unit(t)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return cv.addWeighted(a, 1 - t, b, t, 0)


def fade(a, t):
    return cv.convertScaleAbs(a, alpha=max(0, min(1, t)))


def scale(a, s):
    return cv.resize(
        a,
        (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))),
        interpolation=cv.INTER_AREA if s < 0.85 else cv.INTER_LINEAR,
    )


def move(a, W, H, zoom, dx=0, dy=0, angle=0, edge=cv.BORDER_REPLICATE):
    h, w = a.shape[:2]
    mat = cv.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, zoom)
    mat[:, 2] += [(W - w) / 2 + dx, (H - h) / 2 + dy]
    return cv.warpAffine(a, mat, (W, H), borderMode=edge)


def warm(a):
    # Soft toe, mild contrast and warm highlights; never replace skin detail.
    u = np.arange(256) / 255.0
    lut = (
        np.stack(
            [
                6 + 241 * u + 2 * np.sin(2 * pi * u),
                4 + 248 * u - 1 * np.sin(2 * pi * u),
                4 + 251 * u - 2 * np.sin(2 * pi * u),
            ],
            axis=1,
        )
        .reshape(256, 1, 3)
        .astype("uint8")
    )
    return cv.LUT(a, lut)


def text_mask(text, font, width, spacing=0):
    f = ImageFont.truetype(str(MEDIA / font), 500)
    w = round(f.getlength(text)) + 800 + spacing * len(text)
    art = Image.new("L", (w, 1100))
    draw = ImageDraw.Draw(art)
    if not spacing:
        draw.text((350, 170), text, font=f, fill=255)
    else:
        x = 350
        for c in text:
            draw.text((x, 170), c, font=f, fill=255)
            x += f.getlength(c) + spacing
    m = np.array(art.crop(art.getbbox()))
    return scale(m, width / m.shape[1])


def windows(seq):
    # Compute all transition spans BEFORE defining each standalone exposure.
    for s in seq:
        s.update(pre=0, post=0, head=0, tail=0)
    for i, s in enumerate(seq):
        length = s["end"] - s["start"]
        default = (3, 3)
        pre, post = {
            "title": (0, 0),
            "enter": (19, 2),
            "button": (3, 0),
            "snap": (3, 3),
            "lift": (5, 3),
            "pop": (5, 3),
            "match": (2, 2),
            "deal": (5, 4),
            "reel": (4, 4),
            "burst": (4, 3),
            "shuffle": (3, 1),
            "through": (10, 2),
            "strip": (3, 3),
        }.get(s["transition"], default)
        if i:
            old = seq[i - 1]
            pre = min(pre, old["end"] - old["start"] - old["head"] - 15)
            old["tail"] = pre
        s.update(pre=pre, post=post, head=post)
        if i == 0:
            s["head"] = min(29, length - 19)
        if s["shot"] == "panels" and i > 0:
            s["head"] = max(s["head"], min(length - 19, 6 * len(s["cells"]) + 6))
        if s["shot"] == "relief" and s["section"] == "peak":
            s["head"] = min(12, length - 19)
        if i == len(seq) - 1:
            s["tail"] = min(6, length - 15 - s["head"])
    for i, s in enumerate(seq):
        length = s["end"] - s["start"]
        spare = length - s["head"] - 15
        if s["section"] == "peak" and length >= 54 and not s.get("frame") and not s["cells"]:
            s["reprise"] = True
            s["tail"] = max(s["tail"], min(spare, 26))
            if s["shot"] == "relief" and spare >= 40:
                s["tail"] = max(s["tail"], length - 33)
            s["reprise_frames"] = min(26, s["tail"])
        if s["section"] == "pause" and not s["cells"] and not s.get("frame"):
            s["tail"] = max(s["tail"], min(spare, 23))
        if s["section"] == "life" and s.get("focus") and length >= 36 and s["shot"] == "group":
            s["tail"] = max(s["tail"], min(spare, 12))
        assert s["tail"] <= spare


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), max(0.4, sigma))


def put(a, b, x, y):
    h, w = b.shape[:2]
    H, W = a.shape[:2]
    u, v = max(0, x), max(0, y)
    p, q = min(W, x + w), min(H, y + h)
    if p > u and q > v:
        a[v:q, u:p] = b[v - y : q - y, u - x : p - x]


def comp(a, b, t):
    if t.shape != a.shape[:2]:
        t = cv.resize(t, a.shape[1::-1])
    if t.dtype != np.float32:
        t = t.astype(np.float32)
    return cv.blendLinear(a, b, 1.0 - t, t)


def glaze(a, color, t):
    return comp(a, np.full_like(a, color), t)


def light(a, mask, shade):
    # Screen blend. Highlights roll off instead of clipping faces.
    mask = cv.resize(np.clip(mask, 0.0, 1.0).astype(np.float32), a.shape[1::-1])
    v = (mask[..., None] * np.array(shade, np.float32)).astype("uint8")
    return 255 - cv.multiply(255 - a, 255 - v, scale=1 / 255.0)


def stroke(im, pts, length, ink=(232, 251, 255), thick=0.005):
    if length <= 0:
        return
    h, w = im.shape[:2]
    v = np.array(pts, np.float32) * [w, h]
    n = min(len(v), round(length * len(v)))
    if n < 2:
        return
    width = max(1, round(min(w, h) * thick))
    cv.polylines(im, [np.round(v[:n] * 16).astype(np.int32)], False, ink, width, cv.LINE_AA, 4)
    cv.circle(im, tuple(np.round(v[n - 1]).astype(int)), width // 2, ink, -1, cv.LINE_AA)


def flourish(a, x, y, w, t):
    # A single, slightly irregular pen line. Freehand loop into a heart.
    h, W = a.shape[:2]
    nodes = np.array(
        [
            [-0.05, 0.42],
            [-0.42, 0.05],
            [-0.46, -0.29],
            [-0.15, -0.46],
            [-0.03, -0.18],
            [0.03, -0.04],
            [0.14, -0.45],
            [0.39, -0.58],
            [0.49, -0.3],
            [0.52, -0.03],
            [0.25, 0.28],
            [-0.11, 0.52],
            [-0.24, 0.60],
        ],
        np.float32,
    )
    p = []
    for i in range(0, len(nodes) - 1, 3):
        u = np.linspace(0, 1, 25)[:, None]
        p.extend(
            np.hstack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u**2 * (1 - u), u**3]) @ nodes[i : i + 4]
        )
    v = np.array(p)
    v[:, 0] += np.sin(v[:, 1] * 26) * 0.006
    v[:, 1] += np.sin(v[:, 0] * 31) * 0.004
    v = v * [w, w * W / h] + [x, y]
    stroke(a, v, t, (183, 224, 253), 0.007)
    stroke(a, v + [0.001, -0.001], t, (226, 251, 255), 0.003)


class Style:
    def __init__(self, W, H, year, folder, seq):
        self.total = seq[-1]["end"]
        stop = seq[-1].get("photo_end", self.total)
        seq = seq[:-1] + [dict(seq[-1], end=stop, tail=seq[-1]["tail"] - (self.total - stop))]
        self.W, self.H, self.folder, self.seq = W, H, folder, seq
        self.S = min(W, H)
        self.year = year
        self.autograph = text_mask(year or "Days", "Italianno-Regular.ttf", 249)
        self.starts = [s["start"] for s in seq]
        self.dims = W, H
        self.yy, self.xx = np.mgrid[0:208, 0:152].astype("f")
        self.yy = (self.yy + 0.5) / 208
        self.xx = (self.xx + 0.5) / 152
        self.X = (self.xx - 0.5) * W / self.S
        self.Y = (self.yy - 0.5) * H / self.S
        self.num = text_mask(
            year or "Days", "BodoniModa.ttf", round(min(0.84 * self.S, 0.94 * W)), -20 if year else 0
        )
        self.book = Bookends(self)
        self.seed = np.random.default_rng(24)
        self.dots = self.seed.random((75, 4))
        self.px = max(1, round(self.S / 540))
        self.margin = smooth(12 * np.minimum.reduce([self.xx, self.yy, 1.0 - self.xx, 1.0 - self.yy]))

    @lru_cache(5)
    def source(self, i):
        s = self.seq[i]
        p = self.folder / s["file"]
        if file_hash(p) != s["sha256"]:
            raise RuntimeError(f"Input changed: {p.name}")
        a = read(p)[0]
        h, w = a.shape[:2]
        r = min(self.W / w, self.H / h)
        a = warm(scale(a, min(1.0, r * 1.6)))
        small = scale(a, 540 / max(a.shape[:2]))
        z = depth(small)
        return a, z

    @lru_cache(5)
    def plate(self, i):
        W, H = self.dims
        a, z = self.source(i)
        h, w = a.shape[:2]
        k = min(W / w, H / h)
        w, h = min(W, max(1, round(w * k))), min(H, max(1, round(h * k)))
        a = cv.resize(a, (w, h), interpolation=cv.INTER_AREA if k < 0.9 else cv.INTER_LINEAR)
        y = (H - h) // 2
        x = (W - w) // 2
        col = (y, H - h - y, x, W - w - x)
        # Real matte, with no repetition or stretching of image edges.
        v = cv.copyMakeBorder(a, *col, cv.BORDER_CONSTANT, value=(13, 14, 16))
        z = cv.resize(z, (max(1, round(152 * w / W)), max(1, round(208 * h / H))))
        hh, ww = z.shape[:2]
        left = (152 - ww) // 2
        u = (208 - hh) // 2
        z = cv.copyMakeBorder(z, u, 208 - hh - u, left, 152 - ww - left, cv.BORDER_REPLICATE)
        return v, blur(z, 0.68), np.float32([w / W, h / H])

    def focus(self, i):
        a = self.seq[i]
        boxes = np.array(a["faces"])
        if len(boxes) == 0:
            return 0.5, 0.5, 0.68, 0.68
        low = (boxes[:, :2] - 0.5 * boxes[:, 2:]).min(0)
        high = (boxes[:, :2] + 0.5 * boxes[:, 2:]).max(0)
        rel = self.plate(i)[2]
        cx, cy = 0.5 + ((low + high) / 2.0 - 0.5) * rel
        w, h = rel * (high - low)
        return cx, cy, max(0.02, w), max(0.02, h)

    def project(self, i, t, zoom=1.0, cx=0.5, cy=0.5, strength=1.0):
        # Project relative scene depth along a short camera track. Taper
        # displacement at borders so a complete primary exposure stays inside.
        a, z, rel = self.plate(i)
        s = self.seq[i]
        sign = 1 if i % 2 else -1
        J = (t - 0.5) * strength
        ux, uy = 0.066 * sign, 0.014
        if s["shot"] in ("vista", "panorama"):
            ux, uy = 0.099 * sign, -0.018
        if s["shot"] == "window":
            ux, uy = 0.005, 0.002
        if s["shot"] in ("portrait", "tall"):
            ux, uy = -0.009, -0.076
        if s["faces"]:
            ux *= 0.47
            uy *= 0.52
        within = smooth(19 * (rel[0] * 0.5 - np.abs(self.xx - 0.5))) * smooth(
            19 * (rel[1] * 0.5 - np.abs(self.yy - 0.5))
        )
        v = self.margin * J * within
        shift = v * (z - 0.30)
        radial = v * (0.025 + 0.083 * z)
        stripe = (self.xx - 0.5) * (1.0 - radial) + ux * shift
        lift = (self.yy - 0.5) * (1.0 - radial) + uy * shift
        x = np.clip(stripe / zoom + cx, 0.0, 1.0)
        y = np.clip(lift / zoom + cy, 0.0, 1.0)
        mx = cv.resize(x.astype("f"), self.dims) * self.W - 0.5
        my = cv.resize(y.astype("f"), self.dims) * self.H - 0.5
        return cv.remap(a, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def sun(self, a, x, y, size, gain):
        r = ((self.xx - x) * self.W / self.S) ** 2 + ((self.yy - y) * self.H / self.S) ** 2
        return light(
            a,
            (0.55 * np.exp(-r / size**2) + 0.8 * np.exp(-r / (0.23 * size) ** 2)) * gain,
            (92, 185, 254),
        )

    def dust(self, a, t):
        for j, (x, y, amp, sz) in enumerate(self.dots):
            loc = (round((x + 0.018 * t) * self.W), round((y - 0.06 * t) * self.H))
            lum = round(190 + 64 * sin(t * 3 + j))
            if amp > 0.5:
                cv.circle(
                    a,
                    loc,
                    max(1, round(sz * self.S * 0.002)),
                    (max(0, lum - 70), lum, min(255, lum + 38)),
                    -1,
                    cv.LINE_AA,
                )

    def aperture(self, i):
        rw, rh = self.plate(i)[2]
        return np.float32([0.5 - rw / 2, 0.5 - rh / 2, 0.5 + rw / 2, 0.5 + rh / 2])

    def xy(self, i, p):
        return 0.5 + (np.float32(p) - 0.5) * self.plate(i)[2]

    @lru_cache(4)
    def subject(self, i):
        # Locate a complete foreground island. Keep the original outline,
        # soften only the edge, and reject flat maps or very wide crowds.
        a, z, rel = self.plate(i)
        z0 = self.source(i)[1]
        u, v = self.seq[i].get("focus", [0.5, 0.46])
        y, x = round(v * (len(z0) - 1)), round(u * (z0.shape[1] - 1))
        zz = z0[y, x]
        _, binary = cv.threshold((z0 * 255).astype("uint8"), 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        count, labels, stats, cc = cv.connectedComponentsWithStats(binary)
        if count < 2 or zz < 0.23:
            return None, None
        idx = labels[y, x]
        if idx == 0:
            idx = 1 + np.argmax(stats[1:, 4])
        frac = stats[idx, 4] / z0.size
        if not 0.023 < frac < 0.62:
            return None, None
        mask = (labels == idx).astype("uint8") * 255
        # Recover very fine hair/arm edges at higher resolution from RGB.
        img = self.source(i)[0]
        h, w = img.shape[:2]
        r = min(1, 670 / max(w, h))
        small = scale(img, r)
        prior = cv.resize(mask, small.shape[1::-1])
        tri = np.where(prior > 130, cv.GC_PR_FGD, cv.GC_PR_BGD).astype("uint8")
        tri[cv.erode(prior, np.ones((7, 7), "uint8")) == 255] = cv.GC_FGD
        tri[cv.dilate(prior, np.ones((15, 15), "uint8")) == 0] = cv.GC_BGD
        if (tri == 1).any() and (tri == 0).any():
            cv.setRNGSeed(32)
            cv.grabCut(small, tri, None, None, None, 2, cv.GC_INIT_WITH_MASK)
            mask = (tri & 1) * 255
        w, h = np.maximum(1, np.rint(np.float32([self.W, self.H]) * rel).astype(int))
        out = np.zeros((self.H, self.W), "uint8")
        put(out, cv.resize(mask, (int(w), int(h))), int((self.W - w) // 2), int((self.H - h) // 2))
        out = blur(out, max(0.65, self.S * 0.0014)).astype("f") / 255.0
        return cv.boundingRect((out > 0.5).astype("uint8")), out

    def scribble(self, a, x, y, t, angle, sz=0.05):
        if t <= 0:
            return
        for j in range(3):
            ang = angle + (j - 1) * 0.56
            r = self.S * sz * np.linspace(0.57, 1.47 + 0.5 * (j == 1), 22)
            p = np.c_[x + np.cos(ang) * r / self.W, y + np.sin(ang) * r / self.H]
            stage = ease((t - j * 0.09) * 1.7)
            stroke(a, p + [0.0015, 0.002], stage, (29, 54, 101), 0.009)
            stroke(a, p, stage, (131, 224, 255), 0.006)

    def start(self, i, f):
        return self.book.opening(f)

    def contact(self, i, f):
        # Enlarge the cells on successive drum subdivisions. Leave a full
        # untouched hold of the assembled collage after the last panel.
        s = self.seq[i]
        cells = s["cells"]
        elapsed = f - s["start"] - s["post"]
        allotted = s["head"] - s["post"]
        if elapsed >= allotted or allotted < 6:
            return self.plate(i)[0].copy()
        t = unit(elapsed / allotted)
        order = sorted(range(len(cells)), key=lambda k: (cells[k][0], cells[k][1]))
        style = sum(bool(v["cells"]) for v in self.seq[:i]) % 3
        if style == 1:
            order = order[::-1]
        if style == 2:
            order = list(range(len(cells)))
        W, H = self.dims
        a = self.plate(i)[0]
        b = fade(a, 0.35)
        if style in (1, 2) and len(cells) >= 4:
            # A whip-pan across enlargements on every eighth note. Begin
            # with the actual resolution of the image, then pull out to the
            # whole sheet. Preserve the complete group in its later hold.
            order = sorted(range(len(cells)), key=lambda j: (cells[j][0], cells[j][1]))
            if style == 2:
                order = order[::2] + order[1::2]
            progress = unit(t * 1.16) * len(order)
            idx = min(len(order) - 1, int(progress))
            left = np.float32(cells[order[idx]])
            right = np.float32(cells[order[min(idx + 1, len(order) - 1)]])
            k = ease((progress - idx - 0.61) / 0.39)
            x1, y1, x2, y2 = (1 - k) * left + k * right
            whole = ease((t - 0.77) / 0.23)
            src = self.source(i)[0]
            h, w = src.shape[:2]
            hold = min(W / w, H / h)
            z = min(W / ((x2 - x1) * w), H / ((y2 - y1) * h))
            z = z * 0.99 * (1.0 - whole) + whole * hold
            dx = w * z * (0.5 - 0.5 * (x1 + x2)) * (1 - whole)
            dy = h * z * (0.5 - 0.5 * (y1 + y2)) * (1 - whole)
            out = move(src, W, H, z, dx, dy, edge=cv.BORDER_CONSTANT)
            if k > 0.03 and k < 0.97:
                out = cv.blur(out, (1, max(1, round(self.S * 0.018))))
            return out
        p = unit(t * 1.14) * len(cells)
        for step, idx in enumerate(order):
            left, u, r, d = cells[idx]
            x1, y1 = np.rint(self.xy(i, [left, u]) * [W, H]).astype(int)
            x2, y2 = np.rint(self.xy(i, [r, d]) * [W, H]).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            w, h = x2 - x1, y2 - y1
            q = unit(p - step)
            if q <= 0:
                continue
            k = ease(q)
            tile = a[y1:y2, x1:x2]
            if q < 1.0:
                dx = (1 - k) * (0.48 * w) * (1 if left >= 0.5 else -1)
                dy = (1 - k) * (0.50 * h) * (1 if u >= 0.5 else -1)
                if style == 2:
                    b[y1:y2, x1:x2] = mix(
                        b[y1:y2, x1:x2], move(tile, w, h, 1 + 0.31 * (1 - k)), ease(q * 2.1)
                    )
                else:
                    dst = b[y1:y2, x1:x2]
                    if style:
                        dx = 0
                    else:
                        dy = 0
                    put(dst, move(tile, w, h, 1 + 0.14 * (1 - k)), int(dx), int(dy))
            else:
                b[y1:y2, x1:x2] = tile
            if int(p) == step and q < 0.99:
                cv.rectangle(
                    b, (x1, y1), (x2 - 1, y2 - 1), (200, 231, 255), max(1, self.px * 2), cv.LINE_AA
                )
        # Ride the moving camera to the next region without stretching faces.
        progress = p - 0.55
        j = max(0, min(len(cells) - 1, math.floor(progress)))
        r = cells[order[j]]
        r2 = cells[order[min(j + 1, len(cells) - 1)]]
        u = ease(progress - j)
        x, y, w, h = (1 - u) * np.float32(r) + u * np.float32(r2)
        x, y = self.xy(i, [(x + w) / 2, (y + h) / 2])
        z = 1 + (1 - ease((t - 0.60) / 0.40)) * (0.32 if style == 0 else 0.47)
        return move(b, W, H, z, (W * (0.5 - x)) * (z - 1) * 0.91, (H * (0.5 - y)) * (z - 1) * 0.91)

    def relief(self, i, f):
        # Lift the subject across the upper and lower crop marks. The mask
        # and the original are projected together so there is no ghost copy.
        s = self.seq[i]
        W, H = self.dims
        length = s["end"] - s["start"]
        total = length - s.get("reprise_frames", 0)
        t = unit((f - s["start"]) / max(1, total))
        box, alpha = self.subject(i)
        if box is None:
            return self.project(i, t)
        a = self.plate(i)[0]
        x, y, w, h = box
        lx, ty, rx, by = self.aperture(i)
        k = (1 - ease((f - s["start"]) / max(s["head"], 1))) if s["section"] == "peak" else 0.0
        # When the full-view hold ends, the bars return to accent depth.
        k += (
            ease((f - s["end"] + s["tail"]) / max(1.0, (s["tail"] - s.get("reprise_frames", 0)) * 0.67))
            * 0.96
            if s.get("reprise")
            else 0.0
        )
        if k < 0.005:
            return self.project(i, t, 1.0, 0.5, 0.5, 0.39)
        z = 1.0 + 0.12 * k
        center = np.float32([x + 0.5 * w, y + 0.5 * h])
        dx, dy = (np.float32([0.5 * W, 0.5 * H]) - center) * (z - 1.0)
        matte = move(alpha, W, H, z, dx, dy)
        a = move(a, W, H, z, dx, dy)
        top = round(H * ty + (y + 0.28 * h - H * ty) * k)
        bottom = round(H * by - (H * by - y - h * 0.62) * k)
        if "focus" in s and f >= s["end"] - s["tail"]:
            fy = self.xy(i, s["focus"])[1] * H
            line = max(y + 0.32 * h, min(fy - 0.045 * h, y + 0.6 * h))
            bottom = round(H * by - (H * by - line) * k)
        mask = np.ones((H, W), "f")
        mask[max(0, top) : min(H, bottom)] = 0.0
        b = glaze(a, (13, 14, 16), mask)
        if s["section"] == "peak" and f >= s["end"] - s["tail"]:
            b[bottom:] = mix(b[bottom:], a[bottom:], 0.14) if bottom < H else b[bottom:]
        if 0 < top < bottom < H:
            b[max(0, top - self.px) : top] = (129, 180, 206)
            b[bottom : bottom + self.px] = (129, 180, 206)
        # Draw from an unmarked layer so the hair and hand cross the gate.
        c = move(self.plate(i)[0], W, H, z, dx, dy)
        if s["section"] == "peak" and f >= s["end"] - s["tail"]:
            ink = np.zeros((H, W), "uint8")
            title = scale(self.num, 0.89 + 0.09 * k)
            put(ink, title, (W - title.shape[1]) // 2, int(top - 0.77 * title.shape[0]))
            opacity = ink.astype("f") / 255.0 * ease(k)
            b = glaze(b, (16, 20, 34), blur(opacity, self.S * 0.015) * 0.52)
            b = glaze(b, (203, 237, 255), opacity)
            b = self.arc(
                b, (f - s["end"] + s["tail"]) / max(1, s["tail"] - s.get("reprise_frames", 0)), True
            )
        return comp(b, c, matte)

    @lru_cache(1)
    def stock(self):
        # Cream album paper lit by a window with long, oblique shadows.
        light = 1.02 - 0.082 * self.X - 0.20 * (self.X**2 + self.Y**2)
        light -= 0.22 * smooth(10 * (self.X + 0.38 * self.Y - 0.25))
        light -= 0.085 * smooth(12 * (-0.5 - self.X - 0.49 * self.Y))
        paper = cv.resize(light, self.dims)
        paper += np.random.default_rng(77).normal(0, 0.015, paper.shape).astype("f")
        return np.minimum(paper[..., None] * np.float32([189, 219, 240]), 255).astype("uint8")

    def card(self, i):
        s = self.seq[i]
        return (
            s["role"] == "portrait"
            and s["shot"] in ("portrait", "tall", "glide", "vista", "window")
            and s["section"] not in ("end", "pause", "first")
            and min(self.plate(i)[2]) >= 0.43
        )

    def lay(self, canvas, i, t, flight=0.0):
        # Use the four projected corners of a stiff photographic print. Distance
        # to the tabletop controls both the cast shadow and the tilt.
        W, H = self.dims
        img = self.source(i)[0]
        h, w = img.shape[:2]
        side = 1 if i % 2 else -1
        z = min(W / w, H / h)
        g = max(1, round(0.014 * self.S / z))
        paper = cv.copyMakeBorder(img, g, 2 * g, g, g, cv.BORDER_CONSTANT, value=(225, 243, 250))
        h, w = paper.shape[:2]
        box = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        x, y = (box - box.mean(0)).T
        angle = side * math.radians(
            5.65 - 1.55 * ease(t) + 2.15 * math.exp(-6 * t) * math.cos(14 * t) + 23 * flight
        )
        pitch = flight * 0.82
        yaw = side * flight * 0.53
        x, z = x * math.cos(yaw), x * math.sin(yaw)
        y, z = y * math.cos(pitch) + z * math.sin(pitch), z * math.cos(pitch) - y * math.sin(pitch)
        xy = np.stack(
            [x * math.cos(angle) - y * math.sin(angle), y * math.cos(angle) + x * math.sin(angle)], 1
        )
        k = min(0.90 * W / max(1, np.ptp(xy[:, 0])), 0.934 * H / max(1, np.ptp(xy[:, 1])))
        k *= 1 - 0.028 * t + 0.22 * flight
        xy = xy * k / (1.0 + z[:, None] * k / (2.65 * self.S))
        xy += np.float32(
            [W * (0.5 + side * (0.023 + flight * 0.96)), H * (0.50 - 0.78 * flight + 0.014 * t)]
        )
        M = cv.getPerspectiveTransform(box, np.float32(xy))
        shadow = np.zeros((H // 3, W // 3), "uint8")
        delta = self.S * (0.016 + 0.13 * flight)
        cv.fillConvexPoly(
            shadow, ((xy + [0.73 * delta, delta]) / 3).astype("i"), round(157 - 76 * flight)
        )
        canvas = glaze(canvas, (13, 23, 31), blur(shadow, delta * 0.36).astype("f") / 255)
        return cv.warpPerspective(paper, M, self.dims, dst=canvas, borderMode=cv.BORDER_TRANSPARENT)

    def mount(self, i, t, flight=0.0, base=None):
        out = self.stock() if base is None else base
        first = i
        while (
            first and first > i - 3 and self.seq[first]["transition"] == "deal" and self.card(first - 1)
        ):
            first -= 1
        for j in range(first, i):
            out = self.lay(out, j, 1.0)
        return self.lay(out, i, t, flight)

    def on_paper(self, i, t):
        # Track the actual white border. Let the ink land on the blank strip
        # as the camera squares up. Never write a year that is unknown.
        W, H = self.dims
        photo = self.plate(i)[0]
        q = np.float32(self.xy(i, self.seq[i]["border"]) * [W, H])
        a, b, c, d = q
        w = (np.linalg.norm(b - a) + np.linalg.norm(c - d)) * 0.5
        h = (np.linalg.norm(a - d) + np.linalg.norm(b - c)) * 0.5
        factor = min(0.93 * H / h, 0.86 * W / w)
        rect = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
        theta = -0.061
        aligned = (rect * [w, h]) @ np.float32(
            [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]]
        )
        dst = aligned * factor + [W * 0.5, H * 0.5]
        k = ease((t - 0.36) / 0.46)
        to = np.float32(q + (dst - q) * k)
        mat = cv.getPerspectiveTransform(q, to)
        bg = cv.warpPerspective(photo, mat, self.dims, borderMode=cv.BORDER_REFLECT_101)
        if k > 0:
            bgsoft = cv.resize(blur(cv.resize(bg, (W // 5, H // 5)), max(1, 0.006 * self.S)), self.dims)
            mask = np.zeros((H, W), "uint8")
            cv.fillConvexPoly(mask, np.round(to).astype("i"), 255, cv.LINE_AA)
            bg = comp(bg, fade(bgsoft, 0.75), (1 - mask.astype("f") / 255) * k)
        ink = np.zeros((1000, 800), "uint8")
        if self.year:
            m = self.autograph.copy()
            m[:, round(m.shape[1] * ease((t - 0.36) / 0.34)) :] = 0
            put(ink, m, round(372 - 0.5 * m.shape[1]), round(906 - 0.5 * m.shape[0]))
        x = 547 if self.year else 400
        u = np.linspace(0, 2 * pi, 130)
        pts = np.array(
            [
                x - 2.05 * 16 * np.sin(u) ** 3,
                910 - 2.3 * (13 * np.cos(u) - 5 * np.cos(2 * u) - 2 * np.cos(3 * u) - np.cos(4 * u)),
            ]
        ).T
        pts = np.roll(pts, 65, 0)
        stroke(ink, pts / [800, 1000], ease((t - 0.67) / 0.185), 255, 0.005)
        M = cv.getPerspectiveTransform(np.float32((rect + 0.5) * [800, 1000]), to)
        stamp = cv.warpPerspective(ink, M, self.dims)
        bg = glaze(bg, (43, 36, 35), stamp.astype("f") / 282.0)
        return self.sun(bg, 0.8 - 0.66 * t, 0.25, 0.45, 0.29 * sin(t * pi))

    def film(self, a, i, f):
        # Sprockets only in actual spare space. Use a fixed pitch so both
        # exposures travel on a continuous strip.
        W, H = self.dims
        margin = float(1.0 - self.plate(i)[2][1]) * H / 2
        if margin < 0.056 * self.S:
            return a
        s = self.seq[i]
        if s["tail"] >= 12 and margin < 0.083 * self.S:
            return a
        pitch = W / max(9, round(W / (self.S * 0.088)))
        phase = 0.48 - 0.12 * unit((f - s["start"]) / (s["end"] - s["start"]))
        out = a.copy()
        for y in [round(0.028 * self.S), H - round(0.028 * self.S)]:
            for x in np.arange(phase * pitch, W, pitch):
                w, h = round(0.0115 * self.S), round(0.008 * self.S)
                cv.rectangle(
                    out, (round(x) - w, y - h), (round(x) + w, y + h), (142, 166, 181), -1, cv.LINE_AA
                )
        if margin > 0.089 * self.S:
            y = round(0.063 * self.S)
            cv.putText(
                out,
                "   " + str(i + 1).zfill(2) + "   >",
                (round(0.021 * self.S), y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.0006 * self.S,
                (86, 152, 216),
                self.px,
                cv.LINE_AA,
            )
            cv.line(
                out,
                (round(W - 0.17 * self.S), y),
                (round(W - 0.049 * self.S), y),
                (70, 121, 180),
                self.px,
            )
        return mix(a, out, ease((margin / self.S - 0.056) / 0.027))

    def reel(self, a, b, u):
        W, H = self.dims
        w = round(W * 0.036)
        gate = np.full((H, w, 3), (13, 14, 16), "uint8")
        gate[:, w // 2 : w // 2 + self.px] = (100, 174, 237)
        stream = np.concatenate([a, gate, b], 1)
        k = sin(pi * u)
        x = round(u * (W + w))
        c = stream[:, x : x + W]
        # Directional shutter blur only while advancing the reel.
        motion = max(1, round(k * self.S * 0.037))
        c = cv.blur(c, (motion, 1))
        flare = np.exp(-((self.xx - (1.0 - u)) ** 2 / 0.039 + self.yy**2 / 0.44)) * k
        return light(c, flare, (42, 120, 226))

    def arc(self, a, t, peak=False):
        # A single long-exposure curve. At the climax the near subject
        # occludes it as it passes through the letterforms.
        if t <= 0.0 or t >= 1.0:
            return a
        W, H = self.dims
        path = np.linspace(max(0.0, t - 0.53), t, 76)
        if peak:
            x = 1.19 - 1.38 * path
            y = 0.19 + 0.251 * np.sin(pi * path) - 0.065 * path
        else:
            x = -0.09 + 1.17 * path
            y = 0.5 + (0.138 + 0.060 * np.sin(pi * path) - 0.014 * path) * self.S / H
        pts = np.c_[x * W, y * H]
        mask = np.zeros((H, W), "uint8")
        for j in range(1, len(pts)):
            cv.line(
                mask,
                tuple(np.rint(pts[j - 1] * 16).astype("i")),
                tuple(np.rint(pts[j] * 16).astype("i")),
                int(255 * (j / 75) ** 1.5),
                max(1, round(self.S * 0.0025)),
                cv.LINE_AA,
                4,
            )
        x, y = np.rint(pts[-1]).astype(int)
        r = int(self.S * (0.014 + 0.014 * sin(pi * t) ** 4))
        for dx, dy in [(r, 0), (0, r), (0.38 * r, 0.38 * r), (-0.38 * r, 0.38 * r)]:
            cv.line(
                mask, (x - int(dx), y - int(dy)), (x + int(dx), y + int(dy)), 231, self.px, cv.LINE_AA
            )
        cv.circle(mask, (x, y), max(2, int(0.006 * self.S)), 255, -1, cv.LINE_AA)
        gain = ease(t * 6) * ease((1 - t) * 5)
        glow = (
            blur(
                cv.resize(mask, (W // 3, H // 3), interpolation=cv.INTER_AREA), self.S * 0.0035
            ).astype("f")
            / 255.0
        )
        a = light(a, glow * gain * 3, (43, 165, 255))
        return glaze(a, (208, 247, 255), gain * mask.astype("f") / 255.0)

    def body(self, i, f):
        a = self.expose(i, f)
        if self.perforations(i):
            return self.film(a, i, f)
        return a

    def perforations(self, i):
        s = self.seq[i]
        return (
            s["shot"] == "group"
            and s["section"] in ("life", "lift")
            and (
                s["transition"] == "reel"
                or (i + 1 < len(self.seq) and self.seq[i + 1]["transition"] == "reel")
                or (i and self.seq[i - 1]["transition"] == "reel")
            )
        )

    def survey(self, i, t):
        # Outside the normal range: hold the whole original at one edge,
        # and travel along an enlarged, uncropped-in-height/width detail.
        # The animated rule tracks what is currently enlarged.
        W, H = self.dims
        a = self.source(i)[0]
        h, w = a.shape[:2]
        out = np.full((H, W, 3), (12, 14, 16), "uint8")
        g = max(3, 4 * self.px)
        wide = w / h > W / H
        progress = ease(t)
        if wide:
            whole = max(1, round(W * h / w))
            area = H - whole - g
            out[-whole:] = cv.resize(a, (W, whole), interpolation=cv.INTER_AREA)
            factor = area / h
            x = (w * factor - W) * progress
            out[:area] = move(a, W, area, factor, (w * factor - W) * 0.5 - x, 0)
            left = round(W * x / (w * factor))
            out[area : area + g, left : left + max(2, round(W * W / (w * factor)))] = (148, 212, 255)
        else:
            whole = max(1, round(H * w / h))
            area = W - whole - g
            out[:, -whole:] = cv.resize(a, (whole, H), interpolation=cv.INTER_AREA)
            factor = area / w
            y = (h * factor - H) * (1 - progress)
            out[:, :area] = move(a, area, H, factor, 0, (h * factor - H) * 0.5 - y)
            top = round(H * y / (h * factor))
            out[top : top + max(2, round(H * H / (h * factor))), area : area + g] = (148, 212, 255)
        return out

    def button(self, i, t):
        s = self.seq[i]
        a = self.project(i, t, strength=0.35)
        marks = s.get("accent", [])
        if marks:
            for j, point in enumerate(marks):
                x, y = self.xy(i, point)
                # Aim each flourish into available negative space. Keep the
                # entire fan away from the next accent and the picture edge.
                angle = -1.57
                obstacles = (self.xy(i, marks) - [x, y]) * self.dims / self.S
                obstacles = np.delete(obstacles, j, axis=0)
                best = -999.0
                for delta in [0.0, 0.49, -0.49, 0.93, -0.93, 1.27, -1.27]:
                    theta = delta - 1.57
                    end = np.array([math.cos(theta), math.sin(theta)]) * 0.088
                    room = np.min(
                        np.minimum(
                            np.array([x, y]) * self.dims / self.S + end,
                            (1.0 - np.array([x, y])) * self.dims / self.S - end,
                        )
                    )
                    near = np.min(np.linalg.norm(obstacles - end, axis=1), initial=0.20)
                    score = min(0.14, near) + min(0.06, room) - 0.048 * abs(delta)
                    if score > best:
                        angle = theta
                        best = score
                stage = (t - 0.018 - 0.103 * j) * 5.35
                self.scribble(a, x, y, stage, angle, 0.037 * (1 + 0.31 * sin(pi * unit(stage))))
        elif s["role"] == "candid" or s["faces"]:
            x, y, w, h = self.focus(i)
            v = max(0.11, y - h * 0.58 - 0.08)
            if v < y - h * 0.5:
                flourish(a, min(0.88, x + 0.12), v, 0.103, ease((t - 0.02) * 1.83))
        return a

    def expose(self, i, f):
        s = self.seq[i]
        start, end = s["start"], s["end"]
        cue = start + s.get("intro_extra", 0)
        t = unit((f - cue) / (end - cue - 1))
        W, H = self.dims
        if i == 0 and f < start + s["head"]:
            return self.start(i, f)
        if s.get("reprise") and f >= end - s["reprise_frames"]:
            dt = f - (end - s["reprise_frames"])
            # Recall a detail, a crowd, and a compositional match, all of
            # which have already had their own complete, unobscured shot.
            earlier = self.seq[:i]
            safe = [
                j
                for j in range(i)
                if earlier[j]["sha256"] not in (self.seq[-1]["sha256"], s["sha256"])
                and not earlier[j]["cells"]
            ]
            safe = safe or list(range(i))
            ids = [
                max(safe, key=lambda j: len(earlier[j]["faces"]) if not earlier[j]["cells"] else 0),
                max(safe, key=lambda j: earlier[j]["role"] == "play" and bool(earlier[j].get("focus"))),
                max(safe, key=lambda j: earlier[j]["section"] == "pause"),
                i,
            ]
            seen = set()
            for pos in range(3):
                if earlier[ids[pos]]["sha256"] in seen:
                    ids[pos] = next((k for k in safe if earlier[k]["sha256"] not in seen), ids[pos])
                seen.add(earlier[ids[pos]]["sha256"])
            j = min(3, int(dt * 4 / s["reprise_frames"]))
            q = (dt * 4 / s["reprise_frames"]) % 1
            z = ids[j]
            if j == 3 and s["shot"] == "relief":
                a = self.relief(i, f)
                return move(a, W, H, 1.0 + q * 0.12)
            a = self.plate(z)[0]
            x, y = self.xy(z, self.seq[z]["focus"]) if self.seq[z].get("focus") else self.focus(z)[:2]
            zoom = 1.14 + 0.17 * q if j == 0 else 1.48 + 0.14 * q
            return move(
                a,
                W,
                H,
                zoom,
                np.clip(0.5 - x, -0.21, 0.21) * W * (zoom - 1),
                np.clip(0.5 - y, -0.21, 0.21) * H * (zoom - 1),
            )
        if min(self.plate(i)[2]) < 0.43 and not s.get("frame") and not s["cells"]:
            fraction = unit((f - start - s["head"]) / max(1, end - start - s["head"] - s["tail"] - 1))
            return self.survey(i, fraction)
        if s["shot"] == "panels":
            return self.contact(i, f)
        if s["shot"] == "relief":
            return self.relief(i, f)
        if s["section"] == "end":
            return self.button(i, t)
        if s["shot"] == "portal":
            return self.plate(i)[0].copy()
        if s["section"] == "pause" and s.get("border"):
            return self.on_paper(i, t)
        if s["section"] == "pause" or (s.get("focus") and s["shot"] == "group" and s["tail"] >= 12):
            k = ease((f - end + s["tail"]) / (0.71 * max(s["tail"], 1)))
            cx, cy, fw, fh = self.focus(i)
            x, y = self.xy(i, s.get("focus")) if s.get("focus") else (cx, cy)
            zoom = 1.0 + k * max(0.0, min(0.42, 0.97 / fw - 1, 0.86 / fh - 1))
            if self.perforations(i) and self.plate(i)[2][1] <= 1.0 - 0.166 * self.S / H:
                limit = 1.0 + (1.0 - self.plate(i)[2][1] - 0.166 * self.S / H) * 0.80
                zoom = min(zoom, limit)
                y = 0.5
            mx = np.clip(x, 0.5 / zoom, 1.0 - 0.5 / zoom)
            my = np.clip(y, 0.5 / zoom, 1.0 - 0.5 / zoom)
            a = self.project(i, t, zoom, 0.5 + (mx - 0.5) * k, 0.5 + (my - 0.5) * k, 0.33)
            if s["shot"] == "print":
                self.dust(a, t)
                a = self.sun(a, 0.19 + 0.6 * t, 0.27, 0.38, 0.37)
            return a
        if self.card(i):
            return self.mount(i, t)
        a = self.project(i, t, strength=0.86)
        if s["shot"] == "glide" and s["role"] == "portrait":
            a = self.sun(a, 0.12 + 0.7 * t, 0.36, 0.32, 0.42)
        return a

    def dive(self, i, f, t):
        a = self.plate(i - 1)[0]
        b = self.body(i, f)
        W, H = self.dims
        frame = np.float32(self.xy(i - 1, self.seq[i - 1]["frame"]) * [W, H])
        asp = (np.linalg.norm(frame[1] - frame[0]) + np.linalg.norm(frame[3] - frame[2])) / (
            np.linalg.norm(frame[2] - frame[1]) + np.linalg.norm(frame[3] - frame[0])
        )
        unitbox = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        # The screen flies to the camera. The inner image is revealed through
        # the real perspective quad, widening only at the very end.
        gain = ease((t - 0.13) / 0.87)
        ratio = float(asp / (W / H))
        size = np.float32([W * max(1.0, ratio), H * max(1.0, 1 / ratio)])
        target = (unitbox / [W, H] - 0.5) * size * 1.02 + [W * 0.5, H * 0.5]
        quad = np.float32((1 - gain**2) * frame + gain**2 * target)
        plate = cv.warpPerspective(a, cv.getPerspectiveTransform(frame, quad), self.dims)
        alpha = np.zeros((H, W), "uint8")
        cv.fillConvexPoly(alpha, quad.astype("i"), 255, cv.LINE_AA)
        # The replacement image keeps its photographic aspect throughout.
        rw, rh = self.plate(i)[2]
        v0 = min(rw * W / size[0], rh * H / size[1])
        scale0 = v0 + (1.03 - v0) * ease((t - 0.59) / 0.41)
        source = (target - [W * 0.5, H * 0.5]) * scale0 + [W * 0.5, H * 0.5]
        front = cv.warpPerspective(
            b,
            cv.getPerspectiveTransform(np.float32(source), quad),
            self.dims,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=(13, 14, 16),
        )
        v = comp(plate, front, blur(alpha, self.S * 0.0016).astype("f") * (ease(t * 3.44) / 255.0))
        return self.sun(v, 0.5, 0.45, 0.41, 0.30 * math.sin(t * pi) ** 4)

    def cut(self, i, f):
        s = self.seq[i]
        typ = s["transition"]
        span = s["pre"] + s["post"]
        t = unit((f - s["start"] + s["pre"] + 0.5) / span)
        u = ease(t)
        W, H = self.dims
        if typ == "enter":
            return self.dive(i, f, t)
        if typ == "deal" and self.card(i):
            previous = None
            if not self.card(i - 1):
                previous = mix(self.body(i - 1, f), self.stock(), ease(t * 1.4))
            r = 1.0 - ease(t * 1.10)
            d = self.mount(i, 0.0, r, previous)
            if 0.05 < r < 0.94:
                return cv.blur(d, (max(1, round(self.S * 0.013 * sin(pi * r))), 1))
            return d
        a = self.body(i - 1, f)
        b = self.body(i, f)
        if typ == "reel":
            return self.reel(a, b, u)
        if typ == "button":
            if f < s["start"]:
                return fade(a, 1.0 - 0.98 * u)
            return b
        if typ == "match":
            return move(a, W, H, 1.0 + 0.115 * u) if t < 0.5 else move(b, W, H, 1.0 + 0.115 * (1 - u))
        if typ == "through":
            z = self.plate(i - 1)[1]
            return comp(a, b, smooth((u * 1.55 - z - 0.04) * 5))
        if typ == "snap":
            m = smooth((u * 0.61 - np.abs(self.yy - 0.5)) * 48)
            return self.sun(comp(a, b, m), 0.5, 0.51, 0.68, math.sin(pi * u) * 1.4)
        if typ in ("depth", "pop", "burst"):
            z = self.plate(i if typ != "depth" else i - 1)[1]
            if typ == "depth":
                mask = smooth((u * 1.5 - 0.6 * z - self.xx * 0.67 - 0.03) * 7.0)
            else:
                mask = smooth((1.72 * u + 0.83 * z - 0.87 - 0.60 * self.xx) * 8.0)
            d = comp(a, b, mask)
            if typ == "burst":
                d = self.sun(d, 0.48, 0.5, 0.55, 0.93 * math.sin(pi * u))
            return d
        if typ in ("lift", "shuffle"):
            a = move(a, W, H, 1.0 + u * 0.26)
            d = comp(a, b, smooth(12 * (u * 1.18 - self.xx * 0.99 - 0.017)))
            if typ == "lift":
                d = self.sun(d, 0.5, 0.42, 0.67, math.sin(pi * u) * 1.07)
            return d
        if typ == "strip":
            mask = smooth((1.47 * u - 0.2 * np.floor(4 * self.yy) - 0.69 * (1.0 - self.xx) - 0.05) * 16)
            return comp(a, b, mask)
        tilt = typ == "tilt"
        stack = np.concatenate([b, a], axis=0) if tilt else np.concatenate([a, b], axis=1)
        x = 0 if tilt else round(W * u)
        y = round(H * (1.0 - u)) if tilt else 0
        size = max(1, round(self.S * 0.069 * math.sin(pi * u)))
        return cv.blur(stack[y : y + H, x : x + W], (1, size) if tilt else (size, 1))

    def frame(self, f):
        if f >= self.seq[-1]["end"] - 6:
            return self.book.ending(f - self.seq[-1]["end"])
        i = bisect_right(self.starts, f) - 1
        if i + 1 < len(self.seq) and f >= self.seq[i + 1]["start"] - self.seq[i + 1]["pre"]:
            a = self.cut(i + 1, f)
        elif f < self.starts[i] + self.seq[i]["post"]:
            a = self.cut(i, f)
        else:
            a = self.body(i, f)
        return a
