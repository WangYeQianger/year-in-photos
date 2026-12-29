"""The same constellation of prints flies out at the opening and returns
at the close. Both sequences scale with the short side of the canvas."""

from functools import lru_cache
from math import cos, pi, sin

import cv2 as cv
import numpy as np
from lettering import write
from PIL import Image, ImageDraw, ImageFont
from plan import FPS, MEDIA, file_hash, read

INTRO = round(1.6 * FPS)
SETTLED = round(0.3 * FPS)
RELEASE = SETTLED + round(1.8 * FPS)
CODA = 2 * FPS


def titles(year):
    if year and int(year) < 9999:
        return "我的 " + year, f"{int(year) + 1:04d}，等你入镜"
    return ("我的 " + year if year else "我的这一年"), "明年，等你入镜"


def sat(t):
    return max(0.0, min(1.0, t))


def ease(t):
    t = sat(t)
    return t * t * (3.0 - 2.0 * t)


def over(pic, matte, ink, alpha=1.0):
    # Limit alpha compositing to the extent of the ink.
    if alpha <= 0:
        return
    x, y, w, h = cv.boundingRect(matte)
    if w * h == 0:
        return
    region = pic[y : y + h, x : x + w]
    m = matte[y : y + h, x : x + w].astype("f") * (alpha / 255.0)
    color = np.empty_like(region)
    color[:] = ink
    region[:] = cv.blendLinear(region, color, 1.0 - m, m)


def layer(img, stencil, cx, cy, tilt=0.0):
    h, w = stencil.shape
    x, y = round(cx - w * 0.5), round(cy - h * 0.5)
    if tilt:
        m = cv.getRotationMatrix2D((w * 0.5, h * 0.5), tilt, 1.0)
        pad = round(w * 0.105)
        m[:, 2] += pad
        stencil = cv.warpAffine(stencil, m, (w + 2 * pad, h + 2 * pad))
        x -= pad
        y -= pad
        h, w = stencil.shape
    left, t = max(x, 0), max(y, 0)
    r, b = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if left < r and t < b:
        a = img[t:b, left:r]
        cv.max(a, stencil[t - y : b - y, left - x : r - x], dst=a)


@lru_cache(22)
def numeral(c, dim):
    font = ImageFont.truetype(str(MEDIA / "BodoniModa.ttf"), 480)
    im = Image.new("L", (620, 650))
    ImageDraw.Draw(im).text((310, 320), c, anchor="mm", fill=255, font=font)
    im = np.array(im.crop(im.getbbox()))
    h, w = im.shape
    return cv.resize(im, (round(w * dim / h), dim), interpolation=cv.INTER_AREA)


def glint(frame, x, y, size, brightness=1.0):
    # Four-point pinprick, with a broader warm halo and a narrow core.
    if brightness <= 0 or size < 1:
        return
    r = round(2.2 * size)
    x0, y0 = max(0, round(x) - r), max(0, round(y) - r)
    x1, y1 = min(frame.shape[1], round(x) + r + 1), min(frame.shape[0], round(y) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    region = frame[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    u, v = (xx - x) / size, (yy - y) / size
    rr = u * u + v * v
    a = (
        np.exp(-rr / 0.62) * 0.32
        + np.exp(-rr / 0.046) * 0.76
        + np.exp(-(np.abs(u * v) * 95 + 1.62 * rr)) * 1.32
    )
    s = (a * brightness)[:, :, None] * [83, 175, 252]
    region[:] = np.minimum(region + s, 255).astype("uint8")


class Bookends:
    def __init__(self, sty):
        self.sty = sty
        self.W, self.H = sty.dims
        self.S = sty.S
        self.yy, self.xx = sty.yy, sty.xx
        self.year = sty.year
        self.next = f"{int(sty.year) + 1:04d}" if sty.year and int(sty.year) < 9999 else None
        self.seq = sty.seq
        self.cached = {}
        self.last = None
        self.sky = None
        self.constellation = []
        seen = set()
        # The foreground print is always the final shot, including if the
        # same photograph appears more than once in the input directory.
        for i in [len(self.seq) - 1, *range(len(self.seq) - 1)]:
            ident = self.seq[i]["sha256"]
            if ident not in seen:
                self.constellation.append(i)
                seen.add(ident)
        n = min(12, len(self.constellation))
        if len(self.constellation) > n:
            self.constellation = [
                self.constellation[j]
                for j in np.linspace(0, len(self.constellation) - 1, n).round().astype(int)
            ]
        self.ids = self.constellation
        self.stars = np.random.default_rng(421).random((160, 4))

    def print_source(self, i):
        if i not in self.cached:
            s = self.seq[i]
            path = self.sty.folder / s["file"]
            if file_hash(path) != s["sha256"]:
                raise RuntimeError("Album changed during export")
            a = read(path)[0]
            h, w = a.shape[:2]
            k = min(0.38 * self.S / max(w, h), 1.0)
            self.cached[i] = cv.resize(
                a, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv.INTER_AREA
            )
        return self.cached[i]

    def photo(self, bg, im, x, y, size, angle, pitch, yaw, opacity=1.0, rim=1.0, full=False):
        if opacity < 0.008 or size < 3:
            return
        h, w = im.shape[:2]
        # A pinhole camera projects real rotated planes, each in its own ratio.
        w0, h0 = np.float32([w, h]) * (size / max(w, h))
        U = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        mat = np.float32([[cos(angle), sin(angle)], [-sin(angle), cos(angle)]])

        def corners(uv):
            a = uv[:, 0]
            b = uv[:, 1]
            z = -a * sin(yaw) + b * sin(pitch) * cos(yaw)
            points = np.stack([a * cos(yaw) + b * sin(pitch) * sin(yaw), b * cos(pitch)], 1)
            return np.float32(points @ mat / (1 + z[:, None] / (1.47 * max(size, self.S))) + [x, y])

        quad = corners(U * [w0 * 0.5, h0 * 0.5])
        frame = corners(U * [w0 * 0.5, h0 * 0.5] + (U * [0.035, 0.055] + [0.0, 0.019]) * size * rim)
        left, t, rw, rh = cv.boundingRect(frame)
        margin = round(0.08 * size)
        r = min(left + rw + margin, self.W)
        b = min(t + rh + margin, self.H)
        left = max(0, left - margin)
        t = max(0, t - margin)
        if left >= r or t >= b:
            return
        quad -= np.float32([left, t])
        frame -= np.float32([left, t])
        size2 = (r - left, b - t)
        region = bg[t:b, left:r]
        temp = region.copy() if opacity < 0.999 else region
        if rim > 0.05:
            shade = np.zeros((size2[1] // 4 + 1, size2[0] // 4 + 1), "uint8")
            cv.fillConvexPoly(
                shade, np.rint((frame + [0.015 * size, 0.031 * size]) / 4).astype("i"), 118
            )
            shade = cv.GaussianBlur(shade, (0, 0), max(0.5, size * 0.008))
            over(temp, cv.resize(shade, size2), (9, 10, 17), rim)
        if rim > 0.001:
            cv.fillConvexPoly(temp, np.rint(frame * 16).astype("i"), (215, 238, 247), cv.LINE_AA, 4)
        pts = (U + 1) * np.float32([w * 0.5, h * 0.5])
        m = cv.getPerspectiveTransform(pts, quad)
        if full or (size >= self.S * 0.067 and min(h, w) > 1):
            # Supersample the silhouette of the closest moving print.
            src = cv.warpPerspective(im, m, size2, borderMode=cv.BORDER_REPLICATE)
            msk = np.zeros((size2[1], size2[0]), "uint8")
            cv.fillConvexPoly(msk, np.rint(quad * 16).astype("i"), 255, cv.LINE_AA, 4)
            alpha = msk.astype("f") / 255.0
            temp[:] = cv.blendLinear(temp, src, 1.0 - alpha, alpha)
        else:
            cv.warpPerspective(im, m, size2, dst=temp, borderMode=cv.BORDER_TRANSPARENT)
        if opacity < 0.999:
            cv.addWeighted(region, 1.0 - opacity, temp, opacity, 0, dst=region)

    def ring(self, bg, t, opening=False):
        W, H, S = self.W, self.H, self.S
        n = len(self.ids)
        if n == 1:
            return
        if opening and t > 0.55:
            return
        dx = 0.48 * W - 0.072 * S
        dy = 0.47 * H - 0.096 * S
        if n <= 5:
            dx = min(dx, 0.44 * W - 0.075 * S)
        if opening:
            dx *= 1.21 + 2.43 * t
            dy *= 1.10 + 2.35 * t
        else:
            # Ribbons ease into position and continue their slow drift.
            zoom = 1.0 + 0.85 * (1.0 - ease((t + 0.18) / 0.53))
            dx *= zoom
            dy *= zoom
        if not opening:
            # Several fast, short light traces describe a shared orbit.
            for vec, start in ((1.0, 0.02), (-1.0, 0.31)):
                age = sat((t - start) / 0.59)
                phase = 1.9 * age
                if 0.0 < age < 1.0:
                    a = np.linspace(-0.21 + phase - 1.01, -0.21 + phase, 58)
                    xy = np.c_[
                        W * 0.5 + vec * (dx - 0.018 * S) * np.sin(a),
                        H * 0.5 + vec * (dy - 0.024 * S) * np.cos(a) - vec * 0.033 * S * np.sin(a),
                    ]
                    mask = np.zeros((H, W), "uint8")
                    for k in range(1, len(xy)):
                        cv.line(
                            mask,
                            tuple(np.rint(16 * xy[k - 1]).astype("i")),
                            tuple(np.rint(16 * xy[k]).astype("i")),
                            round(178 * (k / len(xy)) ** 1.8),
                            max(1, round(S * 0.0016)),
                            cv.LINE_AA,
                            4,
                        )
                    over(bg, mask, (90, 187, 255), sin(pi * age))
                    glint(bg, *xy[-1], S * 0.028, sin(pi * age))
        for j, i in enumerate(self.ids):
            if j == 0:
                continue
            if opening and (i == 0 or (n >= 8 and j % 2 == 0)):
                continue
            a = 2 * pi * j / n
            a += (
                (-0.35 + 0.34 * ease(t / 0.58))
                if opening
                else (0.61 * (1 - ease((t + 0.17) / 0.64)) - 0.095 * t)
            )
            scale = 1.0 + 0.16 * cos(a) + 0.085 * sin(3 * a)
            size = min(0.21, 1.796 / n) * S * scale
            angle = 0.25 * sin(a - 0.31) + 0.079 * cos(j * 3.7)
            pitch = 0.19 * cos(a) + 0.094 * sin(a * 3)
            yaw = -0.49 * sin(a)
            x = W * 0.5 + dx * sin(a)
            y = H * 0.5 + dy * cos(a) - 0.033 * S * sin(a)
            if opening:
                size *= 1.39 + 1.42 * t
                angle += t * 1.04
                opacity = (1 - ease((t - 0.27) / 0.20)) * 0.97
            else:
                opacity = ease((t + 0.18) / 0.31) * (0.85 + 0.15 * cos(a))
            if not opening:
                # Let the prints bank into their final orbit without clipping
                # their outer corners once the whole year is visible.
                settle = ease((t - 0.235) / 0.22)
                safe_x = 0.568 * size + S * 0.009
                safe_y = 0.618 * size + S * 0.009
                x += settle * (max(safe_x, min(W - safe_x, x)) - x)
                y += settle * (max(safe_y, min(H - safe_y, y)) - y)
            if x + size < 0 or y + size < 0 or x - size > W or y - size > H:
                continue
            self.photo(bg, self.print_source(i), x, y, size, angle, pitch, yaw, opacity)

    def date(self, bg, cy, span, amount, opening=False, hold=1.0):
        S, W, H = self.S, self.W, self.H
        length = S * span
        matte = np.zeros((H, W), "uint8")
        accent = np.zeros_like(matte)
        opacity = hold if opening else ease((amount - 0.006) / 0.05)
        if opacity <= 0:
            return
        if not self.year or (not opening and not self.next):
            phrase = "这一年" if opening else "明年"
            layer(matte, write(phrase, 1.0, round(length * 0.305)), W * 0.5, cy, 4)
        else:
            fontheight = round(length * 0.29)
            digits = [numeral(c, fontheight) for c in self.year]
            after = [numeral(c, fontheight) for c in (self.next or self.year)]
            gap = 0.012 * length
            widths = [max(a.shape[1], b.shape[1]) for a, b in zip(digits, after)]
            x = W * 0.5 - (sum(widths) + gap * 3) * 0.5
            for j, (a, b) in enumerate(zip(digits, after)):
                centre = x + widths[j] * 0.5
                if opening:
                    age = sat((amount - 0.04 * j) / (1.0 - 0.04 * j))
                    speed = (1.0 - age) ** 3 * (0.15 + 0.04 * j)
                    top = cy + 0.107 * speed * (-1 if j % 2 else 1) * S
                    z = 1.0 + 0.205 * speed
                    glyph = cv.resize(a, None, fx=z, fy=z)
                    layer(
                        matte,
                        glyph,
                        centre + (centre - W * 0.5) * speed * 0.179,
                        top,
                        (-1 if j % 2 else 1) * speed * 18,
                    )
                elif self.year[j] == self.next[j]:
                    layer(matte, a, centre, cy)
                else:
                    # Roll through only the changed positions, including a
                    # carry at a decade boundary. The new digit lands at .4 s.
                    u = ease((amount - 0.054 + 0.014 * (3 - j)) / 0.152)
                    h = fontheight
                    window = np.zeros((h, widths[j] + 2), "uint8")
                    layer(window, a, window.shape[1] * 0.5, h * (0.5 - 1.08 * u))
                    layer(window, b, window.shape[1] * 0.5, h * (1.58 - 1.08 * u))
                    if 0 < u < 1:
                        window = cv.blur(window, (1, max(1, round(h * 0.063 * sin(pi * u)))))
                    layer(accent, window, centre, cy)
                x += widths[j] + gap
        # A narrow warm rim and atmospheric shadow keep the serif hairlines.
        combined = cv.max(matte, accent)
        shadow = cv.resize(combined, (W // 3, H // 3), interpolation=cv.INTER_AREA)
        shadow = cv.GaussianBlur(shadow, (0, 0), max(0.6, S * 0.0039))
        over(bg, cv.resize(shadow, (W, H)), (7, 10, 15), opacity * 0.86)
        over(bg, matte, (218, 242, 255), opacity)
        over(bg, accent, (111, 202, 255), opacity)

    def calligraphy(self, bg, phrase, x, y, height, age, opacity, tilt):
        if opacity < 0.01 or age <= 0:
            return
        stamp = np.zeros((self.H, self.W), "uint8")
        label = write(phrase, round(ease(age), 3), round(height))
        layer(stamp, label, x, y, tilt)
        shade = cv.GaussianBlur(stamp, (0, 0), max(0.5, 0.0025 * self.S))
        over(bg, np.roll(shade, max(1, int(0.003 * self.S)), axis=0), (7, 12, 23), opacity * 0.86)
        over(bg, stamp, (128, 213, 255), opacity)
        return stamp

    def opening(self, f):
        from look import glaze, move

        W, H, S = self.W, self.H, self.S
        s = self.seq[0]
        t = sat(f / max(1, s["head"]))
        # The photographs keep moving while the type is locked in place.
        out = 1 - ease((f - RELEASE) / max(1, s["head"] - RELEASE))
        arrival = sat(f / SETTLED)
        drift = (1.0 - arrival) ** 3
        a = self.sty.plate(0)[0]
        roll = -10 if s["role"] == "open" else 4
        burst = (1.0 - t) ** 3
        bg = move(
            a,
            W,
            H,
            1 + (0.30 if s["role"] == "open" else 0.18) * burst + 0.025 * out,
            0,
            0,
            roll * burst,
        )
        if min(self.sty.plate(0)[2]) < 0.97:
            glow = self.night(t)
            gap = cv.inRange(bg, (13, 14, 16), (13, 14, 16))
            gap = cv.erode(gap, np.ones((5, 5), "uint8"))
            # Apply the starfield only to the unoccupied matte.
            painting = gap.copy()
            canvas = np.zeros((H + 2, W + 2), "uint8")
            for point in (
                (0, 0),
                (W - 1, 0),
                (0, H - 1),
                (W - 1, H - 1),
                (W // 2, 0),
                (0, H // 2),
                (W - 1, H // 2),
                (W // 2, H - 1),
            ):
                if painting[point[1], point[0]] == 255:
                    cv.floodFill(painting, canvas, point, 32)
            g = (painting == 32).astype("f") * out
            bg = cv.blendLinear(bg, glow, 1.0 - g, g)
        dim = (0.34 + 0.15 * np.exp(-((self.xx - 0.5) ** 2 + (self.yy - 0.5) ** 2) / 0.18)) * out
        bg = glaze(bg, (26, 19, 16), dim)
        self.sty.dust(bg, t)
        self.ring(bg, t, True)
        y = H * 0.50 + 0.031 * S + 0.014 * S * drift
        self.date(bg, y, 0.686, arrival, True, out)
        self.calligraphy(
            bg,
            "我的",
            W * 0.5 - 0.008 * S,
            y - (0.183 + 0.020 * drift) * S,
            S * 0.128,
            0.515 + 0.485 * arrival,
            out,
            7.0,
        )
        bg = self.sty.arc(bg, sat((f - INTRO / 2) / INTRO))
        return self.sty.sun(bg, 0.18 + 0.69 * t, 0.6, 0.255, 0.30 * sin(pi * t))

    def night(self, t):
        W, H, S = self.W, self.H, self.S
        if self.sky is None:
            # Diffuse the first photograph until only its lighting remains.
            a = cv.resize(self.sty.plate(0)[0], (84, 90), interpolation=cv.INTER_AREA)
            wash = cv.resize(cv.GaussianBlur(a, (0, 0), 13), (W, H))
            r = (self.xx - 0.5) ** 2 + (self.yy - 0.48) ** 2
            color = np.float32([22.0, 14.0, 10.0]) + np.exp(-r[:, :, None] * 7.5) * [34.0, 21.0, 12.0]
            color += np.exp(-((self.xx - 0.15) ** 2 + (self.yy - 0.68) ** 2)[:, :, None] * 10.0) * [
                0.0,
                11.0,
                29.0,
            ]
            self.sky = cv.addWeighted(cv.resize(color.astype("uint8"), (W, H)), 1.0, wash, 0.107, 0)
            grain = np.random.default_rng(121).normal(0.0, 1.8, (H, W)).astype("int16")
            self.sky = np.clip(self.sky.astype("int16") + grain[..., None], 0, 255).astype("uint8")
        bg = self.sky.copy()
        for j, (x, y, p, w) in enumerate(self.stars):
            u = (x - 0.5) * (1.061 - 0.095 * t) + 0.5
            v = (y - 0.5) * (1.061 - 0.095 * t) + 0.5
            lum = int((0.78 + 0.22 * cos(13 * t + j)) * (75 + 168 * p))
            cv.circle(
                bg,
                (round(u * W), round(v * H)),
                int(S * 0.00189 * w),
                (int(0.87 * lum), lum, min(255, round(1.22 * lum))),
                -1,
                cv.LINE_AA,
            )
            if j % 23 == 0 and not (0.205 < u < 0.795 and 0.33 < v < 0.67):
                glint(bg, u * W, v * H, S * 0.017, 0.58 + 0.35 * cos(16 * t + j))
        return bg

    def trace(self, bg, t):
        W, H, S = self.W, self.H, self.S
        p = sat((t - 0.19) / 0.45)
        if p <= 0:
            return
        # One pen flourish trails behind the words and kicks up a star.
        a = np.linspace(0, p, 110)
        x = W * 0.5 + S * (a * 0.443 - 0.216)
        y = H * 0.5 + S * (0.211 - 0.021 * np.sin(a * 2.5) - 0.043 * a)
        points = np.rint(np.stack([x, y], 1) * 16).astype("i")
        mask = np.zeros((H, W), "uint8")
        cv.polylines(mask, [points], False, 201, max(1, round(0.00245 * S)), cv.LINE_AA, 4)
        over(bg, mask, (79, 182, 255), 0.90)
        glint(
            bg, x[-1], y[-1], S * (0.022 + 0.016 * sin(pi * p)), 0.93 - 0.49 * ease((t - 0.66) / 0.24)
        )

    def ending(self, f):
        # Start six frames before the original fade; the previous exposure
        # remains intact through its last clear frame.
        W, H, S = self.W, self.H, self.S
        t = f / CODA
        if self.last is None:
            self.last = self.sty.body(len(self.seq) - 1, self.seq[-1]["end"] - 7)
        if f <= -6:
            return self.last.copy()
        bg = self.night(t)
        self.ring(bg, t)
        k = ease((t + 0.1) / 0.253)
        retreat = 1.0 - (1.0 - k) ** 1.76
        n = len(self.ids)
        angle = -0.08 + 0.055 * t
        size = S * (0.182 if n >= 7 else 0.203)
        xc = W * 0.5 - S * 0.021 * sin(t * 1.43)
        yc = 0.97 * H - 0.104 * S
        # The final shot visibly joins the arc of earlier prints.
        # Leave letterboxing outside the returning print whenever possible.
        crop = self.last
        shot = self.seq[-1]
        rel = self.sty.plate(len(self.seq) - 1)[2]
        if min(rel) >= 0.43 and not shot["cells"] and shot["shot"] not in ("relief", "panels"):
            cw, ch = np.rint(rel * [W, H]).astype(int)
            left, t0 = (W - cw) // 2, (H - ch) // 2
            crop = self.last[t0 : t0 + ch, left : left + cw]
        self.photo(
            bg,
            crop,
            W * 0.5 * (1 - retreat) + xc * retreat,
            H * 0.5 * (1 - retreat) + yc * retreat,
            size + (max(crop.shape[:2]) - size) * (1.0 - retreat),
            angle * retreat,
            0.21 * retreat,
            -0.09 * retreat,
            1.0,
            retreat,
            True,
        )
        y = H * 0.5 - (0.031 + 0.027 * ease((t + 0.06) / 0.33)) * S
        if f >= 1:
            self.date(bg, y, 0.592 + 0.059 * ease((t + 0.04) / 0.36), t)
        self.calligraphy(
            bg, "等你入镜", W * 0.5, H * 0.5 + 0.105 * S, 0.103 * S, (t - 0.171) / 0.301, 1.0, 4.0
        )
        self.trace(bg, t)
        if t < 0.44:
            glint(
                bg,
                W * 0.5 + 0.238 * S,
                y - 0.074 * S,
                max(1, 0.041 * S),
                sin(pi * sat((t - 0.105) / 0.306)) ** 3,
            )
        if f >= CODA - 6:
            gain = ease((CODA - 1 - f) / 6.0)
            bg = cv.convertScaleAbs(bg, alpha=gain)
        return bg
