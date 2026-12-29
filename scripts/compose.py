"""Geometry-only visual cues. No person identification or path-based rules."""

import cv2 as cv
import numpy as np


def print_border(a):
    # A pale physical print has several clean edges and a blank lower margin.
    h, w = a.shape[:2]
    hue, s, v = cv.split(cv.cvtColor(a, cv.COLOR_BGR2HSV))
    blank = ((s < 54) & (v > 168)).astype("uint8") * 255
    regions = cv.morphologyEx(blank, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    for c in sorted(
        cv.findContours(regions, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
        reverse=True,
    )[:6]:
        area = cv.contourArea(c) / (w * h)
        if not 0.17 < area < 0.87:
            continue
        p = cv.approxPolyDP(c, 0.023 * cv.arcLength(c, True), True)
        if len(p) != 4 or not cv.isContourConvex(p):
            continue
        p = np.float32(p[:, 0, :])
        if cv.contourArea(p, oriented=True) < 0:
            p = p[::-1]
        p = np.roll(p, -np.argmin(p.sum(1)), axis=0)
        xy = p / [w, h]
        if xy.min() < 0.008 or xy.max() > 0.992:
            continue
        edge = np.roll(p, -1, axis=0) - p
        side = np.linalg.norm(edge, axis=1)
        if side.min() < 0.26 * min(w, h) or max(side) / min(side) > 2.25:
            continue
        u = edge / side[:, None]
        if abs((u * np.roll(u, 1, axis=0)).sum(1)).max() > 0.29:
            continue
        mat = cv.getPerspectiveTransform(p, np.float32([[0, 0], [159, 0], [159, 199], [0, 199]]))
        b = cv.warpPerspective(blank, mat, (160, 200))
        if (
            min(
                b[3:9].mean(), b[10:170, 3:9].mean(), b[10:170, -9:-3].mean(), b[177:196, 15:145].mean()
            )
            < 183
        ):
            continue
        if b[25:140, 20:140].mean() > 152:
            continue
        return xy.round(5).tolist()
    return None


def motifs(a, faces):
    """Look for small similarly coloured accents spaced apart within the shot."""
    if len(faces) > 2:
        return []
    a = cv.resize(a, (360, 360), interpolation=cv.INTER_AREA)
    h, s, v = cv.split(cv.cvtColor(a, cv.COLOR_BGR2HSV))
    mask = (s >= 188) & (v >= 145)
    if not 0.006 < mask.mean() < 0.15:
        return []
    top = []
    for hue in range(0, 180, 10):
        m = mask & (np.abs((h.astype("i") - hue + 90) % 180 - 90) < 5)
        if not 0.005 < m.mean() < 0.078:
            continue
        m = cv.morphologyEx(m.astype("uint8"), cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
        count, lab, stats, centers = cv.connectedComponentsWithStats(m)
        objects = []
        for k, (x, y, w, hh, area) in enumerate(stats[1:], 1):
            if min(x, 360 - x - w, y, 360 - y - hh) < 10 or not 232 < area < 2280:
                continue
            if min(w, hh) / max(w, hh) < 0.43 or area / (w * hh) < 0.29:
                continue
            if any(
                abs((x + w * 0.5) / 360 - cx) < fw * 0.54 and abs(y / 360 - cy) < fh * 0.60
                for cx, cy, fw, fh in faces
            ):
                continue
            upper = max(0, y - round(0.63 * w))
            local = m[upper : y + 1, x + w // 4 : x + 3 * w // 4]
            top_y = upper + int(np.argmax(local.any(axis=1))) if local.any() else y
            objects.append((int(area), float(x + w * 0.5) / 360.0, float(top_y) / 360.0))
        if not 3 <= len(objects) <= 7:
            continue
        med = np.median([area for area, x, y in objects])
        points = []
        for area, x, y in sorted(objects, reverse=True):
            if not 0.52 * med < area < 1.88 * med:
                continue
            if all(np.hypot(x - ox, y - oy) > 0.087 for ox, oy in points):
                points.append([round(x, 4), round(y, 4)])
        if (
            len(points) >= 3
            and np.linalg.norm(np.ptp(points, axis=0)) > 0.34
            and len(points) > len(top)
        ):
            top = points
    return sorted(top)[:5]


def read_cues(a, faces, cells, frame):
    cues = {}
    if cells or frame:
        return cues
    if min(a.shape[:2]) < 60:
        return cues
    border = print_border(a)
    if border:
        cues["border"] = border
        cues["focus"] = np.mean(np.asarray(border), 0).round(5).tolist()
        return cues
    motifs_found = motifs(a, faces)
    if motifs_found:
        cues["accent"] = motifs_found
    # Use area and scale to distinguish a foreground portrait from spectators.
    relevant = [f for f in faces if 0.05 < f[0] < 0.95 and 0.1 < f[1] < 0.87]
    if relevant:
        face = max(relevant, key=lambda f: f[2] * f[3])
        x, y, w, h = face
        if len(relevant) >= 2 and h > 0.16:
            cues["close_pair"] = True
            cues["focus"] = [x, y]
        if len(relevant) == 1:
            cues["subject"] = [x, y]
    return cues
