"""Conservative rectangular collage detection on a downsampled BGR image."""

import cv2
import numpy as np


def _strength(image):
    """Evidence for a vertical seam at each pixel, independent of colour."""
    delta = cv2.absdiff(image[:, 2:], image[:, :-2])
    d = cv2.max(cv2.max(delta[..., 0], delta[..., 1]), delta[..., 2]).astype(np.float32)
    # Compare a narrow jump with the surrounding texture. This suppresses
    # detail such as foliage or lettering even when its contrast is high.
    nearby = (
        cv2.boxFilter(d, -1, (17, 1), normalize=False) - cv2.boxFilter(d, -1, (5, 1), normalize=False)
    ) / 12
    peak = cv2.dilate(d, np.ones((1, 11), np.uint8))
    score = 0.4 * d / (d + nearby + 14) + 0.4 * d / (peak + 6) + 0.2 * np.minimum(d / 23, 1)
    return np.pad(score, ((0, 0), (1, 1)))


def _best(field, image, margin):
    if field.shape[1] <= 2 * margin:
        return 0.0, 0
    inner = field[:, margin:-margin]
    # A seam must span the current rectangle. Partial edges from a building
    # or a neighbouring, staggered panel should not divide the whole image.
    strips = [part.mean(axis=0) for part in np.array_split(inner, 5, axis=0)]
    score = 0.75 * np.mean(strips, axis=0) + 0.25 * np.min(strips, axis=0)
    # A horizon or a wall can be straight but its strongest contrast
    # seldom lands at exactly the same pixel all the way along the edge.
    pad = max(1, len(image) // 20)
    for _ in range(3):
        index = int(score.argmax())
        best = float(score[index])
        if best < 0.57:
            break
        pos = margin + index
        line = image[pad:-pad, pos - 3 : pos + 4].astype(np.float32)
        steps = np.abs(np.diff(line, axis=1)).max(axis=2)
        peaks = steps[:, 2:4] >= 0.75 * steps.max(axis=1, keepdims=True)
        alignment = peaks.mean(axis=0)
        jump = np.abs(line[:, 4] - line[:, 2]).max(axis=1)
        span = np.abs(line[:, 5] - line[:, 1]).max(axis=1)
        sharp = np.minimum(1, steps[:, 2:4].max(axis=1) / (span + 6)).mean()
        aligned = alignment.max()
        strong = np.mean(jump >= 78) >= 0.08
        if (
            (aligned >= 0.74 and strong)
            or (aligned >= 0.63 and sharp > 0.62 and strong)
            or (aligned >= 0.80 and sharp > 0.65)
        ):
            return best, pos + int(alignment.argmax())
        score[max(0, index - 4) : index + 5] = 0
    return 0.0, 0


def panels(bgr):
    """Return 2–9 normalized [left, top, right, bottom] boxes, or [] if unsure."""
    h, w = bgr.shape[:2]
    if min(h, w) < 72:
        return []
    vertical = _strength(bgr)
    horizontal = _strength(cv2.transpose(bgr))
    min_w, min_h = max(40, round(w * 0.16)), max(40, round(h * 0.16))
    cuts, boxes = [], []

    # Find complete grid lines before looking at individual cells. A
    # continuation can cross one dark pair of photos with very little signal.
    def spans(field, image, margin, start, end):
        confidence, offset = _best(field[:, start:end], image[:, start:end], margin)
        if confidence < 0.64:
            return [(start, end)]
        mid = start + offset
        cuts.append(confidence)
        return spans(field, image, margin, start, mid) + spans(field, image, margin, mid, end)

    cols = spans(vertical, bgr, min_w, 0, w)
    rows = spans(horizontal, bgr.transpose(1, 0, 2), min_h, 0, h)
    if not cuts or len(cols) * len(rows) > 9:
        return []

    def visit(x, y, r, b):
        if len(cuts) >= 9:
            return
        vx, dx = _best(vertical[y:b, x:r], bgr[y:b, x:r], min_w)
        hy, dy = _best(horizontal[x:r, y:b], bgr[y:b, x:r].transpose(1, 0, 2), min_h)
        best = max(vx, hy)
        if best < 0.57:
            boxes.append([x / w, y / h, r / w, b / h])
            return
        cuts.append(best)
        # Each side can have different internal boundaries and panel counts.
        if vx > hy:
            visit(x, y, x + dx, b)
            visit(x + dx, y, r, b)
        else:
            visit(x, y, r, y + dy)
            visit(x, y + dy, r, b)

    for x, r in cols:
        for y, b in rows:
            visit(x, y, r, b)
    if len(cuts) > 8 or len(boxes) > 9 or (len(boxes) == 2 and cuts[0] < 0.68):
        return []
    ordered = []
    while boxes:
        top = min(box[1] for box in boxes)
        row = [box for box in boxes if box[1] <= top + 0.1]
        ordered.extend(sorted(row, key=lambda box: box[0]))
        boxes = [box for box in boxes if box[1] > top + 0.1]
    return ordered
