import cv2 as cv
import numpy as np


def rank(bg, wall, occ, edges, aspect, stress=False):
    lines = cv.HoughLinesP(edges, 1, np.pi / 720, 45, minLineLength=88, maxLineGap=10)
    slopes = []
    vertical = []
    for x, y, u, v in [] if lines is None else lines[:, 0]:
        if abs(u - x) > 88 and abs(v - y) < 0.13 * abs(u - x) and 170 < y < 295:
            slopes.append((v - y) / (u - x))
        if abs(v - y) > 110 and abs(u - x) < 0.08 * abs(v - y) and (x < 140 or x > 500):
            vertical.append((u - x) / (v - y))
    m = float(np.median(slopes)) if slopes else 0.0
    k = float(np.median(vertical)) if vertical else 0.0

    def integral(a):
        b = cv.integral(a.astype("float32"), sdepth=cv.CV_64F)
        return lambda x, y, w, h: (
            (b[y + h, x + w] - b[y, x + w] - b[y + h, x] + b[y, x]) / (w * h)
        )

    coverage, loss = map(integral, (wall, occ))
    choices = []
    for h in range(104, 153, 8):
        w = round(h * aspect)
        for x in range(20, 620 - w, 6):
            for y in range(28, 228 - h, 5):
                c = coverage(x - 5, y - 5, w + 10, h + 10)
                o = loss(x, y, w, h)
                if c < 0.994 or o > 0.12:
                    continue
                score = (
                    h / 152
                    + 2 * c
                    - 1.3 * o
                    - 0.003 * abs(y + h / 2 - 127)
                    - 0.002 * min(abs(x + w / 2 - i) for i in (180, 460))
                )
                if stress:
                    score += min(o * 12, 0.39) - abs(x + w / 2 - 320) * 0.0015
                choices.append((float(score), x, y, w, h))
    if not choices:
        raise ValueError("no clear wall")
    _, x, y, w, h = max(choices)
    q = np.float32(
        [[x, y], [x + w, y + m * w], [x + w + k * h, y + h + m * w], [x + k * h, y + h]]
    )
    return q, {
        "candidates": len(choices),
        "top": sorted(choices, reverse=True)[:4],
        "slope": m,
        "shear": k,
    }
