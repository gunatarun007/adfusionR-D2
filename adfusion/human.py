"""Person-aware foreground refinement for the robust renderer."""

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

SHA = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


class Hybrid:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Expected OpenCV Zoo PPHumanSeg March 2023 float ONNX")
        self.net = cv.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))
        self.previous = None
        self.calls = 0
        self.active = 0

    def detect(self, frame, q):
        h, w = frame.shape[:2]
        side = min(h, w, max(round(h * 0.475), int(3 * np.ptp(q[:, 1]))))
        x, y = np.rint(q.mean(0) - [side * 0.5, side * 0.35]).astype(int)
        x, y = np.clip([x, y], [0, 0], [w - side, h - side])
        tile = frame[y : y + side, x : x + side]
        self.net.setInput(
            cv.dnn.blobFromImage(tile, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True)
        )
        self.calls += 1
        return (x, y), cv.resize(self.net.forward()[0, 1], (side, side))

    def apply(self, frame, origin, q, wall, m):
        # The original path is retained on clear shots and unrelated objects.
        # Small overlaps often represent balls, fingers and motion blur.
        area = cv.fillConvexPoly(
            np.zeros_like(m, dtype=np.uint8), np.rint(q - origin).astype(np.int32), 1
        )
        weight = float(ramp(cv.mean(m, mask=area)[0], 0.125, 0.25))
        if weight == 0:
            self.previous = None
            return m
        (u, v), prediction = self.detect(frame, q)
        x, y = origin
        h, w = m.shape
        p = prediction[y - v : y - v + h, x - u : x - u + w]
        if p.shape != m.shape or ((p > 0.7) & (m > 0.5)).mean() < 0.025:
            self.previous = None
            return m
        self.active += 1
        patch = frame[y : y + h, x : x + w]
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        delta = patch.astype("float32") - wall
        result = fuse(p, m, delta)
        current = result.copy()
        if self.previous is not None:
            last, prev = self.previous
            if last.shape != gray.shape:
                last = cv.resize(last, (w, h))
                prev = cv.resize(prev, (w, h))
            result = propagate(gray, last, result, prev)
        self.previous = gray, current
        return result if weight >= 1 else m + weight * (result - m)


def fuse(p, m, delta):
    # Weak, near-achromatic darkening is compatible with a cast shadow.
    # Keep high-contrast non-person objects even if the network misses them.
    change = cv.GaussianBlur(delta, (3, 3), 0.7)
    contrast = np.maximum(change.max(2), -change.min(2) * 0.52)
    chroma = np.ptp(change, axis=2)
    object_conf = np.maximum(ramp(contrast, 15, 22), ramp(chroma, 13, 20))
    person = ramp(p, 0.23, 0.49)
    # Require local change for the low-confidence outer fringe.
    evidence = ramp(np.abs(change).max(2), 3, 11)
    support = np.maximum(evidence, ramp(p, 0.45, 0.75))
    refined = np.maximum(person * support, object_conf * m)
    return cv.GaussianBlur(refined, (3, 3), 0.5)


def propagate(gray, last, current, prev):
    flow = cv.calcOpticalFlowFarneback(gray, last, None, 0.5, 2, 13, 3, 5, 1.1, 0)
    reverse = cv.calcOpticalFlowFarneback(last, gray, None, 0.5, 2, 13, 3, 5, 1.1, 0)
    coords = np.indices(gray.shape, dtype=np.float32)[::-1].transpose(1, 2, 0) + flow

    def warp(v):
        return cv.remap(
            v, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )

    consistent = 1 - ramp(np.linalg.norm(flow + warp(reverse), axis=2), 0.3, 1.2)
    match = 1 - ramp(cv.absdiff(gray, warp(last)).astype("float32"), 3, 15)
    history = warp(prev)
    trust = 0.42 * match * consistent * (1 - ramp(abs(current - history), 0.18, 0.55))
    # Never propagate into a fully exposed or protected pixel.
    return current + 4 * current * (1 - current) * trust * (history - current)
