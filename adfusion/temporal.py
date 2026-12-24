"""Wall-relative corrections and band-limited poster compositing."""

import cv2 as cv
import numpy as np


def refine(
    src,
    quads,
    matrices,
    quality,
    scale,
    size=(944, 531),
    *,
    foreground=None,
    plane=None,
):
    # Remove fast *residuals* against wall features, never filter camera positions.
    if np.ptp(quads.mean(1), axis=0).max() < scale:
        return quads.copy()
    ring = np.zeros(size[::-1], np.uint8)
    cv.fillConvexPoly(ring, np.int32(quads[0] / scale), 255)
    ring = cv.dilate(ring, None, iterations=48) - cv.dilate(ring, None, iterations=10)
    if plane is not None:
        ring[plane == 0] = 0
    errors = np.zeros((len(quads), 2))
    weights = np.zeros(len(quads))
    cap = cv.VideoCapture(str(src))
    try:
        for i, H in enumerate(matrices):
            ok, b = cap.read()
            if not ok:
                raise ValueError("Short input")
            gray = cv.cvtColor(
                cv.resize(b, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
            )
            if foreground:
                from .anchors import unmasked

                blocked = foreground(cv.resize(b, size, interpolation=cv.INTER_AREA))
            if not i:
                if foreground:
                    ring[blocked > 0] = 0
                ref = gray
                p = cv.goodFeaturesToTrack(ref, 100, 0.01, 6, mask=ring)
                if p is None or len(p) < 6:
                    return quads.copy()
            pred = cv.perspectiveTransform(p, H)
            flags = {
                "flags": cv.OPTFLOW_USE_INITIAL_FLOW,
                "winSize": (15, 15),
                "maxLevel": 1,
            }
            cur, status, err = cv.calcOpticalFlowPyrLK(
                ref, gray, p, pred.copy(), **flags
            )
            back, valid, _ = cv.calcOpticalFlowPyrLK(gray, ref, cur, p.copy(), **flags)
            good = (
                (status[:, 0] > 0)
                & (valid[:, 0] > 0)
                & (err[:, 0] < 9)
                & (np.linalg.norm(back - p, axis=2)[:, 0] < 0.55)
            )
            if foreground:
                good &= unmasked(cur[:, 0], blocked)
            delta = (cur - pred)[good, 0]
            if len(delta) < 6:
                continue
            offset = np.median(delta, axis=0)
            tight = np.linalg.norm(delta - offset, axis=1) < 0.55
            if tight.mean() < 0.65 or np.linalg.norm(offset) > 1.5:
                continue
            errors[i] = offset
            weights[i] = (
                min(1, tight.sum() / 12) * tight.mean() * min(1, quality[i, 1] / 0.65)
            )
    finally:
        cap.release()
    # Symmetric five-frame estimate. Missing observations contribute no correction.
    smooth = lambda a: cv.GaussianBlur(a, (1, 5), 1.1)
    trend = smooth(errors * weights[:, None]) / np.maximum(
        smooth(weights[:, None]), 1e-6
    )
    adjust = np.clip((errors - trend) * weights[:, None], -0.45, 0.45) * scale
    adjust[0] = 0
    corrected = quads + np.float32(adjust[:, None, :])
    safe = np.all(
        (corrected >= 12) & (corrected < [size[0] * scale - 12, size[1] * scale - 12])
    )
    return corrected if safe else quads.copy()


def shutter(velocity):
    # Deposit uniform exposure samples bilinearly, including subpixel motion.
    half = np.asarray(velocity) * 0.21
    half *= min(1, 4 / max(1e-8, np.linalg.norm(half)))
    points = 4 + np.linspace(-1, 1, 17)[:, None] * half
    x, y = np.floor(points).astype(int).T
    a, b = points.T - [x, y]
    kernel = np.zeros((10, 10), np.float32)
    for dx, fx in enumerate((1 - a, a)):
        for dy, fy in enumerate((1 - b, b)):
            np.add.at(kernel, (y + dy, x + dx), fx * fy)
    return kernel[:9, :9] / kernel.sum()


def paper_light(illumination):
    # Common multiplier keeps RGB ratios and local shading. No additive white.
    mean = float(illumination.mean())
    if mean >= 0.68:
        return illumination
    return np.minimum(1, illumination * min(1.42, max(1, 0.68 / max(mean, 0.01))))


class Print:
    def __init__(self, art, quads, *, directed=False, lift=False):
        self.lift = lift
        self.directed = directed
        self.paper_offset = None
        # One resolution for the shot avoids discrete mip changes.
        w, h = np.median(
            np.linalg.norm(quads[:, [1, 3]] - quads[:, 0:1], axis=2), axis=0
        )
        w, h = np.maximum(2, np.rint([w * 2, h * 2]).astype(int))
        ink = cv.resize(art, (w, h), interpolation=cv.INTER_AREA).astype("float32")
        self.rgb = 255 * (0.035 + 0.845 * (ink / 255) ** 2.2) ** (1 / 2.2)
        self.rect = np.float32(
            [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
        )
        self.previous = None
        self.offset = np.zeros(3, np.float32)
        self.gain = None

    def foreground(self, patch, base, q, matte):
        diff = patch.astype("float32") - base
        clean = np.abs(diff - self.offset).max(2) < 12
        if self.directed:
            # Only the surround votes on exposure. A hand over the print must
            # not redefine the wall, even when it covers most of the poster.
            exterior = cv.fillConvexPoly(
                np.ones(diff.shape[:2], np.uint8), np.rint(q).astype(np.int32), 0
            )
            ring = cv.erode(exterior, None, iterations=3).astype(bool)
            if ring.sum() >= 80:
                outside = diff[ring]
                target = np.median(outside, axis=0)
                same = np.max(abs(outside - target), axis=1) < 7
                if (
                    same.mean() >= 0.7
                    and np.ptp(target) <= 7
                    and abs(target).max() <= 32
                    and (self.previous is None or abs(target - self.offset).max() <= 10)
                ):
                    self.offset += (1 if self.previous is None else 0.25) * (
                        target - self.offset
                    )
        elif clean.mean() > 0.45:
            target = np.median(diff[clean], axis=0).clip(-8, 8)
            self.offset += (1 if self.previous is None else 0.08) * (
                target - self.offset
            )
        wall = base.astype("float32") + self.offset
        m = matte(patch, np.uint8(np.clip(np.rint(wall), 0, 255)))
        if self.previous is not None:
            old, prior, prev = self.previous
            H = cv.getPerspectiveTransform(prev, q)
            size = patch.shape[1::-1]
            aligned = cv.warpPerspective(old, H, size)
            err = cv.absdiff(aligned, patch).max(2).astype("float32")
            history = cv.warpPerspective(prior, H, size)
            # Only blend uncertain, photometrically consistent boundaries.
            # A newly covered or cleared pixel always uses this frame.
            trust = (
                0.35
                * np.clip(1 - err / 10, 0, 1)
                * np.clip(1 - abs(history - m) * 2, 0, 1)
            )
            m += trust * 4 * m * (1 - m) * (history - m)
        self.previous = patch.copy(), m, q
        return wall, m

    def render(self, patch, base, q, velocity, matte, refine_mask=None):
        wall, m = self.foreground(patch, base, q, matte)
        if refine_mask is not None:
            m = refine_mask(wall, m)
        # Masking follows exposure promptly, while printed paper illumination
        # uses a slower estimate so sensor noise cannot flash the artwork.
        if self.directed:
            if self.paper_offset is None:
                self.paper_offset = self.offset.copy()
            self.paper_offset += 0.06 * (self.offset - self.paper_offset)
            wall = base.astype("float32") + self.paper_offset
        size = patch.shape[1::-1]
        target = float(np.interp(wall.mean(), [70, 165, 230], [1.36, 1.13, 1.0]))
        self.gain = target if self.gain is None else 0.96 * self.gain + 0.04 * target
        light = cv.GaussianBlur(np.clip(wall * self.gain, 0, 242), (0, 0), 9)
        H = cv.getPerspectiveTransform(self.rect, q * 2 + 0.5)
        big = (size[0] * 2, size[1] * 2)

        def sample(tex):
            return cv.resize(
                cv.warpPerspective(tex, H, big), size, interpolation=cv.INTER_AREA
            )

        alpha = sample(np.ones(self.rgb.shape[:2], np.float32))
        illumination = (light / 235) ** 0.82
        if self.directed and self.lift:
            illumination = paper_light(illumination)
        ink = sample(self.rgb) * illumination
        # Identical spatial and shutter filters on premultiplied RGB and alpha.
        k = shutter(velocity)

        def expose(a):
            return cv.filter2D(cv.GaussianBlur(a, (7, 7), 0.84), -1, k)

        alpha = np.clip(expose(alpha), 0, 1)
        ink = expose(ink)
        shade = cv.warpAffine(alpha, np.float32([[1, 0, 2], [0, 1, 3]]), size)
        shade = 0.16 * cv.GaussianBlur(shade, (0, 0), 1.9) + 0.07 * cv.GaussianBlur(
            shade, (0, 0), 6
        )
        composed = ink + patch * ((1 - shade) * (1 - alpha))[:, :, None]
        output = patch + (composed - patch) * (1 - m)[:, :, None]
        return np.uint8(np.clip(output + 0.5, 0, 255)), m, alpha
