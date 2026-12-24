"""Sampled evidence for directing recovery. This never authorizes a render."""

import cv2 as cv
import numpy as np
from adfusion import anchors
from adfusion.human import Hybrid
from .media import MODEL
from .direction import frames


def inspect(src, box, span):
    a, b = span
    x, y, r, t = box
    size = (r - x, t - y)
    ids = [a, (a + b - 1) // 2, b - 1]
    net = Hybrid(MODEL)
    data, pics, observations = {}, {}, []
    for label, i, im in zip(
        ("first", "middle", "last"), ids, frames(src, ids), strict=True
    ):
        im = im[y:t, x:r].copy()
        mask = anchors.people(im, net)
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        try:
            p = anchors.features(gray, mask)
        except ValueError:
            p = np.empty((0, 2), np.float32)
        observations.append((gray, mask, p))
        im[mask > 0] = im[mask > 0] // 2 + [0, 0, 125]
        for pt in p:
            cv.circle(im, tuple(np.rint(pt).astype(int)), 2, (60, 230, 80), -1)
        pics[f"Frame {i} · potential anchors green · people red"] = im
        data[label] = dict(
            frame=i, features=len(p), person_fraction=round(float(mask.mean()), 3)
        )
    for label, (ref, _, p) in zip(data, observations):
        counts, motion = [], []
        for gray, mask, _ in observations:
            if gray is ref or not len(p):
                continue
            q, ok = anchors.flow(ref, gray, p)
            ok &= anchors.unmasked(q, mask)
            counts.append(int(ok.sum()))
            if anchors.distributed(p[ok], size):
                motion.append(float(np.percentile(anchors.norm(p[ok], q[ok]), 85)))
        data[label].update(
            min_matches=min(counts, default=0),
            sampled_static_support=len(motion) == 2 and max(motion) <= 0.24,
            displacement_p85_px=round(max(motion), 3) if len(motion) == 2 else None,
        )
    return dict(
        samples=data,
        note="Null means insufficient distributed support. Shortlist a clear reference. Sampled motion is not proof of stationarity.",
    ), pics
