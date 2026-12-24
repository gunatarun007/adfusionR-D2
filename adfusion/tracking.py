import cv2 as cv
import numpy as np


def tracking(stack):
    # Measure residual camera displacement against a single reference.
    ref = cv.cvtColor(stack[0], cv.COLOR_BGR2GRAY)
    stable = (np.max(stack.std(0), 2) < 6).astype("uint8")
    points = cv.goodFeaturesToTrack(ref, 400, 0.001, 6, mask=stable)
    shifts = []
    errors = []
    for frame in stack[1:]:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if cv.absdiff(ref, gray).mean() > 34:
            raise ValueError("cut / excessive motion")
        if points is None or len(points) < 6:
            continue
        dst, ok, err = cv.calcOpticalFlowPyrLK(
            ref, gray, points, None, winSize=(15, 15), maxLevel=1
        )
        good = (ok[:, 0] > 0) & (err[:, 0] < 8)
        delta = (dst - points)[good, 0]
        if len(delta) < 5:
            continue
        d = np.median(delta, 0)
        shifts.append(float(np.linalg.norm(d)))
        errors.append(float(np.median(np.linalg.norm(delta - d, axis=1))))
    if len(shifts) < len(stack) // 2:
        raise ValueError("Insufficient stable background features")
    if shifts and max(shifts) > 1.2:
        raise ValueError("moving shot outside locked camera model")
    return {
        "samples": len(shifts),
        "max_shift_640": max(shifts, default=None),
        "median_translation_residual_640": float(np.median(errors)) if errors else None,
    }
