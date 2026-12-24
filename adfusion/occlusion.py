import cv2 as cv
import numpy as np


def foreground(src, base):
    # Robust matte for a smooth painted surface with temporally transient occluders.
    diff = cv.absdiff(src, base).max(2)
    hard = cv.morphologyEx(
        (diff > 19).astype("uint8"), cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
    )
    contours, _ = cv.findContours(hard, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(hard)
    cv.drawContours(mask, [c for c in contours if cv.contourArea(c) > 24], -1, 1, -1)
    if not mask.any():
        return mask.astype("float32")
    peak = cv.dilate(diff, np.ones((21, 21), "uint8"))
    opacity = np.clip(
        (diff.astype("float32") - 5) / np.maximum(34.0, 0.88 * peak - 5), 0, 1
    )
    core = cv.erode(mask, np.ones((17, 17), "uint8"))
    return np.maximum(core, opacity * cv.dilate(mask, None, iterations=4)).astype(
        "float32"
    )
