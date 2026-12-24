import cv2 as cv
import numpy as np


def blur(img, s):
    return cv.GaussianBlur(img, (0, 0), s)


def layers(art, quad, base, flat=False):
    h, w = art.shape[:2]
    H = cv.getPerspectiveTransform(
        np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), quad
    )
    size = base.shape[1::-1]
    ink = cv.warpPerspective(art, H, size, borderMode=cv.BORDER_REPLICATE).astype(
        "float32"
    )
    alpha = cv.warpPerspective(np.ones((h, w), "float32"), H, size)
    if flat:
        return ink, alpha, alpha * 0
    # Matte paper under local illumination, with a diffuse reflection floor.
    light = blur(base.astype("float32"), 9) / 235
    ink = 255 * (0.035 + 0.845 * (ink / 255) ** 2.2) ** (1 / 2.2) * light**0.82
    shade = cv.warpAffine(alpha, np.float32([[1, 0, 2], [0, 1, 3]]), size)
    return (
        blur(ink, 0.94),
        blur(alpha, 0.92),
        0.16 * blur(shade, 1.9) + 0.07 * blur(shade, 6),
    )


def blend(src, base, layers, matte, flat):
    ink, alpha, shade = layers
    x = src.astype("float32")
    visible = 1 - matte
    paper = ink
    if not flat:
        residual = np.clip(x - base, -9, 9)
        paper = ink + 0.55 * residual
    a = alpha * visible
    mixed = x * ((1 - shade * visible) * (1 - a))[:, :, None] + paper * a[:, :, None]
    edge = np.minimum(1, matte * 5) * a
    mixed += edge[:, :, None] * (x - base)
    return np.clip(mixed + 0.5, 0, 255).astype("uint8")
