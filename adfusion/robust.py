"""Optional v0.3 guards and independent patch-based recovery."""

import cv2 as cv
import numpy as np

from .motion_tracking import fit, project, track


def stable_texture(frame, size=(944, 531)):
    gray = cv.cvtColor(
        cv.resize(frame, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )
    gray = gray.astype("float32")
    return gray - cv.GaussianBlur(gray, (0, 0), 3)


def patch_track(src, size=(944, 531)):
    cap = cv.VideoCapture(str(src))
    matrices = []
    quality = []
    support = []
    H = np.eye(3)
    try:
        for index in range(int(cap.get(7))):
            ok, b = cap.read()
            if not ok:
                raise ValueError("Incomplete clip")
            image = stable_texture(b, size)
            if not index:
                centers = []
                templates = []
                for y in range(45, size[1] - 31, 58):
                    for x in range(45, size[0] - 34, 62):
                        t = image[y - 24 : y + 25, x - 24 : x + 25].copy()
                        if t.shape == (49, 49) and t.std() > 0.8:
                            centers.append([x, y])
                            templates.append(t)
                if len(centers) < 12:
                    raise ValueError("Too few textured patches")
            a = []
            z = []
            for center, t, (cx, cy) in zip(
                centers,
                templates,
                np.rint(project(centers, H)).astype(int),
                strict=True,
            ):
                x0 = max(0, cx - 49)
                y0 = max(0, cy - 49)
                search = image[y0 : cy + 50, x0 : cx + 50]
                if min(search.shape) < 50:
                    continue
                corr = cv.matchTemplate(search, t, cv.TM_CCOEFF_NORMED)
                _, peak, _, (x, y) = cv.minMaxLoc(corr)
                if (
                    peak < 0.56
                    or x * y == 0
                    or x >= corr.shape[1] - 1
                    or y >= corr.shape[0] - 1
                ):
                    continue

                def sub(l, m, r):
                    return float(0.5 * (l - r) / (l - 2 * m + r - 1e-8))

                a.append(center)
                z.append(
                    [
                        x0 + x + 24 + sub(*corr[y, x - 1 : x + 2]),
                        y0 + y + 24 + sub(*corr[y - 1 : y + 2, x]),
                    ]
                )
            H, info, pts = fit(np.float32(a), np.float32(z), image.shape, "similarity")
            if info[1] < 0.57 or len(a) < len(centers) * 0.24:
                raise ValueError("Unreliable patch consensus")
            matrices.append(H)
            quality.append(info)
            support.append(pts)
    finally:
        cap.release()
    return np.array(matrices), np.array(quality), support, []


def register(src, size=(944, 531), progress=None, foreground=None):
    w, h = size
    try:
        options = dict(band=1.0, foreground=foreground) if foreground else {}
        result = track(src, "projective", size=size, progress=progress, **options)
        matrices = result[0]
        # Extreme projective scale differences are unsafe on pan-like clips.
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        mapped = np.array([project(corners, h) for h in matrices])
        lengths = np.linalg.norm(mapped - np.roll(mapped, 2, axis=1), axis=2)
        if np.max(lengths.max(1) / lengths.min(1)) > 1.08:
            raise ValueError("Excess shear")
        if np.max(np.abs(matrices[:, 2, :2]) @ [w, h]) > 0.09:
            raise ValueError("Unstable perspective")
        return result, "direct projective"
    except ValueError as exc:
        if str(exc) in {"Excess shear", "Unstable perspective"}:
            # Zoom and roll may be well constrained by the entire background
            # even when a homography on a thin upper stripe is unstable.
            try:
                full = track(
                    src, "similarity", band=1.0, size=size, foreground=foreground
                )
                if np.median(full[1][:, 1]) >= 0.48:
                    return full, "full-frame similarity"
            except ValueError:
                pass
        if foreground:
            # Unmasked patch votes cannot independently validate a directed camera.
            raise
        try:
            if progress:
                progress("Checking alternate tracks", 0, 0)
            return patch_track(src, size), "patch similarity"
        except ValueError as fallback:
            raise ValueError(f"{exc} / {fallback}") from fallback


def screen(base, wall, loss):
    hsv = cv.cvtColor(base, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    # Conservative rejection of sky, chromatic fabric and very dark regions.
    blue = (hsv[:, :, 0] > 84) & (hsv[:, :, 0] < 135) & (hsv[:, :, 1] > 19)
    wall = wall & (gray > 62) & (gray < 232) & (hsv[:, :, 1] < 104) & ~blue
    # Reserve margin around large chroma boundaries even when luma is smooth.
    for channel in cv.split(cv.cvtColor(base, cv.COLOR_BGR2Lab))[1:]:
        wall &= cv.dilate(cv.Canny(channel, 15, 31), None, iterations=3) == 0
    # Reject fragmented narrow gaps bounded by foreground or decorative features.
    _count, lab, stats, _ = cv.connectedComponentsWithStats(np.uint8(wall))
    return wall & (stats[lab, 4] > 4400)
