import cv2 as cv
import numpy as np


def segment(stack):
    bg = np.median(stack, axis=0).astype("uint8")
    edges = cv.Canny(bg, 22, 52)
    smooth = cv.dilate(edges, np.ones((9, 9), "uint8")) == 0
    # Dominant chromaticity among bright, smooth upper surfaces.
    lab = cv.cvtColor(bg, cv.COLOR_BGR2LAB).astype("float32")
    valid = smooth & (lab[:, :, 0] > 115)
    valid[232:] = False
    if valid.sum() < 9000:
        raise ValueError("no surface")
    tone = np.median(lab[valid], 0)
    wall = valid & (np.linalg.norm((lab - tone) / [37, 8, 10], axis=2) < 1.35)
    _count, labels, stats, _ = cv.connectedComponentsWithStats(wall.astype("uint8"))
    wall = (stats[labels, 4] > 5000) & (labels != 0)
    occ = (np.abs(stack.astype("int16") - bg).max(3) > 21).mean(0)
    face = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face.detectMultiScale(bg, 1.1, 5, minSize=(22, 22))
    for x, y, w, h in faces:
        cv.rectangle(
            wall.view("uint8"), (x - 22, y - 16), (x + w + 22, y + h + 16), 0, -1
        )
    return bg, wall, occ, edges
