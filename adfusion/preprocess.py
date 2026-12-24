import cv2 as cv
import numpy as np


def samples(path, n):
    v = cv.VideoCapture(str(path))
    stack = []
    for i in range(n):
        if not v.grab():
            raise ValueError("truncated input")
        if i % max(1, n // 25) == 0 or i == n - 1:
            stack.append(
                cv.resize(v.retrieve()[1], (640, 360), interpolation=cv.INTER_AREA)
            )
    v.release()
    return np.array(stack)
