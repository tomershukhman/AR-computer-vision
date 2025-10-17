import numpy as np
import cv2


def draw_cube(img, imgpts):
    # If imgpts is None, return the image unchanged
    if imgpts is None:
        return img

    imgpts = np.int32(imgpts).reshape(-1, 2)

    # Draw bottom face (green)
    cv2.drawContours(img, [imgpts[:4]], -1, (0, 255, 0), -3)

    # Draw top face (red)
    cv2.drawContours(img, [imgpts[4:]], -1, (0, 0, 255), 3)

    # Draw edges (blue)
    for i, j in zip(range(4), range(4, 8)):
        cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), (255, 0, 0), 2)

    return img
