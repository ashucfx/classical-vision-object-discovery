import cv2
import numpy as np


def fruit_scene(colors=((0, 0, 230), (0, 130, 255)), centers=((55, 60), (120, 60)), radius=25, size=(180, 180)):
    image = np.full((size[1], size[0], 3), (35, 110, 45), np.uint8)
    masks = []
    for color, center in zip(colors, centers):
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(mask, center, radius, 255, -1, cv2.LINE_AA)
        masks.append(mask)
    return image, masks
