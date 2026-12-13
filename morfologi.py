"""Fitur morfologi dari mask segmentasi YOLO. Rumus disalin dari notebook A_09 (sel 27 dan 29)
agar hasil di notebook dan di aplikasi identik."""
import cv2
import numpy as np

FEATURE_COLUMNS = ["area", "perimeter", "circularity", "eccentricity", "solidity", "aspect_ratio"]


def fitur_dari_mask(mask_prob, ambang=0.5):
    """mask_prob: array 2D (float 0-1) hasil segmentasi satu objek. Mengembalikan dict fitur atau None."""
    binary_mask = (mask_prob > ambang).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area <= 0 or perimeter <= 0:
        return None
    circularity = 4 * np.pi * area / (perimeter ** 2)

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]
    covariance = np.array([[mu20, mu11], [mu11, mu02]])
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    eccentricity = np.sqrt(1 - eigenvalues[0] / eigenvalues[-1]) if eigenvalues[-1] > 0 else 0

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0

    _, _, width, height = cv2.boundingRect(contour)
    aspect_ratio = width / height if height > 0 else 0

    return {
        "area": area, "perimeter": perimeter, "circularity": circularity,
        "eccentricity": eccentricity, "solidity": solidity, "aspect_ratio": aspect_ratio,
        "kontur": contour,
    }
