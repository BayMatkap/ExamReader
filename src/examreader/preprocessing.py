"""Register a student page into template pixel space using printed page features."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    image: np.ndarray | None
    matrix: list[list[float]] | None
    diagnostics: dict[str, float]
    error: str | None = None


def align_page(student: np.ndarray, blank: np.ndarray) -> Registration:
    height, width = blank.shape[:2]
    stats = {}
    detector = cv2.ORB_create(nfeatures=4000)
    points, features = [], []
    for index, image in enumerate((student, blank)):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if index == 0:
            stats["contrast_std"] = float(gray.std())
            stats["laplacian_variance"] = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        points.append(keypoints)
        features.append(descriptors)
    if any(f is None or len(f) < 12 for f in features):
        return Registration(None, None, stats, "insufficient_features")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(*features, k=2)
    matches = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    # Many student descriptors can otherwise vote for the same printed feature.
    distinct = {m.trainIdx: m for m in sorted(matches, key=lambda m: -m.distance)}
    matches = list(distinct.values())
    stats["matches"] = len(matches)
    if len(matches) < 12:
        return Registration(None, None, stats, "insufficient_matches")
    src = np.float32([points[0][m.queryIdx].pt for m in matches])
    dst = np.float32([points[1][m.trainIdx].pt for m in matches])
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return Registration(None, None, stats, "invalid_transform")
    support = dst[mask.ravel().astype(bool)]
    coverage = cv2.contourArea(cv2.convexHull(support)) / (width * height) if len(support) else 0
    stats.update(inliers=len(support), inlier_ratio=len(support)/len(matches), coverage=coverage)
    if len(support) < 12 or stats["inlier_ratio"] < 0.45 or coverage < 0.12:
        return Registration(None, None, stats, "weak_alignment")
    sh, sw = student.shape[:2]
    corners = np.float32([[[0, 0], [sw, 0], [sw, sh], [0, sh]]])
    polygon = cv2.perspectiveTransform(corners, matrix)[0]
    area = cv2.contourArea(polygon, oriented=True) / (width * height)
    if not cv2.isContourConvex(polygon) or not 0.5 <= area <= 3.0:
        return Registration(None, None, stats, "implausible_geometry")
    # A coarse mask also handles nearly coincident polygon edges at identity.
    mask_size = 128
    footprint = np.zeros((mask_size, mask_size), np.uint8)
    scaled = np.rint(polygon * [mask_size / width, mask_size / height]).astype(np.int32)
    cv2.fillConvexPoly(footprint, scaled, 1)
    stats["page_coverage"] = float(footprint.mean())
    if stats["page_coverage"] < 0.94:
        return Registration(None, None, stats, "incomplete_page")
    result = cv2.warpPerspective(student, matrix, (width, height), borderValue=(255, 255, 255))
    return Registration(result, matrix.tolist(), stats)


def visible_polygon(matrix: list[list[float]], width: int, height: int) -> np.ndarray:
    corners = np.float32([[[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]])
    return cv2.perspectiveTransform(corners, np.asarray(matrix))[0]
