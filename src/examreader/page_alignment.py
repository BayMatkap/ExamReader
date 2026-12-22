"""Offline page detection and printed-content registration in page coordinates."""
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocessing import Registration, align_page, visible_polygon
from .segmentation import fully_visible


class CaptureError(ValueError):
    pass


@dataclass
class Sheet:
    corners: np.ndarray
    scan: bool = False
    alternative: np.ndarray | None = None

    def candidates(self):
        yield self
        if self.alternative is not None:
            yield Sheet(self.alternative)


def detect_sheet(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # A digital page exported with a continuous white margin has no outer backdrop.
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if border.min() >= 245 and gray.std() > 5:
        return Sheet(np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]), True)

    scale = min(1, 960 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(small, (5, 5), 0)
    edges = cv2.Canny(smooth, 25, 75)
    kernel = np.ones((5, 5), np.uint8)
    masks = [cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)]
    _, otsu = cv2.threshold(smooth, 0, 255, cv2.THRESH_OTSU)
    masks.append(otsu)
    peak = np.percentile(smooth, 97)
    for fraction in (0.60, 0.67, 0.72, 0.76, 0.81):
        mask = np.uint8(smooth > peak * fraction) * 255
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)))
    candidates = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < small.size * 0.055:
                continue
            hull = cv2.convexHull(contour)
            quad = cv2.approxPolyDP(hull, 0.022 * cv2.arcLength(hull, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            points = quad.reshape(4, 2).astype(np.float32)
            if np.any(points < 2) or np.any(points >= np.array(small.shape[::-1]) - 2):
                continue
            if cv2.contourArea(points, oriented=True) < 0:
                points = points[::-1]
            lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
            if lengths.min() < 100 or lengths.max() > lengths.min() * 3:
                continue
            if lengths[0] + lengths[2] > lengths[1] + lengths[3]:
                points = np.roll(points, 1, axis=0)
            outline = cv2.fillConvexPoly(np.zeros_like(small), quad, 255)
            if cv2.mean(smooth, outline)[0] < peak * .58:
                continue
            if area < .83 * cv2.contourArea(quad):
                continue
            # Prefer an actual paper edge over the outline of a desk or a letterbox bar.
            band = np.ones((17, 17), np.uint8)
            inner = outline - cv2.erode(outline, band)
            outer = cv2.dilate(outline, band) - outline
            contrast = cv2.mean(smooth, inner)[0] - cv2.mean(smooth, outer)[0]
            score = contrast * np.sqrt(area)
            if score > 0:
                candidates.append((score, (points + 0.5) / scale - 0.5))
    if not candidates:
        raise CaptureError("Dört köşe bulunamadı. Kâğıdın çevresinde boşluk bırakıp yeniden çekin.")
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, best = candidates[0]
    for other_score, other in candidates[1:]:
        if other_score < .55 * score:
            break
        area, _ = cv2.intersectConvexConvex(best, other)
        overlap = area / max(cv2.contourArea(best), cv2.contourArea(other))
        if .5 < overlap < .88:
            return Sheet(best, alternative=other)
    return Sheet(best)


SIZE = (760, 1060)
CORNERS = np.float32([[0, 0], [759, 0], [759, 1059], [0, 1059]])


def straighten(image, sheet):
    matrix = cv2.getPerspectiveTransform(sheet.corners, CORNERS)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    page = cv2.warpPerspective(gray, matrix, SIZE)
    inner = page[20:-20, 20:-20]
    if cv2.Laplacian(inner, cv2.CV_32F).var() < 12:
        raise CaptureError("Basılı ayrıntılar net değil. Odaklayıp yeniden çekin.")
    return page, matrix


def regions_on(layout, index):
    page_id = layout.pages[index].id
    regions = [r for q in layout.questions for r in q.answers]
    if layout.identity_region:
        regions.append(layout.identity_region)
    return [r.rect for r in regions if r.page_id == page_id]


def printed_features(page, mask=None):
    detector = cv2.SIFT_create(nfeatures=2400, contrastThreshold=0.025)
    points, descriptors = detector.detectAndCompute(page, mask)
    if descriptors is None or len(points) < 12:
        raise CaptureError("Basılı ayrıntılar seçilemiyor. Işığı ve netliği kontrol edin.")
    return np.float32([p.pt for p in points]), descriptors


def match_print(student, blank, regions, source, target):
    reference, to_page = straighten(blank, target)
    photo, from_camera = straighten(student, source)
    mask = np.full(blank.shape[:2], 255, np.uint8)
    for rect in regions:
        mask[rect.y:rect.y+rect.height, rect.x:rect.x+rect.width] = 0
    mask = cv2.warpPerspective(mask, to_page, SIZE, flags=cv2.INTER_NEAREST)
    cv2.rectangle(mask, (0, 0), (759, 1059), 0, 30)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    dst, template_features = printed_features(reference, mask)
    src, student_features = printed_features(photo)
    pairs = cv2.BFMatcher().knnMatch(template_features, student_features, k=2)
    matches = [a for a, b in pairs if a.distance < .76 * b.distance]
    matches = list({m.trainIdx: m for m in sorted(matches, key=lambda m: -m.distance)}.values())
    error = "Sayfa doğrulanamadı. Sayfa sırasını ve netliği kontrol edip yeniden çekin."
    if len(matches) < 12:
        raise CaptureError(error)
    a = src[[m.trainIdx for m in matches]]
    b = dst[[m.queryIdx for m in matches]]
    residual, inliers = cv2.findHomography(a, b, cv2.RANSAC, 4)
    if residual is None or not np.isfinite(residual).all():
        raise CaptureError(error)
    support = b[inliers.ravel() > 0]
    coverage = cv2.contourArea(cv2.convexHull(support)) / reference.size
    ratio = len(support) / len(matches)
    if len(support) < 12 or ratio < .45 or coverage < .075:
        raise CaptureError(error)
    # A plausible correction keeps all four corners near a cyclic rotation of the sheet.
    projected = cv2.perspectiveTransform(CORNERS[None], residual)[0]
    displacement = min(np.linalg.norm(projected - np.roll(CORNERS, i, axis=0), axis=1).max()
                       for i in range(4))
    if displacement > 72:
        raise CaptureError(error)
    # Check printed detail beyond the matched points, including similar pages with a shared header.
    aligned = cv2.warpPerspective(photo, residual, SIZE)

    def ink(gray):
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 19, 12)

    # Ignore dark desk texture and shadows beyond the printed sheet.
    paper = cv2.GaussianBlur(reference, (41, 41), 0) > .65 * np.percentile(reference, 90)
    printed = (ink(reference) > 0) & (mask > 0) & paper
    nearby = cv2.dilate(ink(aligned), np.ones((5, 5), np.uint8))
    overlap = np.count_nonzero(printed & (nearby > 0)) / max(1, printed.sum())
    if overlap < .72:
        raise CaptureError(error)
    matrix = np.linalg.inv(to_page) @ residual @ from_camera
    polygon = cv2.perspectiveTransform(source.corners[None], matrix)[0]
    if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon, oriented=True) <= 0:
        raise CaptureError(error)
    for rect in regions:
        x, y = rect.x, rect.y
        right, bottom = x + rect.width, y + rect.height
        box = np.float32([[x, y], [right, y], [right, bottom], [x, bottom]])
        area, _ = cv2.intersectConvexConvex(box, polygon)
        if area < .97 * rect.width * rect.height:
            raise CaptureError("Alanlar kâğıda sığmıyor. Sayfanın tamamını yeniden çekin.")
    stats = dict(matches=len(matches), inliers=len(support), coverage=coverage,
                 inlier_ratio=ratio, print_overlap=float(overlap))
    return Registration(None, matrix.tolist(), stats)


def register_sheets(image, blank, regions, source, target):
    # Overlapping paper edges can produce two plausible boundaries. Verify each
    # independently against the printed content, always trying the strongest first.
    for reference in target.candidates():
        for candidate in source.candidates():
            try:
                return match_print(image, blank, regions, candidate, reference)
            except CaptureError as exc:
                failure = exc
    raise failure


def check_capture(image, blank=None, regions=()):
    if blank is None:
        source = detect_sheet(image)
        page, _ = straighten(image, source)
        printed_features(page)
        return None
    target = detect_sheet(blank)
    if target.scan and image.shape == blank.shape:
        result = align_page(image, blank)
        if result.error:
            raise CaptureError("Sayfa eşleşmedi. Sayfa sırasını kontrol edip yeniden çekin.")
        result.image = None
    else:
        source = detect_sheet(image)
        result = register_sheets(image, blank, regions, source, target)
    footprint = visible_polygon(result.matrix, image.shape[1], image.shape[0])
    if any(not fully_visible(rect, footprint) for rect in regions):
        raise CaptureError("Cevap veya kimlik alanı eksik. Sayfayı yeniden çekin.")
    return result


def align_photo(student, blank, regions):
    try:
        target = detect_sheet(blank)
    except CaptureError:
        # Previously cropped scans may have no visible paper boundary.
        return align_page(student, blank)
    try:
        source = detect_sheet(student)
    except CaptureError:
        if target.scan:
            return align_page(student, blank)
        return Registration(None, None, {}, "incomplete_page")
    if target.scan and source.scan and abs(student.shape[1] / blank.shape[1] - 1) < .1:
        return align_page(student, blank)
    try:
        return register_sheets(student, blank, regions, source, target)
    except CaptureError:
        return Registration(None, None, {}, "weak_alignment")
