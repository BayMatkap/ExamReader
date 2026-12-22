import cv2
import numpy as np

from .schemas import Layout, Rect


def fully_visible(rect: Rect, polygon: np.ndarray) -> bool:
    corners = [(x, y) for x in (rect.x, rect.x + rect.width - 1)
              for y in (rect.y, rect.y + rect.height - 1)]
    return all(cv2.pointPolygonTest(polygon, point, True) >= -0.5 for point in corners)


def crop_region(image: np.ndarray, rect: Rect) -> np.ndarray:
    height, width = image.shape[:2]
    if rect.x + rect.width > width or rect.y + rect.height > height:
        raise ValueError("Crop exceeds image dimensions")
    return image[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width].copy()


def preview(layout: Layout, page_id: str, blank: np.ndarray) -> np.ndarray:
    image = blank.copy()
    if layout.identity_region and layout.identity_region.page_id == page_id:
        rect = layout.identity_region.rect
        cv2.rectangle(image, (rect.x, rect.y), (rect.x+rect.width-1, rect.y+rect.height-1), (150,55,130), 2)
        cv2.putText(image, "Kimlik", (rect.x+3,rect.y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,55,130), 1)
    for question in layout.questions:
        for group, color in [(question.prompts, (200, 80, 0)), (question.answers, (0, 130, 0))]:
            for region in group:
                if region.page_id == page_id:
                    r = region.rect
                    cv2.rectangle(image, (r.x, r.y), (r.x+r.width-1, r.y+r.height-1), color, 2)
                    cv2.putText(image, region.id, (r.x+3, r.y+15), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 1, cv2.LINE_AA)
    return image
