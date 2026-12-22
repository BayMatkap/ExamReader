from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Expected a PNG or JPEG page")
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("Page image could not be decoded")
    return image


def encode_png(image: np.ndarray) -> bytes:
    success, data = cv2.imencode(".png", image)
    if not success:
        raise ValueError("PNG encoding failed")
    return data.tobytes()


def save_png(path: Path, image: np.ndarray):
    path.write_bytes(encode_png(image))
