import cv2
import os
from typing import Generator, Optional

def video_frame_generator(path: Optional[str] = None) -> Generator:
    """Yield frames from a video file or webcam (path=None => webcam)."""
    cap = cv2.VideoCapture(0 if path is None else path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {'webcam' if path is None else path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
