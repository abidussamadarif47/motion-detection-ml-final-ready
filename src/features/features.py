import cv2
import numpy as np
from typing import Tuple, Dict

def _resize_gray(frame, width=480):
    h, w = frame.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(frame, (width, int(h * scale)))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return gray

def frame_pair_features(prev_bgr, curr_bgr, thr=25) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Compute motion features from two consecutive BGR frames.
    Returns: (features, diff, motion_mask)
    """
    prev = _resize_gray(prev_bgr)
    curr = _resize_gray(curr_bgr)

    # Absolute difference + blur
    diff = cv2.absdiff(curr, prev)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)

    # Threshold motion map
    _, motion_mask = cv2.threshold(diff_blur, thr, 255, cv2.THRESH_BINARY)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    motion_mask = cv2.dilate(motion_mask, np.ones((3,3), np.uint8), iterations=1)

    # Stats on difference
    changed_ratio = float(np.count_nonzero(motion_mask)) / motion_mask.size
    diff_mean = float(np.mean(diff_blur))
    diff_std = float(np.std(diff_blur))

    # Dense optical flow (Farneback) on downscaled frames
    flow = cv2.calcOpticalFlowFarneback(prev, curr, None,
                                        pyr_scale=0.5, levels=2, winsize=13,
                                        iterations=2, poly_n=5, poly_sigma=1.2, flags=0)
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    flow_mean = float(np.mean(mag))
    flow_p95 = float(np.percentile(mag, 95))

    # Contours to get bbox counts/area
    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 20]
    bbox_count = len(areas)
    area_sum = float(np.sum(areas)) if areas else 0.0
    area_max = float(np.max(areas)) if areas else 0.0

    feats = {
        "changed_ratio": changed_ratio,
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "flow_mean": flow_mean,
        "flow_p95": flow_p95,
        "bbox_count": float(bbox_count),
        "bbox_area_sum": area_sum,
        "bbox_area_max": area_max,
    }
    return feats, diff_blur, motion_mask
