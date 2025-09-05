import argparse
import os
import csv
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

from src.features.features import frame_pair_features
from src.utils.io import ensure_dir

def auto_label(feats, high=0.02, low=0.005):
    """Auto-label heuristic.
    Returns 1 for motion, 0 for no-motion.
    Uses changed_ratio and flow stats.
    """
    if feats['changed_ratio'] >= high or feats['flow_p95'] >= 1.8:
        return 1
    if feats['changed_ratio'] <= low and feats['flow_mean'] < 0.3:
        return 0
    # Uncertain: default to motion to reduce false negatives
    return 1

def process_video(path, writer, stride=2, limit=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[WARN] Cannot open {path}")
        return 0

    count = 0
    ok, prev = cap.read()
    if not ok:
        cap.release()
        return 0

    frame_idx = 0
    while True:
        # skip with stride for speed
        for _ in range(stride):
            ok, curr = cap.read()
            frame_idx += 1
            if not ok:
                cap.release()
                return count
        feats, _, _ = frame_pair_features(prev, curr)
        label = auto_label(feats)
        row = {**feats, "label": label, "video": os.path.basename(path), "frame": frame_idx}
        writer.writerow(row)
        count += 1
        prev = curr
        if limit and count >= limit:
            break
    cap.release()
    return count

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Dir with training videos (e.g., .mp4)")
    ap.add_argument("--out_csv", required=True, help="Output CSV path")
    ap.add_argument("--stride", type=int, default=2, help="Frame stride for dataset sampling")
    ap.add_argument("--limit_per_video", type=int, default=0, help="Optional limit per video (0=all)")
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out_csv))
    videos = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        videos.extend(glob(os.path.join(args.input_dir, ext)))
    if not videos:
        print("[INFO] No videos found in", args.input_dir)
        return

    fieldnames = ["changed_ratio","diff_mean","diff_std","flow_mean","flow_p95","bbox_count","bbox_area_sum","bbox_area_max","label","video","frame"]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for v in tqdm(videos, desc="Videos"):
            c = process_video(v, writer, stride=args.stride, limit=(args.limit_per_video or None))
            print(f"[OK] {v}: {c} samples" )

if __name__ == "__main__":
    main()
