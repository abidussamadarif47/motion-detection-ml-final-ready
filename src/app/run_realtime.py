import argparse
import joblib
import cv2
import numpy as np
from src.features.features import frame_pair_features
from src.utils.io import video_frame_generator

FEATURES = ["changed_ratio","diff_mean","diff_std","flow_mean","flow_p95","bbox_count","bbox_area_sum","bbox_area_max"]

def draw_boxes(frame, motion_mask, min_area=120):
    cnts, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        x,y,w,h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--video_path", default=None, help="Path to video file (omit for webcam)" )
    ap.add_argument("--display", action="store_true", help="Show intermediate masks" )
    args = ap.parse_args()

    clf = joblib.load(args.model_path)

    prev = None
    for frame in video_frame_generator(args.video_path):
        if prev is None:
            prev = frame
            continue

        feats, diff, mask = frame_pair_features(prev, frame)
        x = np.array([[feats[k] for k in FEATURES]], dtype=np.float32)
        pred = clf.predict(x)[0]
        proba = clf.predict_proba(x)[0,1]

        overlay = frame.copy()
        if pred == 1:
            cv2.putText(overlay, f"MOTION ({proba:.2f})", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
            draw_boxes(overlay, mask)
        else:
            cv2.putText(overlay, f"NO MOTION ({proba:.2f})", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200,200,200), 3)

        cv2.imshow("Motion Detection (ML)", overlay)
        if args.display:
            cv2.imshow("Diff", diff)
            cv2.imshow("Mask", mask)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        prev = frame
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
