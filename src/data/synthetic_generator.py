import argparse
import os
import cv2
import numpy as np
from src.utils.io import ensure_dir

def gen_clip(path, seconds=4, fps=15, size=(480, 360), mode="moving_square"):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, size)
    w, h = size
    bg = np.full((h, w, 3), 230, dtype=np.uint8)
    pos = np.array([w//4, h//2], dtype=np.float32)
    vel = np.array([3.5, 0.8], dtype=np.float32)

    for i in range(int(seconds*fps)):
        frame = bg.copy()
        if mode == "moving_square" or (mode == "mix" and i % 2 == 0):
            # draw moving square
            x, y = int(pos[0]), int(pos[1])
            cv2.rectangle(frame, (x-25, y-25), (x+25, y+25), (30, 30, 30), -1)
            pos += vel
            # bounce
            if pos[0] < 25 or pos[0] > w-25: vel[0] *= -1
            if pos[1] < 25 or pos[1] > h-25: vel[1] *= -1
        else:
            # camera-like jitter without object
            jitter = np.random.randint(-2, 3, size=2)
            M = np.float32([[1,0,jitter[0]],[0,1,jitter[1]]])
            frame = cv2.warpAffine(frame, M, (w,h))

        # occasional synthetic noise
        if np.random.rand() < 0.15:
            noise = np.random.randint(0, 30, (h, w, 3), dtype=np.uint8)
            frame = cv2.add(frame, noise)

        out.write(frame)
    out.release()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_clips", type=int, default=3)
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    for i in range(args.num_clips):
        mode = "mix" if i % 2 == 0 else "moving_square"
        path = os.path.join(args.out_dir, f"synthetic_{i:02d}.mp4")
        gen_clip(path, mode=mode)
        print("[OK]", path)

if __name__ == "__main__":
    main()
