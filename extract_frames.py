"""
Cut recorded videos into JPG photos, all saved into one folder.

Takes one frame every --interval seconds from every video and names each photo
<recording>_<camera serial>_<time>.jpg, so files from different videos and
cameras never collide and stay sorted by recording.

Usage:
    python extract_frames.py                        # all videos in captures/, 1 frame per second
    python extract_frames.py --interval 0.5         # 2 frames per second
    python extract_frames.py --out dataset/frames   # another output folder
    python extract_frames.py captures/20261209_144646_video   # only some recordings or files
"""

import argparse
import glob
import os
import sys

import cv2


def find_videos(inputs):
    videos = []
    for item in inputs:
        if os.path.isdir(item):
            videos += glob.glob(os.path.join(item, "**", "*.mp4"), recursive=True)
        elif item.lower().endswith(".mp4"):
            videos.append(item)
    # skip deleted recordings and unfinished temp files
    return sorted(v for v in videos
                  if "_deleted" not in v.split(os.sep) and not v.endswith(".tmp.mp4"))


def extract(video, out_dir, interval, quality):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  cannot open {video}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    recording = os.path.basename(os.path.dirname(video))
    name = os.path.splitext(os.path.basename(video))[0].replace("_color", "")
    # Read every frame in order and keep the first one at or after each step;
    # seeking in mp4v files is slow and can land on the wrong frame.
    index = saved = 0
    next_t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = index / fps
        if t + 1e-6 >= next_t:
            path = os.path.join(out_dir, f"{recording}_{name}_{t:07.2f}s.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            saved += 1
            next_t += interval
        index += 1
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser(description="Cut videos into JPG photos in one folder.")
    ap.add_argument("inputs", nargs="*", default=["captures"],
                    help="video files or folders (default: captures)")
    ap.add_argument("--out", default="frames", help="output folder (default: frames)")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between photos (default: 1)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    args = ap.parse_args()

    videos = find_videos(args.inputs)
    if not videos:
        print("No videos found")
        sys.exit(1)
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(videos)} videos, one photo every {args.interval:g} s -> {os.path.abspath(args.out)}")

    total = 0
    for i, video in enumerate(videos, 1):
        n = extract(video, args.out, args.interval, args.quality)
        total += n
        print(f"[{i}/{len(videos)}] {video}: {n} photos")
    print(f"Done: {total} photos in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
