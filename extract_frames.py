"""
Cut recorded videos into JPG photos, all saved into one folder.

Takes one frame every --interval seconds from every video and names each photo
<recording>_<camera serial>_<time>.jpg, so files from different videos and
cameras never collide and stay sorted by recording.

With --filter, bad and repeated frames are dropped (all computed locally):
  - within each interval the sharpest frame is taken instead of the first one;
  - dark:      mean brightness (0-255) below --min-brightness;
  - blurry:    sharpness (variance of the Laplacian) below --rel-sharpness times
               the median sharpness of this video (relative, because a plain dim
               floor scores far lower than a busy room even when in focus);
  - duplicate: looks almost the same as the last kept photo of this video
               (perceptual hash, fewer than --min-diff of 64 bits differ).
With --review the rejected frames are kept too, sorted into folders
kept/ dark/ blurry/ duplicate/ with the scores in the file names, so the
thresholds can be checked by eye. A CSV with the scores of every photo is
always written when filtering.

Usage:
    python extract_frames.py                        # all videos in captures/, 1 frame per second
    python extract_frames.py --interval 0.5         # 2 frames per second
    python extract_frames.py --out dataset/frames   # another output folder
    python extract_frames.py captures/20261209_144646_video   # only some recordings or files
    python extract_frames.py --filter               # drop dark, blurry and repeated frames
    python extract_frames.py --filter --review captures/20261209_144646_video --out review
"""

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

ANALYSIS_WIDTH = 960  # scores are computed on a frame scaled to this width (faster,
                      # and the thresholds do not depend on the recording resolution)
CANDIDATES_PER_SECOND = 10  # in filter mode, frames scored per second of video
REJECT_FOLDERS = ("dark", "blurry", "duplicate")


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


def scores(frame):
    """(brightness 0-255, sharpness, 64-bit perceptual hash) of a frame."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if w > ANALYSIS_WIDTH:
        gray = cv2.resize(gray, (ANALYSIS_WIDTH, h * ANALYSIS_WIDTH // w), interpolation=cv2.INTER_AREA)
    brightness = float(gray.mean())
    # Sharp edges give large Laplacian values; blur smooths them out
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # dHash: shrink to 9x8 and compare each pixel with its right neighbour
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = (small[:, 1:] > small[:, :-1]).flatten()
    return brightness, sharpness, dhash


class Filter:
    def __init__(self, min_brightness, min_sharpness, rel_sharpness, min_diff):
        self.min_brightness = min_brightness
        self.min_sharpness = min_sharpness
        self.rel_sharpness = rel_sharpness
        self.min_diff = min_diff
        self.last_hash = None
        self.blur_limit = min_sharpness

    def new_video(self, sharpness_values):
        """Reset for the next video. The blur limit is relative to this video's
        typical (median) sharpness: a plain floor in dim light scores far lower than
        a busy office even when perfectly in focus, so one fixed number cannot fit
        every scene."""
        self.last_hash = None
        median = float(np.median(sharpness_values)) if len(sharpness_values) else 0.0
        self.blur_limit = max(self.min_sharpness, self.rel_sharpness * median)
        return median

    def judge(self, brightness, sharpness, dhash):
        """Return (verdict, diff to the last kept photo)."""
        diff = 64 if self.last_hash is None else int(np.count_nonzero(dhash != self.last_hash))
        if brightness < self.min_brightness:
            return "dark", diff
        if sharpness < self.blur_limit:
            return "blurry", diff
        if diff < self.min_diff:
            return "duplicate", diff
        self.last_hash = dhash
        return "kept", diff


def extract(video, out_dir, interval, quality, flt=None, review=False, rows=None):
    """Save photos from one video; returns {verdict: count}."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  cannot open {video}")
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    recording = os.path.basename(os.path.dirname(video))
    name = os.path.splitext(os.path.basename(video))[0].replace("_color", "")
    counts = {}
    # Filter mode: the best frame of each interval is first written to a temp
    # folder, because the blur limit depends on the whole video's sharpness; the
    # files are judged and moved (or deleted) after the video has been read.
    pending = []
    pending_dir = os.path.join(out_dir, "_pending")
    if flt:
        os.makedirs(pending_dir, exist_ok=True)

    def stem_of(t):
        return f"{recording}_{name}_{t:07.2f}s"

    def save(frame, t):
        cv2.imwrite(os.path.join(out_dir, stem_of(t) + ".jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        counts["kept"] = counts.get("kept", 0) + 1

    def finish_window(best):
        # best = (frame, t, brightness, sharpness, dhash) of the chosen frame
        if best is None:
            return
        frame, t, b, s, h = best
        tmp = os.path.join(pending_dir, stem_of(t) + ".jpg")
        cv2.imwrite(tmp, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        pending.append((tmp, t, b, s, h))

    def judge_pending():
        median = flt.new_video([s for _, _, b, s, _ in pending if b >= flt.min_brightness])
        for tmp, t, b, s, h in pending:
            verdict, diff = flt.judge(b, s, h)
            counts[verdict] = counts.get(verdict, 0) + 1
            if rows is not None:
                rows.append([recording, name, f"{t:.2f}", f"{b:.1f}", f"{s:.1f}",
                             f"{flt.blur_limit:.1f}", diff, verdict])
            if review:
                dst = os.path.join(out_dir, verdict, f"{stem_of(t)}_b{b:.0f}_s{s:.0f}_d{diff}.jpg")
            elif verdict == "kept":
                dst = os.path.join(out_dir, stem_of(t) + ".jpg")
            else:
                os.remove(tmp)
                continue
            os.replace(tmp, dst)
        return median

    # Read every frame in order; seeking in mp4v files is slow and can land on the
    # wrong frame.
    index = 0
    next_t = 0.0
    window_end = interval
    best = None
    # In filter mode only every `step`-th frame is scored (~CANDIDATES_PER_SECOND);
    # the others are skipped with grab(), which is cheaper than read().
    step = max(1, round(fps / CANDIDATES_PER_SECOND))
    while True:
        t = index / fps
        if flt is not None and index % step:
            index += 1
            if not cap.grab():
                break
            continue
        index += 1
        ok, frame = cap.read()
        if not ok:
            break
        if flt is None:
            # keep the first frame at or after each step
            if t + 1e-6 >= next_t:
                save(frame, t)
                next_t += interval
            continue
        # Filter mode: within each interval keep the sharpest frame that is not
        # too dark (if all are dark, the brightest one, so it lands in dark/).
        if t + 1e-6 >= window_end:
            finish_window(best)
            best = None
            while t + 1e-6 >= window_end:
                window_end += interval
        b, s, h = scores(frame)
        lit = b >= flt.min_brightness
        if best is None:
            better = True
        else:
            best_lit = best[2] >= flt.min_brightness
            if lit != best_lit:
                better = lit
            else:
                better = s > best[3] if lit else b > best[2]
        if better:
            best = (frame, t, b, s, h)  # read() returns a new array each time
    cap.release()
    note = ""
    if flt is not None:
        finish_window(best)
        median = judge_pending()
        note = f" (median sharpness {median:.0f}, blurry below {flt.blur_limit:.0f})"
    return counts, note


def main():
    ap = argparse.ArgumentParser(description="Cut videos into JPG photos in one folder.")
    ap.add_argument("inputs", nargs="*", default=["captures"],
                    help="video files or folders (default: captures)")
    ap.add_argument("--out", default="frames", help="output folder (default: frames)")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between photos (default: 1)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    ap.add_argument("--filter", action="store_true",
                    help="take the sharpest frame of each interval, drop dark, blurry and repeated ones")
    ap.add_argument("--review", action="store_true",
                    help="with --filter: also save rejected frames, sorted into "
                         "kept/ dark/ blurry/ duplicate/ with scores in the file names")
    ap.add_argument("--min-brightness", type=float, default=25,
                    help="mean brightness 0-255 below which a frame is dark (default: 25)")
    ap.add_argument("--rel-sharpness", type=float, default=0.5,
                    help="a frame is blurry if its sharpness is below this fraction of the "
                         "video's median sharpness (default: 0.5)")
    ap.add_argument("--min-sharpness", type=float, default=0,
                    help="additionally, a fixed sharpness below which a frame is always blurry "
                         "(default: 0 = off)")
    ap.add_argument("--min-diff", type=int, default=16,
                    help="hash bits (of 64) that must differ from the last kept photo (default: 16)")
    args = ap.parse_args()
    if args.review and not args.filter:
        ap.error("--review needs --filter")

    videos = find_videos(args.inputs)
    if not videos:
        print("No videos found")
        sys.exit(1)
    os.makedirs(args.out, exist_ok=True)
    flt, rows = None, None
    mode = f"one photo every {args.interval:g} s"
    if args.filter:
        flt = Filter(args.min_brightness, args.min_sharpness, args.rel_sharpness, args.min_diff)
        rows = []
        mode = (f"best photo of every {args.interval:g} s, filters: brightness >= {args.min_brightness:g}, "
                f"sharpness >= {args.rel_sharpness:g} x video median"
                + (f" and >= {args.min_sharpness:g}" if args.min_sharpness else "")
                + f", hash diff >= {args.min_diff}")
        if args.review:
            for folder in ("kept",) + REJECT_FOLDERS:
                os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    print(f"{len(videos)} videos, {mode} -> {os.path.abspath(args.out)}")

    total = {}
    for i, video in enumerate(videos, 1):
        counts, note = extract(video, args.out, args.interval, args.quality, flt, args.review, rows)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        detail = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        print(f"[{i}/{len(videos)}] {video}: {detail or 'no frames'}{note}")

    if rows is not None:
        try:
            os.rmdir(os.path.join(args.out, "_pending"))
        except OSError:
            pass
        report = os.path.join(args.out, "report.csv")
        with open(report, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["recording", "camera", "time_s", "brightness", "sharpness", "blur_limit",
                        "hash_diff", "verdict"])
            w.writerows(rows)
        checked = sum(total.values())
        print(f"Done: kept {total.get('kept', 0)} of {checked} "
              f"(dark {total.get('dark', 0)}, blurry {total.get('blurry', 0)}, "
              f"duplicate {total.get('duplicate', 0)}); scores in {os.path.abspath(report)}")
    else:
        print(f"Done: {total.get('kept', 0)} photos in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
