"""
Two RealSense cameras controlled from a phone browser.

Phone: live view from both cameras (RGB only), SHOOT button, video recording.
Gallery: thumbnail of the last shot next to the button -> all shots, viewer, delete.
Shots and videos are saved on the laptop in captures/<date_time>/.

Install:
    pip install pyrealsense2 opencv-python numpy flask

Run:
    python realsense_web.py
Then open the address the script prints on the phone, e.g. http://192.168.137.1:5000
(phone and laptop must be on the same Wi-Fi network).
"""

import os
import socket
import struct
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs
import re
import shutil

from flask import Flask, Response, abort, jsonify, request, send_file

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    # Localized Windows error messages (e.g. Russian) can crash print() on a cp1252 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# COLOR_RES = (1280, 720)
COLOR_RES = (1920, 1080)
# FPS = 15
FPS = 30

# Color camera exposure, applied identically to all cameras at startup.
# A short exposure removes motion blur but darkens the image; compensate with
# more light (best) or GAIN (adds noise).
# AUTO_EXPOSURE is the startup mode; it can be switched from the phone (AE button).
# In auto mode the camera picks exposure and gain itself (brighter in dim light,
# but more motion blur); EXPOSURE/GAIN are used only in manual mode.
AUTO_EXPOSURE = False
AUTO_EXPOSURE_KEEP_FPS = True  # in auto mode, never lower the fps to get a longer exposure
EXPOSURE = 156            # in 0.1 ms units: 40 = 4 ms (camera default 156 = 15.6 ms)
GAIN = 64               # 0..128, camera default 64
POWER_LINE_FREQUENCY = 3  # against banding from flickering lights: 0 off, 1 = 50 Hz, 2 = 60 Hz, 3 auto

PREVIEW_WIDTH = 480      # phone preview width (smaller = smoother over Wi-Fi)
PREVIEW_FPS = 10
PREVIEW_QUALITY = 65

OUT_DIR = "captures"
PORT = 5000

STATS_PERIOD = 5  # while recording, print per-camera fps stats every this many seconds

VIDEO_FOURCC = cv2.VideoWriter_fourcc(*"mp4v")  # the only codec that writes reliably here without
                                                 # extra DLLs (H.264 needs the OpenH264 DLL)


def set_mp4_duration(path, seconds):
    """Stretch/shrink the frame durations in the mp4 header so the video lasts
    `seconds`. VideoWriter stamps the file with the nominal FPS, but the real fps
    (how many frames were actually encoded) can be lower, and without this fix the
    video plays back sped up. Only numbers in the moov atoms (stts/mdhd/tkhd/mvhd/elst)
    change and field sizes stay the same, so this is instant and needs no re-encode.
    Only moov (a few KB) is read into memory, not the whole file, which can be GBs."""
    with open(path, "r+b") as f:
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        off, moov = 0, None
        while off + 8 <= file_size:
            f.seek(off)
            size, typ = struct.unpack(">I4s", f.read(8))
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
            elif size == 0:
                size = file_size - off
            if size < 8:
                raise ValueError(f"corrupt atom {typ!r}")
            if typ == b"moov":
                moov = (off, size)
                break
            off += size
        if moov is None:
            raise ValueError("no moov atom")
        f.seek(moov[0])
        data = bytearray(f.read(moov[1]))

    atoms = {}

    def walk(off, end):
        while off + 8 <= end:
            size, typ = struct.unpack(">I4s", data[off:off + 8])
            hdr = 8
            if size == 1:
                size, hdr = struct.unpack(">Q", data[off + 8:off + 16])[0], 16
            elif size == 0:
                size = end - off
            if size < hdr:
                raise ValueError(f"corrupt atom {typ!r}")
            atoms.setdefault(typ, off + hdr)
            if typ in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"):
                walk(off + hdr, off + size)
            off += size

    walk(0, len(data))
    for need in (b"mvhd", b"tkhd", b"mdhd", b"stts"):
        if need not in atoms:
            raise ValueError(f"no {need.decode()} atom")

    def field(body, v0_off, v1_off):
        # (offset, format) of the duration field for a version 0 / version 1 atom
        return (body + v0_off, ">I") if data[body] == 0 else (body + v1_off, ">Q")

    def put(pos_fmt, value):
        pos, fmt = pos_fmt
        struct.pack_into(fmt, data, pos, int(value))

    mdhd = atoms[b"mdhd"]
    media_ts = struct.unpack(">I", data[mdhd + (12 if data[mdhd] == 0 else 20):][:4])[0]
    mvhd = atoms[b"mvhd"]
    movie_ts = struct.unpack(">I", data[mvhd + (12 if data[mvhd] == 0 else 20):][:4])[0]

    stts = atoms[b"stts"]
    n = struct.unpack(">I", data[stts + 4:stts + 8])[0]
    entries = [struct.unpack(">II", data[stts + 8 + 8 * i:stts + 16 + 8 * i]) for i in range(n)]
    frames = sum(c for c, _ in entries)
    old_media_dur = sum(c * d for c, d in entries)
    if not frames or not old_media_dur:
        raise ValueError("empty track")
    scale = seconds * media_ts / old_media_dur
    new_media_dur = 0
    for i, (c, d) in enumerate(entries):
        nd = max(1, round(d * scale))
        struct.pack_into(">II", data, stts + 8 + 8 * i, c, nd)
        new_media_dur += c * nd

    movie_dur = round(new_media_dur * movie_ts / media_ts)
    put(field(mdhd, 16, 24), new_media_dur)
    put(field(mvhd, 16, 24), movie_dur)
    put(field(atoms[b"tkhd"], 20, 28), movie_dur)
    if b"elst" in atoms:
        elst = atoms[b"elst"]
        if struct.unpack(">I", data[elst + 4:elst + 8])[0] == 1:
            put(field(elst, 8, 8), movie_dur)

    with open(path, "r+b") as f:
        f.seek(moov[0])
        f.write(data)


class Camera:
    def __init__(self, ctx, serial):
        self.serial = serial
        self.pipeline = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, *COLOR_RES, rs.format.bgr8, FPS)
        profile = self.pipeline.start(cfg)
        self.sensor = profile.get_device().first_color_sensor()
        self.sensor.set_option(rs.option.power_line_frequency, POWER_LINE_FREQUENCY)
        self.set_auto_exposure(AUTO_EXPOSURE)
        self.latest_color = None
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        self.writer = None
        self.write_lock = threading.Lock()
        self.record_stop_event = threading.Event()
        self.record_thread = None
        self.rec_tmp_path = None
        self.rec_final_path = None
        self.rec_frame_count = 0
        self.rec_start_time = None
        self._reset_stats()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def set_auto_exposure(self, on):
        """Switch between auto exposure and the fixed EXPOSURE/GAIN. Works while
        streaming and recording."""
        sensor = self.sensor
        if sensor.supports(rs.option.auto_exposure_priority):
            # 1 (camera default) lets auto exposure drop the fps in dim light
            sensor.set_option(rs.option.auto_exposure_priority, 0 if AUTO_EXPOSURE_KEEP_FPS else 1)
        sensor.set_option(rs.option.enable_auto_exposure, 1 if on else 0)
        if on:
            print(f"[{self.serial}] auto exposure on")
            return
        sensor.set_option(rs.option.exposure, EXPOSURE)
        sensor.set_option(rs.option.gain, GAIN)
        print(f"[{self.serial}] manual exposure {sensor.get_option(rs.option.exposure) / 10:g} ms, "
              f"gain {sensor.get_option(rs.option.gain):g}")

    def auto_exposure_on(self):
        return bool(self.sensor.get_option(rs.option.enable_auto_exposure))

    def _reset_stats(self):
        self.stat_t0 = time.time()
        self.stat_in = 0          # frames that reached us
        self.stat_lost = 0        # gaps in the camera's frame numbers
        self.stat_proc = 0.0      # total frame processing time in _loop
        self.stat_written0 = self.rec_frame_count
        self.last_frame_no = None

    def _loop(self):
        while self.running:
            try:
                frameset = self.pipeline.wait_for_frames(5000)
                t_proc = time.time()
                color = frameset.get_color_frame()
                if not color:
                    continue
                c = np.asanyarray(color.get_data()).copy()
                with self.lock:
                    self.latest_color = c
                self.new_frame_event.set()
                self._update_stats(color, time.time() - t_proc)
            except RuntimeError as e:
                print(f"[{self.serial}] no frames: {e}")
                time.sleep(0.5)

    def _update_stats(self, color, proc_time):
        # The camera numbers its frames: a gap means a frame was lost on the way
        # (USB/driver) or the SDK dropped it because we didn't pick it up in time.
        # Processing time shows whether this loop itself is the bottleneck.
        fn = color.get_frame_number()
        if self.last_frame_no is not None and fn > self.last_frame_no + 1:
            self.stat_lost += fn - self.last_frame_no - 1
        self.last_frame_no = fn
        self.stat_in += 1
        self.stat_proc += proc_time
        dt = time.time() - self.stat_t0
        if dt < STATS_PERIOD:
            return
        if self.writer is not None:
            written = self.rec_frame_count - self.stat_written0
            print(f"[{self.serial}] camera delivered {self.stat_in / dt:.1f} fps "
                  f"(lost {self.stat_lost}), processing {1000 * self.stat_proc / max(1, self.stat_in):.0f} ms/frame, "
                  f"written {written / dt:.1f} fps")
        self._reset_stats()

    def get_color(self):
        with self.lock:
            return self.latest_color

    def start_recording(self, path):
        self.rec_final_path = path
        self.rec_tmp_path = path + ".tmp.mp4"
        self.rec_frame_count = 0
        self.rec_start_time = time.time()
        with self.write_lock:
            self.writer = cv2.VideoWriter(self.rec_tmp_path, VIDEO_FOURCC, FPS, COLOR_RES)
        self._reset_stats()
        self.record_stop_event.clear()
        self.record_thread = threading.Thread(target=self._record_loop, daemon=True)
        self.record_thread.start()

    def _record_loop(self):
        # Write each frame exactly when it arrives from the camera (signalled by
        # _loop), in a separate thread: not on a timer that repeats the last frame
        # (that causes visible freezes/stutter) and not inside _loop() (the encoder
        # would then slow down frame capture). If encoding falls behind, extra
        # frames are skipped rather than duplicated; the real fps for the correct
        # duration is computed afterwards in stop_recording.
        while not self.record_stop_event.is_set():
            if not self.new_frame_event.wait(timeout=0.5):
                continue
            self.new_frame_event.clear()
            frame = self.get_color()
            if frame is not None:
                with self.write_lock:
                    if self.writer is not None:
                        self.writer.write(frame)
                        self.rec_frame_count += 1

    def stop_recording(self):
        self.record_stop_event.set()
        if self.record_thread is not None:
            self.record_thread.join(timeout=5)
            self.record_thread = None
        duration = (time.time() - self.rec_start_time) if self.rec_start_time else 0
        with self.write_lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            frame_count = self.rec_frame_count
        tmp_path, final_path = self.rec_tmp_path, self.rec_final_path
        self.rec_tmp_path = self.rec_final_path = self.rec_start_time = None
        if tmp_path and os.path.exists(tmp_path):
            if frame_count and duration > 0:
                try:
                    set_mp4_duration(tmp_path, duration)
                except Exception as e:
                    print(f"[{self.serial}] could not fix fps in {tmp_path}: {e}")
            os.replace(tmp_path, final_path)
            print(f"[{self.serial}] wrote {frame_count} frames in {duration:.1f} s "
                  f"(~{frame_count / duration if duration else 0:.1f} fps)")

    def stop(self):
        self.running = False
        self.stop_recording()
        try:
            self.pipeline.stop()
        except Exception:
            pass


cameras = {}
capture_lock = threading.Lock()
shot_count = 0
app = Flask(__name__)

recording_lock = threading.Lock()
recording_state = {"active": False, "folder": None, "start": None}


def capture_all():
    global shot_count
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    folder = os.path.join(OUT_DIR, stamp)
    os.makedirs(folder, exist_ok=True)
    saved, errors = 0, []
    for serial, cam in cameras.items():
        color = cam.get_color()
        if color is None:
            errors.append(f"{serial}: no frame")
            continue
        cv2.imwrite(os.path.join(folder, f"{serial}_color.jpg"), color,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
    if saved:
        shot_count += 1
    print(f"Shot {stamp}: saved {saved} camera(s)" + (f", errors: {errors}" if errors else ""))
    return {"ok": not errors and saved > 0, "folder": stamp, "saved": saved,
            "errors": errors, "count": shot_count}


def start_recording_all():
    with recording_lock:
        if recording_state["active"]:
            return {"ok": False, "error": "already recording"}
        if not cameras:
            return {"ok": False, "error": "no cameras"}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_video"
        folder = os.path.join(OUT_DIR, stamp)
        os.makedirs(folder, exist_ok=True)
        for serial, cam in cameras.items():
            cam.start_recording(os.path.join(folder, f"{serial}_color.mp4"))
        recording_state.update(active=True, folder=stamp, start=time.time())
        print(f"Recording started: {stamp}")
        return {"ok": True, "folder": stamp}


def stop_recording_all():
    # Hold recording_lock only for the quick state switch: /record/status polling
    # takes the same lock and must not wait for the files to be closed.
    with recording_lock:
        if not recording_state["active"]:
            return {"ok": False, "error": "not recording"}
        folder = recording_state["folder"]
        duration = time.time() - recording_state["start"]
        cams = dict(cameras)
        recording_state.update(active=False, folder=None, start=None)

    threads = {serial: threading.Thread(target=cam.stop_recording) for serial, cam in cams.items()}
    for t in threads.values():
        t.start()
    for serial, t in threads.items():
        t.join(timeout=120)
        if t.is_alive():
            print(f"[{serial}] closing the video file took over 120 s, continuing in background")
    print(f"Recording stopped: {folder}, duration {duration:.1f} s")
    return {"ok": True, "folder": folder, "duration": duration}


def mjpeg(serial):
    cam = cameras.get(serial)
    period = 1.0 / PREVIEW_FPS
    while True:
        t0 = time.time()
        img = cam.get_color() if cam else None
        if img is not None:
            h, w = img.shape[:2]
            img = cv2.resize(img, (PREVIEW_WIDTH, int(h * PREVIEW_WIDTH / w)))
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
        time.sleep(max(0, period - (time.time() - t0)))


@app.route("/stream/<serial>")
def stream(serial):
    return Response(mjpeg(serial), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/capture", methods=["POST"])
def capture():
    if not capture_lock.acquire(blocking=False):
        return jsonify({"ok": False, "errors": ["already capturing"]})
    try:
        return jsonify(capture_all())
    finally:
        capture_lock.release()


@app.route("/record/start", methods=["POST"])
def record_start():
    return jsonify(start_recording_all())


@app.route("/record/stop", methods=["POST"])
def record_stop():
    return jsonify(stop_recording_all())


@app.route("/record/status")
def record_status():
    with recording_lock:
        active, folder, start = (recording_state["active"], recording_state["folder"],
                                  recording_state["start"])
    return jsonify({"active": active, "folder": folder,
                     "elapsed": (time.time() - start) if active else 0})


SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+(\.(jpg|png|mp4))?$")
DELETED_DIR = "_deleted"  # "deleted" shots are moved here, not erased
thumb_cache = {}


def shot_path(folder, name=None):
    if not SAFE_NAME.match(folder) or folder == DELETED_DIR or (name and not SAFE_NAME.match(name)):
        abort(404)
    p = os.path.join(OUT_DIR, folder, name) if name else os.path.join(OUT_DIR, folder)
    if not os.path.exists(p):
        abort(404)
    return p


@app.route("/shots")
def shots():
    """List of shots, newest first."""
    if not os.path.isdir(OUT_DIR):
        return jsonify([])
    items = []
    for folder in sorted(os.listdir(OUT_DIR), reverse=True):
        p = os.path.join(OUT_DIR, folder)
        if folder == DELETED_DIR or not os.path.isdir(p):
            continue
        serials = sorted(f[:-len("_color.jpg")] for f in os.listdir(p) if f.endswith("_color.jpg"))
        if serials:
            items.append({"folder": folder, "serials": serials})
    limit = int(request.args.get("limit", 200))
    return jsonify(items[:limit])


@app.route("/recordings")
def recordings():
    """List of video recordings, newest first."""
    if not os.path.isdir(OUT_DIR):
        return jsonify([])
    items = []
    for folder in sorted(os.listdir(OUT_DIR), reverse=True):
        p = os.path.join(OUT_DIR, folder)
        if folder == DELETED_DIR or not os.path.isdir(p) or not folder.endswith("_video"):
            continue
        serials = sorted(f[:-len("_color.mp4")] for f in os.listdir(p) if f.endswith("_color.mp4"))
        if serials:
            items.append({"folder": folder, "serials": serials})
    limit = int(request.args.get("limit", 200))
    return jsonify(items[:limit])


@app.route("/video/<folder>/<name>")
def video_file(folder, name):
    p = shot_path(folder, name)
    return send_file(os.path.abspath(p))


@app.route("/shot/<folder>/<name>")
def shot_file(folder, name):
    p = shot_path(folder, name)
    if request.args.get("thumb"):
        key = (p, os.path.getmtime(p))
        if key not in thumb_cache:
            img = cv2.imread(p)
            h, w = img.shape[:2]
            img = cv2.resize(img, (320, int(h * 320 / w)))
            thumb_cache[key] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        return Response(thumb_cache[key], mimetype="image/jpeg")
    return send_file(os.path.abspath(p))


@app.route("/shot/<folder>", methods=["DELETE"])
def shot_delete(folder):
    p = shot_path(folder)
    dst_root = os.path.join(OUT_DIR, DELETED_DIR)
    os.makedirs(dst_root, exist_ok=True)
    dst = os.path.join(dst_root, folder)
    # copytree separately from deleting the source: right after a recording stops,
    # Windows/FFmpeg may briefly keep the .mp4 locked for delete/rename (not for read),
    # and retrying shutil.move in that case would nest the folder inside itself
    if not os.path.exists(dst):
        shutil.copytree(p, dst)
    for attempt in range(10):
        try:
            shutil.rmtree(p)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.3)
    print(f"{folder} moved to {dst_root}")
    return jsonify({"ok": True})


def auto_exposure_state():
    return all(cam.auto_exposure_on() for cam in cameras.values()) if cameras else False


@app.route("/exposure/auto", methods=["POST"])
def exposure_auto():
    """Body {"on": true|false}: switch auto exposure on all cameras."""
    on = bool((request.get_json(silent=True) or {}).get("on"))
    errors = []
    for serial, cam in cameras.items():
        try:
            cam.set_auto_exposure(on)
        except Exception as e:
            errors.append(f"{serial}: {e}")
            print(f"[{serial}] could not switch auto exposure: {e}")
    return jsonify({"ok": not errors, "auto": auto_exposure_state(), "errors": errors})


@app.route("/status")
def status():
    return jsonify({"cameras": list(cameras.keys()), "count": shot_count,
                    "auto": auto_exposure_state()})


PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>RealSense</title>
<style>
  * { box-sizing:border-box; }
  body { margin:0; background:#111; color:#eee; font-family:system-ui,sans-serif; }
  button { font-family:inherit; }
  .cams { display:flex; flex-direction:column; gap:6px; padding:6px; padding-bottom:130px; }
  @media (orientation: landscape) { .cams { flex-direction:row; } .cams > div { flex:1; } }
  .cam img { width:100%; display:block; border-radius:8px; background:#222; }
  .label { font-size:12px; opacity:.6; margin:2px 4px; }
  .bar { position:fixed; left:0; right:0; bottom:0; background:#000c; padding:12px;
         display:flex; align-items:center; gap:12px; }
  #shoot { flex:1; height:90px; font-size:28px; font-weight:600; border:none;
           border-radius:45px; background:#e33; color:#fff; }
  #shoot:active { transform:scale(.97); }
  #shoot.wait { background:#777; }
  .side { display:flex; flex-direction:column; gap:6px; font-size:14px; min-width:90px; }
  .btn { padding:8px 10px; border-radius:8px; border:none; background:#333; color:#eee; font-size:14px; }
  #msg { font-size:13px; }
  #last { width:70px; height:70px; border-radius:10px; background:#222 center/cover;
          border:2px solid #555; flex:none; }
  #vidbtn { width:70px; height:70px; border-radius:10px; background:#222; border:2px solid #555;
            flex:none; font-size:28px; color:#eee; }
  .flash { animation: f .3s; } @keyframes f { from { background:#fff; } }
  #rec.active { background:#e33 !important; color:#fff; animation: blink 1s infinite; }
  @keyframes blink { 50% { opacity:.55; } }
  .item video { width:50%; display:block; aspect-ratio:16/9; object-fit:cover; background:#000; }
  .item video:only-child { width:100%; }

  .overlay { position:fixed; inset:0; background:#111; overflow-y:auto; display:none; z-index:10; }
  .overlay.open { display:block; }
  .top { position:sticky; top:0; background:#111e; padding:10px; display:flex;
         align-items:center; gap:10px; z-index:1; }
  .top .title { flex:1; font-weight:600; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:8px; padding:8px; }
  .item { background:#1c1c1c; border-radius:8px; overflow:hidden; }
  .item .pics { display:flex; }
  .item .pics img { width:50%; display:block; aspect-ratio:16/9; object-fit:cover; }
  .item .pics img:only-child { width:100%; }
  .item .t { font-size:12px; padding:4px 6px; opacity:.7; }
  .viewer { padding:8px; display:flex; flex-direction:column; gap:8px; }
  .viewer img { width:100%; border-radius:8px; background:#222; }
  .nav { display:flex; gap:8px; padding:8px; }
  .nav .btn { flex:1; padding:14px; font-size:16px; }
  .danger { background:#722 !important; }
  .empty { padding:40px; text-align:center; opacity:.6; }
</style></head><body>

<div class="cams" id="cams"></div>
<div class="bar">
  <div id="last" title="Gallery"></div>
  <button id="vidbtn" title="Videos">🎬</button>
  <div class="side">
    <button class="btn" id="rec">● REC</button>
    <button class="btn" id="ae">AE: …</button>
    <div>Shots: <b id="count">0</b></div>
    <div id="msg"></div>
  </div>
  <button id="shoot">SHOOT</button>
</div>

<div class="overlay" id="gallery">
  <div class="top">
    <button class="btn" onclick="closeGallery()">← Camera</button>
    <div class="title">Gallery (<span id="gcount">0</span>)</div>
  </div>
  <div class="grid" id="grid"></div>
</div>

<div class="overlay" id="videoGallery">
  <div class="top">
    <button class="btn" onclick="closeVideoGallery()">← Camera</button>
    <div class="title">Videos (<span id="vgcount">0</span>)</div>
  </div>
  <div class="grid" id="vgrid"></div>
</div>

<div class="overlay" id="viewer">
  <div class="top">
    <button class="btn" onclick="closeViewer()">← Gallery</button>
    <div class="title" id="vtitle"></div>
  </div>
  <div class="viewer" id="vimgs"></div>
  <div class="nav">
    <button class="btn" onclick="step(-1)">‹ Newer</button>
    <button class="btn danger" onclick="del()">Delete</button>
    <button class="btn" onclick="step(1)">Older ›</button>
  </div>
</div>

<script>
let serials = [], shots = [], cur = 0;
const $ = id => document.getElementById(id);

function nice(folder) {   // 20261202_133540_737 -> 02.12 13:35:40
  return folder.slice(6,8) + "." + folder.slice(4,6) + " " +
         folder.slice(9,11) + ":" + folder.slice(11,13) + ":" + folder.slice(13,15);
}
function src(folder, serial, thumb) {
  return `/shot/${folder}/${serial}_color.jpg` + (thumb ? "?thumb=1" : "");
}

// ---------- camera ----------
function render() {
  const box = $("cams");
  box.innerHTML = "";
  serials.forEach(s => {
    const d = document.createElement("div");
    d.className = "cam";
    d.innerHTML = `<div class="label">${s}</div><img src="/stream/${s}?t=${Date.now()}">`;
    box.appendChild(d);
  });
}
function setLast() {
  $("last").style.backgroundImage = shots.length
    ? `url(${src(shots[0].folder, shots[0].serials[0], true)})` : "none";
}
async function loadShots() {
  shots = await (await fetch("/shots")).json();
  $("gcount").textContent = shots.length;
  setLast();
}
fetch("/status").then(r => r.json()).then(j => {
  serials = j.cameras;
  $("count").textContent = j.count;
  setAe(j.auto);
  render();
});

// ---------- auto exposure ----------
let aeOn = false;
function setAe(on) {
  aeOn = on;
  $("ae").textContent = "AE: " + (on ? "AUTO" : "MANUAL");
  $("ae").style.background = on ? "#2a6" : "#333";
}
$("ae").onclick = async () => {
  try {
    const r = await (await fetch("/exposure/auto", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: !aeOn }) })).json();
    setAe(r.auto);
    $("msg").textContent = r.ok ? (r.auto ? "Auto exposure" : "Manual exposure")
                                : "AE error: " + r.errors.join(", ");
  } catch (e) {
    $("msg").textContent = "No connection to laptop";
  }
};
loadShots();

const btn = $("shoot");
btn.onclick = async () => {
  if (btn.classList.contains("wait")) return;
  btn.classList.add("wait");
  try {
    const r = await (await fetch("/capture", { method: "POST" })).json();
    if (r.ok) {
      $("count").textContent = r.count;
      $("msg").textContent = "✓ " + nice(r.folder).slice(6);
      document.body.classList.add("flash");
      setTimeout(() => document.body.classList.remove("flash"), 300);
      if (navigator.vibrate) navigator.vibrate(80);
      loadShots();
    } else {
      $("msg").textContent = "Error: " + r.errors.join(", ");
      if (navigator.vibrate) navigator.vibrate([200, 100, 200]);
    }
  } catch (e) {
    $("msg").textContent = "No connection to laptop";
  }
  btn.classList.remove("wait");
};

// ---------- video recording ----------
let recActive = false;
function fmtElapsed(s) {
  s = Math.floor(s);
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}
async function refreshRecStatus() {
  const st = await (await fetch("/record/status")).json();
  recActive = st.active;
  const b = $("rec");
  if (recActive) { b.classList.add("active"); b.textContent = "⏹ " + fmtElapsed(st.elapsed); }
  else { b.classList.remove("active"); b.textContent = "● REC"; }
}
$("rec").onclick = async () => {
  const r = await (await fetch(recActive ? "/record/stop" : "/record/start", { method: "POST" })).json();
  if (!r.ok) { $("msg").textContent = "Rec error: " + (r.error || ""); return; }
  $("msg").textContent = recActive ? "Saved: " + nice(r.folder).slice(6) : "● Recording...";
  if (recActive) loadRecordings();
  refreshRecStatus();
};
setInterval(refreshRecStatus, 1000);
refreshRecStatus();

// ---------- video gallery ----------
let recordings = [];
async function loadRecordings() {
  recordings = await (await fetch("/recordings")).json();
  $("vgcount").textContent = recordings.length;
}
function drawVideoGrid() {
  const g = $("vgrid");
  if (!recordings.length) { g.innerHTML = '<div class="empty">No recordings yet</div>'; return; }
  g.innerHTML = "";
  recordings.forEach(r => {
    const d = document.createElement("div");
    d.className = "item";
    d.innerHTML = `<div class="pics">` +
      r.serials.map(ser => `<video controls preload="none" src="/video/${r.folder}/${ser}_color.mp4"></video>`).join("") +
      `</div><div class="t">${nice(r.folder)}` +
      `<button class="btn danger" style="float:right;padding:2px 10px;" onclick="delRecording('${r.folder}')">✕</button></div>`;
    g.appendChild(d);
  });
}
async function delRecording(folder) {
  if (!confirm("Delete recording " + nice(folder) + "?")) return;
  await fetch("/shot/" + folder, { method: "DELETE" });
  await loadRecordings();
  drawVideoGrid();
}
function openVideoGallery() {
  $("cams").innerHTML = "";
  $("videoGallery").classList.add("open");
  loadRecordings().then(drawVideoGrid);
}
function closeVideoGallery() {
  $("videoGallery").classList.remove("open");
  render();
}
$("vidbtn").onclick = openVideoGallery;
loadRecordings();

// ---------- gallery ----------
// While the gallery is open, the live view is turned off to spare Wi-Fi.
function openGallery() {
  $("cams").innerHTML = "";
  $("gallery").classList.add("open");
  loadShots().then(drawGrid);
}
function closeGallery() {
  $("gallery").classList.remove("open");
  render();
}
$("last").onclick = openGallery;

function drawGrid() {
  const g = $("grid");
  if (!shots.length) { g.innerHTML = '<div class="empty">No shots yet</div>'; return; }
  g.innerHTML = "";
  shots.forEach((s, i) => {
    const d = document.createElement("div");
    d.className = "item";
    d.innerHTML = `<div class="pics">` +
      s.serials.map(ser => `<img loading="lazy" src="${src(s.folder, ser, true)}">`).join("") +
      `</div><div class="t">${nice(s.folder)}</div>`;
    d.onclick = () => openViewer(i);
    g.appendChild(d);
  });
}

// ---------- viewer ----------
function openViewer(i) { cur = i; drawViewer(); $("viewer").classList.add("open"); }
function closeViewer() { $("viewer").classList.remove("open"); drawGrid(); }
function drawViewer() {
  const s = shots[cur];
  if (!s) { closeViewer(); return; }
  $("vtitle").textContent = `${nice(s.folder)}  (${cur + 1}/${shots.length})`;
  $("vimgs").innerHTML = s.serials.map(ser =>
    `<div class="label">${ser}</div><a href="${src(s.folder, ser)}" target="_blank">` +
    `<img src="${src(s.folder, ser)}"></a>`).join("");
}
function step(d) {
  const n = cur + d;
  if (n >= 0 && n < shots.length) { cur = n; drawViewer(); }
}
async function del() {
  const s = shots[cur];
  if (!confirm("Delete shot " + nice(s.folder) + "?")) return;
  await fetch("/shot/" + s.folder, { method: "DELETE" });
  shots.splice(cur, 1);
  $("gcount").textContent = shots.length;
  setLast();
  if (cur >= shots.length) cur = shots.length - 1;
  drawViewer();
}
// left/right swipes in the viewer
let x0 = null;
$("viewer").addEventListener("touchstart", e => x0 = e.touches[0].clientX);
$("viewer").addEventListener("touchend", e => {
  if (x0 === null) return;
  const dx = e.changedTouches[0].clientX - x0;
  if (Math.abs(dx) > 60) step(dx < 0 ? 1 : -1);
  x0 = null;
});
</script></body></html>"""


@app.route("/")
def index():
    return PAGE


def local_ips():
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main():
    ctx = rs.context()
    serials = [d.get_info(rs.camera_info.serial_number) for d in ctx.query_devices()]
    if not serials:
        print("No RealSense cameras found")
        return
    print("Cameras found:", ", ".join(serials))
    for s in serials:
        try:
            cameras[s] = Camera(ctx, s)
        except Exception as e:
            print(f"[{s}] failed to start: {e}")
            print(f"[{s}] likely cause: not enough USB bandwidth for "
                  f"{COLOR_RES[0]}x{COLOR_RES[1]}@{FPS}fps; plug this camera "
                  f"directly into its own USB3 port (not via a hub, not a USB2 port)")
        time.sleep(1)
    if not cameras:
        print("No camera started")
        return
    if len(cameras) < len(serials):
        print(f"\nStarted {len(cameras)} of {len(serials)} cameras, continuing with those")

    print("\nOpen one of these addresses on the phone:")
    for ip in local_ips():
        print(f"   http://{ip}:{PORT}")
    print()
    try:
        app.run(host="0.0.0.0", port=PORT, threaded=True)
    finally:
        for c in cameras.values():
            c.stop()


if __name__ == "__main__":
    main()