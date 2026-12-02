"""
Две камеры RealSense + управление с телефона через браузер.

На телефоне: живое видео с обеих камер, кнопка «Снять», переключатель цвет/глубина.
Галерея: миниатюра последнего снимка слева от кнопки → все снимки, просмотр, удаление.
Снимки сохраняются на ноутбук в папку captures/<дата_время>/.

Установка:
    pip install pyrealsense2 opencv-python numpy flask

Запуск:
    python realsense_web.py
Затем на телефоне открыть адрес, который скрипт напечатает, например http://192.168.137.1:5000
(телефон и ноутбук должны быть в одной Wi-Fi сети, см. инструкцию).
"""

import os
import socket
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs
import re
import shutil

from flask import Flask, Response, abort, jsonify, request, send_file

COLOR_RES = (1280, 720)
DEPTH_RES = (848, 480)
FPS = 15

PREVIEW_WIDTH = 480      # ширина превью для телефона (меньше = плавнее по Wi-Fi)
PREVIEW_FPS = 10
PREVIEW_QUALITY = 65

OUT_DIR = "captures"
PORT = 5000


def depth_to_vis(depth_mm):
    return cv2.applyColorMap(cv2.convertScaleAbs(depth_mm, alpha=255 / 4000), cv2.COLORMAP_JET)


class Camera:
    def __init__(self, ctx, serial):
        self.serial = serial
        self.pipeline = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, *COLOR_RES, rs.format.bgr8, FPS)
        cfg.enable_stream(rs.stream.depth, *DEPTH_RES, rs.format.z16, FPS)
        profile = self.pipeline.start(cfg)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.latest = None  # (color_bgr, depth_mm)
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                frames = self.align.process(self.pipeline.wait_for_frames(5000))
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                c = np.asanyarray(color.get_data()).copy()
                d = (np.asanyarray(depth.get_data()).astype(np.float32)
                     * self.depth_scale * 1000).astype(np.uint16)
                with self.lock:
                    self.latest = (c, d)
            except RuntimeError as e:
                print(f"[{self.serial}] нет кадров: {e}")
                time.sleep(0.5)

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.running = False
        try:
            self.pipeline.stop()
        except Exception:
            pass


cameras = {}
capture_lock = threading.Lock()
shot_count = 0
app = Flask(__name__)


def capture_all():
    global shot_count
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    folder = os.path.join(OUT_DIR, stamp)
    os.makedirs(folder, exist_ok=True)
    saved, errors = 0, []
    for serial, cam in cameras.items():
        data = cam.get()
        if data is None:
            errors.append(f"{serial}: no frame")
            continue
        color, depth_mm = data
        cv2.imwrite(os.path.join(folder, f"{serial}_color.jpg"), color,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(folder, f"{serial}_depth.png"), depth_mm)
        cv2.imwrite(os.path.join(folder, f"{serial}_depth_vis.jpg"), depth_to_vis(depth_mm))
        saved += 1
    if saved:
        shot_count += 1
    print(f"Снимок {stamp}: камер сохранено {saved}" + (f", ошибки: {errors}" if errors else ""))
    return {"ok": not errors and saved > 0, "folder": stamp, "saved": saved,
            "errors": errors, "count": shot_count}


def mjpeg(serial, kind):
    cam = cameras.get(serial)
    period = 1.0 / PREVIEW_FPS
    while True:
        t0 = time.time()
        data = cam.get() if cam else None
        if data is not None:
            img = data[0] if kind == "color" else depth_to_vis(data[1])
            h, w = img.shape[:2]
            img = cv2.resize(img, (PREVIEW_WIDTH, int(h * PREVIEW_WIDTH / w)))
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
        time.sleep(max(0, period - (time.time() - t0)))


@app.route("/stream/<serial>")
def stream(serial):
    kind = request.args.get("type", "color")
    return Response(mjpeg(serial, kind), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/capture", methods=["POST"])
def capture():
    if not capture_lock.acquire(blocking=False):
        return jsonify({"ok": False, "errors": ["already capturing"]})
    try:
        return jsonify(capture_all())
    finally:
        capture_lock.release()


SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+(\.(jpg|png))?$")
DELETED_DIR = "_deleted"  # «удалённые» снимки переносятся сюда, а не стираются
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
    """Список снимков, новые сверху."""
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
    shutil.move(p, os.path.join(dst_root, folder))
    print(f"Снимок {folder} перенесён в {dst_root}")
    return jsonify({"ok": True})


@app.route("/status")
def status():
    return jsonify({"cameras": list(cameras.keys()), "count": shot_count})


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
  .flash { animation: f .3s; } @keyframes f { from { background:#fff; } }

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
  <div class="side">
    <button class="btn" id="mode">Depth</button>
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

<div class="overlay" id="viewer">
  <div class="top">
    <button class="btn" onclick="closeViewer()">← Gallery</button>
    <div class="title" id="vtitle"></div>
    <button class="btn" id="vmode">Depth</button>
  </div>
  <div class="viewer" id="vimgs"></div>
  <div class="nav">
    <button class="btn" onclick="step(-1)">‹ Newer</button>
    <button class="btn danger" onclick="del()">Delete</button>
    <button class="btn" onclick="step(1)">Older ›</button>
  </div>
</div>

<script>
let kind = "color", vkind = "color";
let serials = [], shots = [], cur = 0;
const $ = id => document.getElementById(id);

function nice(folder) {   // 20261202_133540_737 -> 02.12 13:35:40
  return folder.slice(6,8) + "." + folder.slice(4,6) + " " +
         folder.slice(9,11) + ":" + folder.slice(11,13) + ":" + folder.slice(13,15);
}
function src(folder, serial, k, thumb) {
  const f = k === "color" ? "_color.jpg" : "_depth_vis.jpg";
  return `/shot/${folder}/${serial}${f}` + (thumb ? "?thumb=1" : "");
}

// ---------- камера ----------
function render() {
  const box = $("cams");
  box.innerHTML = "";
  serials.forEach(s => {
    const d = document.createElement("div");
    d.className = "cam";
    d.innerHTML = `<div class="label">${s}</div><img src="/stream/${s}?type=${kind}&t=${Date.now()}">`;
    box.appendChild(d);
  });
}
function setLast() {
  $("last").style.backgroundImage = shots.length
    ? `url(${src(shots[0].folder, shots[0].serials[0], "color", true)})` : "none";
}
async function loadShots() {
  shots = await (await fetch("/shots")).json();
  $("gcount").textContent = shots.length;
  setLast();
}
fetch("/status").then(r => r.json()).then(j => {
  serials = j.cameras;
  $("count").textContent = j.count;
  render();
});
loadShots();

$("mode").onclick = e => {
  kind = kind === "color" ? "depth" : "color";
  e.target.textContent = kind === "color" ? "Depth" : "Color";
  render();
};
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

// ---------- галерея ----------
// Пока открыта галерея, живое видео отключаем, чтобы не грузить Wi-Fi.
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
      s.serials.map(ser => `<img loading="lazy" src="${src(s.folder, ser, "color", true)}">`).join("") +
      `</div><div class="t">${nice(s.folder)}</div>`;
    d.onclick = () => openViewer(i);
    g.appendChild(d);
  });
}

// ---------- просмотр ----------
function openViewer(i) { cur = i; drawViewer(); $("viewer").classList.add("open"); }
function closeViewer() { $("viewer").classList.remove("open"); drawGrid(); }
function drawViewer() {
  const s = shots[cur];
  if (!s) { closeViewer(); return; }
  $("vtitle").textContent = `${nice(s.folder)}  (${cur + 1}/${shots.length})`;
  $("vimgs").innerHTML = s.serials.map(ser =>
    `<div class="label">${ser}</div><a href="${src(s.folder, ser, vkind)}" target="_blank">` +
    `<img src="${src(s.folder, ser, vkind)}"></a>`).join("");
}
function step(d) {
  const n = cur + d;
  if (n >= 0 && n < shots.length) { cur = n; drawViewer(); }
}
$("vmode").onclick = e => {
  vkind = vkind === "color" ? "depth" : "color";
  e.target.textContent = vkind === "color" ? "Depth" : "Color";
  drawViewer();
};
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
// свайпы влево/вправо в просмотре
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
        print("Камеры RealSense не найдены")
        return
    print("Найдены камеры:", ", ".join(serials))
    for s in serials:
        cameras[s] = Camera(ctx, s)
        time.sleep(1)

    print("\nОткройте на телефоне один из адресов:")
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