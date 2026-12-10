# RealSense photo & video capture

Capture photos and video from one or more Intel RealSense cameras at the same time,
controlled from a phone browser. Built for collecting image datasets (e.g. cables and
debris): record video from all cameras simultaneously, then cut it into frames.

- Live preview from every connected camera on the phone
- **SHOOT**: saves one JPEG per camera, all taken at the same moment
- **REC**: records an MP4 per camera, all started and stopped together
- Gallery for photos and videos, with delete
- RGB only (the depth stream is not used)

Tested on Windows 11 with two RealSense D435i cameras.

## Requirements

**Hardware**
- One or more Intel RealSense cameras (D400 series)
- A USB **3** port for each camera (blue port, or USB-C)
- A laptop and a phone on the same Wi-Fi network

**Software**
- Python **3.9 – 3.14**, 64-bit

  > `pyrealsense2` only ships wheels for these Python versions. On Python 3.15 or
  > newer, `pip install pyrealsense2` fails with *"No matching distribution found"*.
  > If your default Python is too new, install 3.13 alongside it from
  > [python.org](https://www.python.org/downloads/) and use it for this project (see below).

- Python packages (in `requirements.txt`): `pyrealsense2`, `opencv-python`, `numpy`, `flask`

You do **not** need the RealSense SDK or RealSense Viewer installed; `pyrealsense2`
includes everything needed.

## Installation

From the project folder, in PowerShell:

```powershell
# 1. Create a virtual environment with a supported Python version
#    (py -0 lists the installed versions)
py -3.13 -m venv .venv

# 2. Activate it
.venv\Scripts\Activate.ps1

# 3. Install the dependencies
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Connecting the cameras

1. Plug each camera **directly** into its own USB 3 port. Avoid USB 2 ports and,
   where possible, passive hubs or adapters: at 1920×1080 @ 30 fps each camera needs
   about 125 MB/s.
2. Use the USB cable that came with the camera, or another USB 3 cable. Many USB-C
   cables are USB 2 only and will limit the camera.
3. Check that the cameras are detected:

   ```powershell
   python -c "import pyrealsense2 as rs; [print(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number), 'USB', d.get_info(rs.camera_info.usb_type_descriptor)) for d in rs.context().query_devices()]"
   ```

   Each camera should be listed with `USB 3.x`. If one shows `USB 2.x`, move it to
   another port or change the cable.

4. Close RealSense Viewer and any other program using the cameras: a camera can only
   be opened by one program at a time.

## Connecting the phone

The phone and the laptop must be on the same network. Either:

- connect both to the same Wi-Fi, **or**
- turn on **Mobile hotspot** on the laptop (Windows Settings → Network & internet →
  Mobile hotspot) and connect the phone to it. The laptop's address is then usually
  `192.168.137.1`.

The first time you run the app, Windows Firewall asks whether to allow Python on the
network. Allow it on **private** networks, otherwise the phone cannot connect.

## Running

```powershell
.venv\Scripts\Activate.ps1
python realsense_web.py
```

The console shows the cameras it found, the exposure applied to each, and the
addresses to open on the phone:

```
Cameras found: 135122077797, 902512070389
[135122077797] manual exposure 15.6 ms, gain 64
[902512070389] manual exposure 15.6 ms, gain 64

Open one of these addresses on the phone:
   http://192.168.1.81:5000
```

Open one of the addresses in the phone's browser. Stop the app with `Ctrl+C`.

## Using the app

| Control | What it does |
|---|---|
| Live view | One preview per camera, labelled with its serial number |
| **SHOOT** | Saves a full-resolution JPEG from every camera at the same moment. The phone vibrates and the counter goes up |
| **● REC** | Starts recording on all cameras; the button blinks and shows the elapsed time. Press **⏹** to stop |
| **AE: MANUAL / AUTO** | Switches auto exposure on all cameras at once, also while recording. **MANUAL** uses the fixed `EXPOSURE`/`GAIN` (sharper, darker in dim light). **AUTO** (green) lets the cameras choose exposure and gain like RealSense Viewer does (brighter, more motion blur) |
| Thumbnail (left) | Opens the photo gallery: tap a shot to view it full size, swipe or use *Newer/Older*, *Delete* |
| 🎬 | Opens the video gallery: play or delete recordings |

While a gallery is open, the live view is paused to save Wi-Fi bandwidth.

Keep the phone screen on while recording. If the screen locks, the browser pauses the
page and the timer appears frozen; recording continues on the laptop. Reload the page
to resync.

**Watch the live view on the phone only, not in a browser on the laptop.** Encoding two
Full HD videos takes most of the laptop's CPU; a browser showing the preview on the
same laptop takes enough of the rest that recordings drop to 21–24 fps instead of 30.
Running on battery barely matters (~29 fps with the phone only).

**Deleting** does not erase anything: the shot or recording is moved to
`captures/_deleted/`, so it can be recovered.

## Output

Everything is saved on the laptop in `captures/`:

```
captures/
├── 20261202_154015_942/              # a photo (date_time_milliseconds)
│   ├── 135122077797_color.jpg        # one JPEG per camera, file name = camera serial
│   └── 902512070389_color.jpg
├── 20261202_154652_video/            # a recording
│   ├── 135122077797_color.mp4
│   └── 902512070389_color.mp4
└── _deleted/                         # deleted shots and recordings
```

`captures/` is excluded from git.

## Cutting videos into photos

`extract_frames.py` turns the recorded videos into JPG photos (for example, to
build a training dataset) and saves them all into one folder. The cameras and
the web app are not needed for this, only the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
python extract_frames.py
```

By default it takes every video in `captures/` (except `captures/_deleted/`),
saves one photo per second of video and writes them to `frames/`:

```
frames/
├── 20261209_144646_video_135122077797_0000.00s.jpg   # recording_camera serial_time in video
├── 20261209_144646_video_135122077797_0001.00s.jpg
├── ...
└── 20261209_144646_video_902512070389_0000.00s.jpg
```

Photos from different recordings and cameras never overwrite each other, and
sorting by name keeps them in recording order.

| Option | Default | Meaning |
|---|---|---|
| `inputs` (positional) | `captures` | Recording folders or `.mp4` files to process; folders are searched recursively |
| `--out` | `frames` | Output folder (created if missing) |
| `--interval` | `1.0` | Seconds between saved photos, e.g. `0.5` = 2 photos per second |
| `--quality` | `95` | JPEG quality, 0–100 |
| `--filter` | off | Keep only useful photos (see below) |
| `--review` | off | With `--filter`: also save the rejected photos, sorted into folders, to check the filter by eye |
| `--min-brightness` | `25` | Mean brightness (0–255) below which a photo counts as dark |
| `--rel-sharpness` | `0.5` | A photo counts as blurry if its sharpness is below this fraction of the video's median sharpness |
| `--min-sharpness` | `0` (off) | Additionally, a fixed sharpness below which a photo is always blurry |
| `--min-diff` | `16` | How many of 64 hash bits must differ from the last kept photo; fewer = duplicate. Above ~20, new small objects get lost: the hash sees mostly large shapes such as a long cable |

Examples:

```powershell
python extract_frames.py --interval 0.5                      # 2 photos per second
python extract_frames.py --out D:\dataset\frames             # another output folder
python extract_frames.py captures\20261209_144646_video      # only one recording
```

Running it again overwrites photos with the same names, so it is safe to repeat.
`frames/` is excluded from git.

### Filtering out bad and repeated frames

Photos taken every second are often nearly identical (the camera stood still) or
smeared (the camera moved). With `--filter` the script, entirely locally:

1. scores about 10 frames in each interval and takes the **sharpest** one instead of
   the first one;
2. drops it as **dark** if its mean brightness is below `--min-brightness`;
3. drops it as **blurry** if its sharpness (variance of the Laplacian: sharp edges give
   high values) is below half (`--rel-sharpness`) of the typical (median) sharpness of
   the same video. The limit is relative because the score depends on the scene: a
   plain concrete floor in dim light scores 10–25 even in focus, a busy office 150–300;
4. drops it as a **duplicate** if it looks almost the same as the last kept photo of
   that video (perceptual hash: the frame is shrunk to 9×8 pixels and turned into 64
   bits; fewer than `--min-diff` bits differ).

The thresholds depend on the scenes, so check them on a sample first with `--review`:

```powershell
python extract_frames.py --filter --review --out review captures\20261210_160324_video
```

```
review/
├── kept/        # what would go into the dataset
├── dark/
├── blurry/
├── duplicate/
└── report.csv   # brightness, sharpness and hash difference of every photo
```

In review mode the scores are added to the file names, e.g.
`..._0012.03s_b110_s272_d5.jpg` = brightness 110, sharpness 272, 5 bits differ from the
last kept photo. Look through the folders, adjust the thresholds if needed, then run
without `--review` to get only the kept photos:

```powershell
python extract_frames.py --filter
```

The script prints each video's median sharpness and blur limit, and `report.csv` has
a `blur_limit` column. Filtering takes about 25 minutes for
an hour of video from two cameras.

## Settings

Edit the constants at the top of `realsense_web.py`, then restart the app.

| Setting | Default | Meaning |
|---|---|---|
| `COLOR_RES` | `(1920, 1080)` | Camera resolution. `(1280, 720)` gives smaller files and less CPU load |
| `FPS` | `30` | Camera frame rate |
| `AUTO_EXPOSURE` | `False` | Exposure mode at startup. `True` lets the camera choose exposure (longer in dim light, more motion blur). Can be switched from the phone with the **AE** button |
| `AUTO_EXPOSURE_KEEP_FPS` | `True` | In auto mode, keep the full frame rate instead of lowering it to get a longer exposure in dim light |
| `EXPOSURE` | `156` | Manual exposure in 0.1 ms units (`156` = 15.6 ms). Shorter = less motion blur but darker |
| `GAIN` | `64` | Manual sensor gain, `0`–`128`. Higher = brighter but noisier |
| `POWER_LINE_FREQUENCY` | `3` | `1` = 50 Hz, `2` = 60 Hz, `3` = auto, `0` = off. Set to your mains frequency if you see horizontal bands |
| `PREVIEW_WIDTH`, `PREVIEW_FPS`, `PREVIEW_QUALITY` | `480`, `10`, `65` | Size, rate and JPEG quality of the phone preview (does not affect saved files) |
| `STATS_PERIOD` | `5` | How often (seconds) to print recording statistics |
| `PORT` | `5000` | Web server port |

### Getting sharp images

For a dataset, motion blur matters more than resolution. The shorter the exposure, the
less a moving object is smeared, but the darker the image. The app starts in manual
mode with 15.6 ms (`EXPOSURE = 156`, the camera default); `40` (4 ms) gives about
4× less blur but needs good light.

If the image is too dark:

1. switch the **AE** button to **AUTO**: the cameras brighten the image themselves, at
   the cost of more blur in dim light (the frame rate stays at 30 fps),
2. add light to the scene (best: bright image with a short exposure and no extra noise),
3. in manual mode, raise `GAIN` up to `128` (brighter but noisier) or `EXPOSURE`
   (brighter but more blur).

Also move the cameras slowly: the D435 colour sensor uses a rolling shutter, so fast
motion also skews the image. The colour lens has fixed focus, so objects closer than
roughly 30–50 cm look soft.

## Recording statistics

While recording, the console prints a line per camera every `STATS_PERIOD` seconds:

```
[135122077797] camera delivered 30.0 fps (lost 0), processing 3 ms/frame, written 30.0 fps
```

- **camera delivered**: frames that reached the app
- **lost**: frames that never arrived (USB bandwidth problem, or the app too slow)
- **written**: frames encoded into the video

When recording stops, the video's frame rate is set to the rate actually achieved, so
playback always matches real time.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for pyrealsense2` | Your Python is too new or 32-bit. Use 64-bit Python 3.9–3.14 (see *Installation*) |
| `No RealSense cameras found` | Check the cables, close RealSense Viewer, try another port |
| `[serial] failed to start` | Usually USB bandwidth: move that camera to its own USB 3 port, not through a hub |
| Lines with `lost` above 0 | Frames are being dropped on USB: change port or cable, or lower `COLOR_RES` |
| `delivered 30 fps` but `written` well below 30 | The laptop can't encode fast enough. Close the app's page in the laptop's browser (use the phone), close other heavy programs. Running on battery is fine (tested: ~29 fps). If it still isn't enough, set `COLOR_RES = (1280, 720)` |
| Phone can't open the page | Same network? Allow Python in Windows Firewall (private networks). Try each address the app prints |
| Image too dark | Switch the **AE** button to **AUTO**, or add light; see *Getting sharp images* |
| Horizontal bands or flicker | Set `POWER_LINE_FREQUENCY` to `1` (50 Hz) or `2` (60 Hz) |
| Timer frozen on the phone | The screen locked or the tab went to the background; reload the page |
| Video won't play in the phone browser | Videos use the MPEG-4 (`mp4v`) codec, which some mobile browsers can't play. Copy the file to the laptop and open it in VLC or any desktop player |
