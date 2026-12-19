#!/usr/bin/env python3
"""Squirrel camera for a Raspberry Pi: spot an animal, take a burst of photos, send them to the desktop.

The Pi detects ANY ANIMAL with a small YOLO model (default: Open Images V7, which has classes such as Animal,
Mammal, Squirrel, Cat, Dog, Rabbit, Raccoon). It does not try to tell squirrels from other animals. The
desktop (GPU) throws away everything that is not a squirrel and tells the squirrels apart. See PI_SETUP.md.

Cheap movement detection only WAKES the detector (so the Pi is not running a neural network all day and
getting hot). Movement alone never takes a photo: an animal must be detected, confirmed on consecutive checks.

Other protections: only the area you choose (--roi) is watched, the "empty scene" adapts to light changes,
cooldown after each burst, a cap on bursts per hour, and every decision is logged so you can tune it.

Run:
  python3 squirrel_motion.py --snapshot            # save one picture with the watched area drawn on it
  python3 squirrel_motion.py --verbose --debug     # run (needs SQUIRREL_DEST, see PI_SETUP.md)
  python3 squirrel_motion.py --no-detect           # old behaviour: movement alone triggers (not recommended)
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------- motion detection
class Motion:
    """Feed it grey frames; it says when a squirrel-sized blob has moved for long enough."""

    def __init__(self, roi=(0.0, 0.0, 1.0, 1.0), alpha=0.02, pix_thresh=25, min_area=0.01,
                 max_area=0.6, persist=4, max_streak=600, reseed_shift=30):
        self.roi, self.alpha, self.pix_thresh = roi, alpha, pix_thresh
        self.min_area, self.max_area, self.persist = min_area, max_area, persist
        self.max_streak, self.reseed_shift = max_streak, reseed_shift
        self.bg = None
        self.streak = 0
        self.mask = None

    def _roi_mask(self, shape):
        h, w = shape
        x1, y1, x2, y2 = self.roi
        m = np.zeros(shape, np.uint8)
        m[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 255
        return m

    def update(self, gray):
        """Return a dict describing this frame. 'trigger' is True exactly once per movement event."""
        g = cv2.GaussianBlur(gray, (9, 9), 0).astype(np.float32)
        if self.mask is None or self.mask.shape != g.shape:
            self.mask = self._roi_mask(g.shape)
        roi = self.mask > 0
        roi_px = int(roi.sum())
        if roi_px == 0:
            raise ValueError("The watched area (--roi) is empty.")
        if self.bg is None:
            self.bg = g.copy()
            return {"state": "warmup", "trigger": False}

        delta = g - self.bg
        shift = float(np.median(delta[roi]))          # whole-picture brighter/darker (cloud, sunset, lights)
        if abs(shift) > self.reseed_shift:            # too abrupt to compensate: learn the new scene
            self.bg, self.streak = g.copy(), 0
            return {"state": "light_change", "shift": shift, "trigger": False}

        diff = np.abs(delta - shift)
        moving = ((diff > self.pix_thresh) & roi).astype(np.uint8) * 255
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop speckle
        moving = cv2.dilate(moving, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area, box = 0.0, None
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(c)) / roi_px
            box = cv2.boundingRect(c)

        out = {"state": "idle", "shift": round(shift, 1), "area": round(area, 4), "box": box, "trigger": False}
        if area > self.max_area:                       # nearly everything changed: not an animal
            self.bg, self.streak = g.copy(), 0
            out["state"] = "scene_change"
            return out

        if area >= self.min_area:
            self.streak += 1
            out["state"] = "moving"
        else:
            self.streak = 0
        out["streak"] = self.streak
        out["trigger"] = self.streak == self.persist
        # Learn the empty scene, but not where something is moving (so a slow squirrel is not absorbed).
        keep = (moving == 0).astype(np.uint8)
        cv2.accumulateWeighted(g, self.bg, self.alpha, mask=keep)
        if self.streak >= self.max_streak:             # something that never leaves: make it part of the scene
            self.bg, self.streak = g.copy(), 0
        return out


class Limiter:
    """Cooldown after each burst plus a cap on bursts per hour."""

    def __init__(self, cooldown=60.0, per_hour=30, clock=time.monotonic):
        self.cooldown, self.per_hour, self.clock = cooldown, per_hour, clock
        self.last = None
        self.times = []

    def check(self):
        """Return None if a burst is allowed now, otherwise the reason it is not."""
        now = self.clock()
        if self.last is not None and now - self.last < self.cooldown:
            return "cooldown"
        self.times = [t for t in self.times if now - t < 3600]
        if len(self.times) >= self.per_hour:
            return "hourly_cap"
        return None

    def record(self):
        now = self.clock()
        self.last = now
        self.times.append(now)


# ----------------------------------------------------------------------------- animal detection
DEFAULT_CLASSES = ("Squirrel,Animal,Mammal,Cat,Dog,Rabbit,Raccoon,Fox,Mouse,Hamster,Hedgehog,Skunk,Porcupine,"
                   "Otter,Deer")


class AnimalGate:
    """Runs a YOLO model and reports which detections count as 'an animal worth a photo'."""

    def __init__(self, model_path, classes, conf=0.30, see_conf=0.25, imgsz=640, models_dir=None):
        from ultralytics import YOLO
        models_dir = Path(models_dir or Path.home() / "squirrelcam" / "models")
        models_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(models_dir)                           # the weights download and export land here
        stem = Path(model_path).stem
        ncnn = models_dir / f"{stem}_ncnn_model"
        if ncnn.exists():
            self.model = YOLO(str(ncnn), task="detect")
        else:                                          # first run: download, then convert to the fast Pi format
            m = YOLO(model_path)
            try:
                m.export(format="ncnn", imgsz=imgsz)
                self.model = YOLO(str(ncnn), task="detect")
            except Exception as e:  # noqa: BLE001  (slower but works)
                print(f"NCNN export failed ({type(e).__name__}); using the slower PyTorch model.")
                self.model = m
        self.names = {int(k): v for k, v in self.model.names.items()}
        self.wanted = self.resolve(classes, self.names.values())
        self.conf, self.see_conf, self.imgsz = conf, see_conf, imgsz

    @staticmethod
    def resolve(requested, available):
        """Match the requested class names (any capitalisation) to the model's names."""
        have = {a.lower(): a for a in available}
        want = [c.strip().lower() for c in requested.split(",") if c.strip()]
        found = {have[w] for w in want if w in have}
        if not found:
            raise SystemExit("None of the requested classes exist in this model. Requested: "
                             f"{requested}. Some of the model's classes: {sorted(have.values())[:40]} ...")
        return found

    def check(self, bgr):
        """Return [(class name, confidence, (x, y, w, h), is_target)] for everything seen above see_conf."""
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.see_conf, verbose=False)[0]
        out = []
        for b in r.boxes:
            name = self.names[int(b.cls)]
            c = float(b.conf)
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            out.append((name, round(c, 2), (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                        name in self.wanted and c >= self.conf))
        return out


class Watcher:
    """Movement wakes the detector; an animal confirmed on several checks in a row triggers a burst."""

    def __init__(self, motion, gate, awake=10.0, confirm=2, every=0.15, always=False):
        self.motion, self.gate = motion, gate
        self.awake, self.confirm, self.every, self.always = awake, confirm, every, always
        self.awake_until = -1e9
        self.last_check = -1e9
        self.hits = 0

    def step(self, gray, get_bgr, now):
        """One frame in. Returns {'trigger': bool, 'seen': [...], 'hit': (...)|None, 'motion': {...}}."""
        m = self.motion.update(gray)
        res = {"trigger": False, "seen": [], "hit": None, "motion": m, "checked": False}
        if m.get("state") == "moving":
            self.awake_until = now + self.awake
        if not self.always and now > self.awake_until:
            self.hits = 0
            return res
        if now - self.last_check < self.every:
            return res
        self.last_check = now
        seen = self.gate.check(get_bgr())
        res["seen"], res["checked"] = seen, True
        targets = [d for d in seen if d[3]]
        if targets:
            self.hits += 1
            res["hit"] = max(targets, key=lambda d: d[1])
            res["trigger"] = self.hits == self.confirm
        else:
            self.hits = 0
        return res


# ----------------------------------------------------------------------------- sending to the desktop
def pending(outbox):
    return sorted(p for p in Path(outbox).glob("*.jpg"))


def trim_outbox(outbox, keep):
    """If the desktop is unreachable for a long time, drop the oldest photos instead of filling the SD card."""
    files = pending(outbox)
    for p in files[:-keep] if len(files) > keep else []:
        p.unlink(missing_ok=True)


def rsync_cmd(outbox, dest):
    return ["rsync", "-a", "--partial", "--remove-source-files", "--include=*.jpg", "--exclude=*",
            "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15",
            str(outbox).rstrip("/") + "/", dest]


def sender(outbox, dest, log, keep=3000, every=20, run=subprocess.run, stop=None):
    fails = 0
    while not (stop and stop.is_set()):
        if pending(outbox):
            try:
                r = run(rsync_cmd(outbox, dest), capture_output=True, text=True, timeout=600)
                if r.returncode == 0:
                    fails = 0
                else:
                    fails += 1
                    log({"event": "send_failed", "code": r.returncode, "stderr": (r.stderr or "")[-300:]})
            except Exception as e:  # noqa: BLE001  (a network problem must never stop the camera)
                fails += 1
                log({"event": "send_failed", "error": type(e).__name__})
            trim_outbox(outbox, keep)
        if stop is None:
            time.sleep(min(every * (1 + fails), 300))
        else:
            stop.wait(min(every * (1 + fails), 300))


# ----------------------------------------------------------------------------- camera
def parse_roi(text):
    try:
        x1, y1, x2, y2 = [float(v) for v in text.split(",")]
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    except Exception:  # noqa: BLE001
        sys.exit("--roi must look like 0.2,0.3,0.8,0.9 (left,top,right,bottom as fractions of the picture)")
    return (x1, y1, x2, y2)


def open_camera(still, motion_size, fps):
    from picamera2 import Picamera2
    cam = Picamera2()
    cfg = cam.create_video_configuration(
        main={"size": still, "format": "RGB888"},
        lores={"size": motion_size, "format": "YUV420"},
        controls={"FrameRate": fps}, buffer_count=4)
    cam.configure(cfg)
    cam.start()
    time.sleep(2)  # let auto-exposure settle
    return cam


def grey_frame(cam, size):
    yuv = cam.capture_array("lores")
    return yuv[:size[1], :size[0]].copy()          # the Y (brightness) plane of YUV420


def bgr_frame(cam, size):
    yuv = cam.capture_array("lores")
    return cv2.cvtColor(yuv[:size[1] * 3 // 2, :size[0]].copy(), cv2.COLOR_YUV2BGR_I420)


def take_snapshot(args):
    cam = open_camera(args.still_size, args.motion_size, args.fps)
    frame = cam.capture_array("main")              # BGR order, which is what OpenCV wants
    cam.stop()
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = args.roi
    cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 0), max(3, w // 400))
    out = Path(args.base) / "snapshot.jpg"
    cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"Saved {out}  (the green box is the watched area; focus and framing check)")


def run(args):
    base = Path(args.base)
    outbox, debug = base / "outbox", base / "debug"
    for d in (outbox, base / "log"):
        d.mkdir(parents=True, exist_ok=True)
    if args.debug:
        debug.mkdir(exist_ok=True)
    logfile = base / "log" / "triggers.jsonl"
    lock = threading.Lock()

    def log(rec):
        rec = {"time": datetime.now().isoformat(timespec="seconds"), **rec}
        with lock, open(logfile, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if args.verbose:
            print(rec, flush=True)

    if args.dest:
        threading.Thread(target=sender, args=(outbox, args.dest, log, args.keep), daemon=True).start()
    else:
        print("SQUIRREL_DEST is not set: photos stay in", outbox)

    gate = None
    if not args.no_detect:
        try:
            gate = AnimalGate(args.model, args.classes, args.conf, imgsz=args.imgsz,
                              models_dir=base / "models")
        except ImportError:
            sys.exit("The animal detector needs ultralytics: ~/squirrelcam/venv/bin/pip install ultralytics ncnn "
                     "(install.sh does this), or use --no-detect.")
        print("Detecting:", ", ".join(sorted(gate.wanted)))
    cam = open_camera(args.still_size, args.motion_size, args.fps)
    if gate:   # movement only wakes the detector, so it can be sensitive
        motion = Motion(args.roi, min_area=args.wake_area, persist=1, pix_thresh=args.pix_thresh)
        watcher = Watcher(motion, gate, awake=args.awake, confirm=args.confirm, always=args.always_detect)
    else:
        motion = Motion(args.roi, min_area=args.min_area, persist=args.persist, pix_thresh=args.pix_thresh)
        watcher = None
    lim = Limiter(args.cooldown, args.per_hour)
    log({"event": "start", "roi": args.roi, "model": None if args.no_detect else args.model,
         "classes": sorted(gate.wanted) if gate else None, "still": args.still_size, "burst": args.burst})
    last_seen_log = 0.0
    try:
        while True:
            gray = grey_frame(cam, args.motion_size)
            if watcher:
                r = watcher.step(gray, lambda: bgr_frame(cam, args.motion_size), time.monotonic())
                now = time.monotonic()
                others = [d for d in r["seen"] if not d[3]]
                if others and now - last_seen_log > 10:   # what else does the model see? (for tuning)
                    last_seen_log = now
                    log({"event": "seen_not_used", "detections": [[d[0], d[1]] for d in others][:6]})
                trig, box = r["trigger"], (r["hit"][2] if r["hit"] else None)
                info = {"animal": r["hit"][0] if r["hit"] else None, "conf": r["hit"][1] if r["hit"] else None}
            else:
                r = motion.update(gray)
                trig, box = r["trigger"], r.get("box")
                info = {"area": r.get("area")}
            if not trig:
                continue
            why = lim.check()
            if why:
                log({"event": "suppressed", "reason": why, **info, "box": box})
                continue
            lim.record()
            stamp, names = datetime.now().strftime("%Y%m%d_%H%M%S"), []
            for i in range(args.burst):
                tmp = outbox / f"{stamp}_{i}.part"
                cam.capture_file(str(tmp), format="jpeg")
                final = tmp.with_suffix(".jpg")
                tmp.rename(final)                  # only finished files can be picked up by the sender
                names.append(final.name)
                time.sleep(args.burst_gap)
            if args.debug and box:
                img = bgr_frame(cam, args.motion_size) if watcher else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                x, y, w, h = box
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.imwrite(str(debug / f"{stamp}.jpg"), img)
            log({"event": "burst", **info, "box": box, "files": names})
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()


def size(text):
    w, h = text.lower().split("x")
    return (int(w), int(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_base = os.environ.get("SQUIRREL_BASE", str(Path(__file__).resolve().parent))
    ap.add_argument("--base", default=_default_base)
    ap.add_argument("--dest", default=os.environ.get("SQUIRREL_DEST", ""),
                    help="rsync destination, e.g. user@desktop.local:/path/to/photos/incoming/")
    ap.add_argument("--roi", type=parse_roi, default=parse_roi(os.environ.get("SQUIRREL_ROI", "0,0,1,1")),
                    help="watched area as left,top,right,bottom fractions (default: whole picture)")
    ap.add_argument("--no-detect", action="store_true",
                    help="skip the animal detector: movement alone triggers (not recommended)")
    ap.add_argument("--model", default=os.environ.get("SQUIRREL_MODEL", "yolov8n-oiv7.pt"),
                    help="YOLO weights (default: Open Images V7 nano; or yolov8n.pt for COCO)")
    ap.add_argument("--classes", default=os.environ.get("SQUIRREL_CLASSES", DEFAULT_CLASSES),
                    help="comma-separated class names that count as an animal worth a photo")
    ap.add_argument("--conf", type=float, default=float(os.environ.get("SQUIRREL_CONF", 0.30)),
                    help="detector confidence needed (default 0.30)")
    ap.add_argument("--confirm", type=int, default=2, help="detections in a row before taking photos (default 2)")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size")
    ap.add_argument("--wake-area", type=float, default=0.003,
                    help="how much movement wakes the detector, as a fraction of the watched area")
    ap.add_argument("--awake", type=float, default=10, help="seconds the detector keeps running after movement")
    ap.add_argument("--always-detect", action="store_true", help="run the detector all the time (hot, slow)")
    ap.add_argument("--min-area", type=float, default=float(os.environ.get("SQUIRREL_MIN_AREA", 0.01)),
                    help="(--no-detect only) smallest moving blob, fraction of the watched area")
    ap.add_argument("--persist", type=int, default=int(os.environ.get("SQUIRREL_PERSIST", 4)),
                    help="how many consecutive checks it must keep moving (default 4, about 1 second)")
    ap.add_argument("--pix-thresh", type=int, default=25, help="how different a pixel must be (0-255)")
    ap.add_argument("--cooldown", type=float, default=60, help="seconds to wait after a burst")
    ap.add_argument("--per-hour", type=int, default=30, help="most bursts in one hour")
    ap.add_argument("--burst", type=int, default=3, help="photos per burst")
    ap.add_argument("--burst-gap", type=float, default=0.4, help="seconds between burst photos")
    ap.add_argument("--still-size", type=size, default=size(os.environ.get("SQUIRREL_STILL", "2028x1520")))
    ap.add_argument("--motion-size", type=size, default=(640, 480))
    ap.add_argument("--fps", type=int, default=5, help="how often the picture is checked for movement")
    ap.add_argument("--keep", type=int, default=3000, help="most unsent photos kept if the desktop is offline")
    ap.add_argument("--debug", action="store_true", help="also save a small picture of what triggered")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--snapshot", action="store_true", help="save one picture with the watched area drawn, then exit")
    args = ap.parse_args()
    Path(args.base).mkdir(parents=True, exist_ok=True)
    take_snapshot(args) if args.snapshot else run(args)


if __name__ == "__main__":
    main()
