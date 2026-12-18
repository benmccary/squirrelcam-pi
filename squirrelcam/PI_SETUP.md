# Squirrel camera setup (Raspberry Pi 5 + IMX477)

The Pi detects **any animal** with a small YOLO model, takes a burst of photos, and copies them to the desktop.
It never tries to tell squirrels from other animals. The desktop's GPU does that (`ingest` keeps only photos
where it finds a squirrel).

Cheap movement detection only wakes the detector, so the Pi is not running a neural network all day. Movement
alone never takes a photo.

Not yet tested on real hardware. How well the Open Images model finds squirrels in your yard is unknown until you
try it, so expect to tune the classes and confidence in step 6.

## 0. One-time fix: "unable to resolve host"
```bash
getent hosts "$(hostname)" || echo "127.0.1.1 $(hostname)" | sudo tee -a /etc/hosts
```

## 1. Copy the files to the Pi (from the desktop, in the repo folder)
```bash
scp picam/squirrel_motion.py picam/install.sh <user>@<pi-name>.local:~/
```

## 2. Let the Pi copy files to the desktop without a password
On the Pi:
```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519        # skip if the key already exists
ssh-copy-id <user>@<desktop-name>.local                  # asks for the desktop password once
ssh <user>@<desktop-name>.local "mkdir -p <path-to-photos>/incoming"
```

## 3. Install (on the Pi)
```bash
bash install.sh <user>@<desktop-name>.local:<path-to-photos>/incoming/
```
It installs the camera libraries and the YOLO detector (several minutes), copies the script, registers the
service, and tells you whether the desktop login works. It does not start anything yet. The first run of the
script also downloads the detector weights and converts them to the fast NCNN format (needs internet once).

## 4. Check framing and focus
```bash
python3 ~/squirrelcam/squirrel_motion.py --snapshot
```
From the desktop: `scp <user>@<pi-name>.local:squirrelcam/snapshot.jpg .` and open it.
- Is the feeder in focus? The lens is manual, so set focus for the distance a squirrel will stand at.
- The green box is the watched area. Shrink it to the feeder: edit `~/squirrelcam/config.env`
  (`SQUIRREL_ROI=left,top,right,bottom` as fractions, e.g. `0.2,0.3,0.8,0.95`), repeat the snapshot.
  Leave out branches, sky and anything else that moves.

## 5. Try it by hand
```bash
~/squirrelcam/venv/bin/python ~/squirrelcam/squirrel_motion.py --verbose --debug
```
The first start prints `Detecting: Animal, Cat, Dog, ... Squirrel ...` (the classes found in the model). Walk
a pet or hold up a photo of an animal in the watched area. You should see a `burst` line and, a few seconds
later, files arriving in the desktop's `incoming` folder. Stop with Ctrl+C.

## 6. Run it all the time
```bash
sudo systemctl enable --now squirrelcam
journalctl -u squirrelcam -f            # live messages
tail -f ~/squirrelcam/log/triggers.jsonl
```
The log records every burst (which class, how confident), every suppressed trigger, and `seen_not_used`
lines: animals or objects the detector saw that were not on your class list. **Check those first**: if your
squirrels show up there under another name (for example `Bird` or `Toy`), add that name to the classes.
`~/squirrelcam/debug/` holds a small picture of each trigger with the detection box.

| Problem | Change in `config.env` (then `sudo systemctl restart squirrelcam`) |
|---|---|
| Photos of things that are not animals | raise `SQUIRREL_CONF` (0.40, 0.50); remove noisy classes (`Animal` and `Mammal` are the vaguest) |
| Misses squirrels | lower `SQUIRREL_CONF` (0.20); add the class names from the `seen_not_used` log lines; enlarge the ROI |
| Squirrels labelled as something else (Cat, Bird, Toy...) | add that class name, the desktop filters the rest out |
| Pi gets hot or slow | smaller ROI, so the detector wakes less often |
| Photos pile up on the Pi | the desktop is not reachable; `journalctl` shows `send_failed`. Unsent photos wait in `~/squirrelcam/outbox` (the newest 3000 are kept) |

It also caps bursts at 30 per hour with a 60 second cooldown, so a mistake costs you hundreds of photos, not
tens of thousands. Change with `--per-hour` and `--cooldown` in the service file's `ExecStart` line.

## 7. On the desktop: process what arrives
Photos land in `<photos>/incoming`. Run the pipeline on them every 15 minutes:
```bash
crontab -e
# add this line (adjust the folder):
*/15 * * * * cd /path/to/squirrel-net && docker compose run --rm -T squirrelid ingest /photos/incoming >> data/ingest.log 2>&1
```
`ingest` finds squirrels (the GPU makes this a few seconds per photo), crops them, and skips photos with no
squirrel, so photos of cats, birds and other animals are discarded here. Then label in the web UI as before.

## Limits
- No night vision: after dark the picture is too dark. Motion at dusk may produce dark, useless photos.
- Photos are 2028x1520 by default. Faces need to be a few hundred pixels wide to be useful, so frame the camera
  close to where squirrels stand.
- Photo times come from the Pi's clock. Check `timedatectl` says the clock is synchronized.
