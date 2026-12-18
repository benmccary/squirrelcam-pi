#!/bin/bash
# Installs the squirrel camera on the Raspberry Pi (run ON the Pi, as your normal user, not root).
#   bash install.sh user@desktop.local:/path/to/your/photos/incoming/
# It installs packages, copies the script, and registers a service. It does NOT start the service:
# check the snapshot and the desktop connection first (see PI_SETUP.md).
set -euo pipefail

DEST="${1:-}"
if [ -z "$DEST" ] || [[ "$DEST" != *:* ]]; then
  echo "Usage: bash install.sh user@desktop.local:/path/to/your/photos/incoming/"
  exit 1
fi
[ "$(id -u)" -ne 0 ] || { echo "Run as your normal user, not root (it uses sudo where needed)."; exit 1; }

HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$HOME/squirrelcam"

echo "== Installing packages"
sudo apt-get update
sudo apt-get install -y --no-install-recommends python3-picamera2 python3-opencv python3-numpy python3-venv \
  rsync openssh-client libgl1 libglib2.0-0

echo "== Copying files to $BASE"
mkdir -p "$BASE"
cp "$HERE/squirrel_motion.py" "$BASE/"

echo "== Installing the animal detector (YOLO) in $BASE/venv. This takes several minutes."
# --system-site-packages keeps the camera library (installed by apt) visible inside the venv.
[ -d "$BASE/venv" ] || python3 -m venv --system-site-packages "$BASE/venv"
PIP="$BASE/venv/bin/pip install --retries 10 --timeout 60"
$BASE/venv/bin/pip install --upgrade pip
# CPU-only PyTorch first. A plain "pip install ultralytics" pulls the CUDA build on ARM (over 1 GB of NVIDIA
# libraries the Pi cannot use), and that download often fails.
$PIP --index-url https://download.pytorch.org/whl/cpu torch torchvision
$PIP ultralytics ncnn
if [ ! -f "$BASE/config.env" ]; then
  cat > "$BASE/config.env" <<CONF
# Settings for the squirrel camera. After editing: sudo systemctl restart squirrelcam
# Watched area as left,top,right,bottom fractions of the picture (default: everything).
#SQUIRREL_ROI=0.2,0.3,0.8,0.95
# Animal detector. Default: Open Images V7 nano model (has Squirrel, Animal, Mammal, Cat, Dog, ...).
# For the standard COCO model use  SQUIRREL_MODEL=yolov8n.pt  with  SQUIRREL_CLASSES=cat,dog,bird,bear,teddy bear
#SQUIRREL_MODEL=yolov8n-oiv7.pt
#SQUIRREL_CLASSES=Squirrel,Animal,Mammal,Cat,Dog,Rabbit,Raccoon,Fox,Mouse,Hamster,Hedgehog,Skunk,Porcupine,Otter,Deer
# Add Bird to the classes if you also want bird photos. Raise the confidence if you get too many false alarms.
#SQUIRREL_CONF=0.30
# Photo size. The default is the sensor's fast full-view mode; 4056x3040 gives more detail but is untested here.
#SQUIRREL_STILL=2028x1520
CONF
fi

echo "== Registering the service (not started yet)"
sudo tee /etc/systemd/system/squirrelcam.service >/dev/null <<UNIT
[Unit]
Description=Squirrel camera (animal detection, burst, send to desktop)
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$BASE
Environment=SQUIRREL_DEST=$DEST
EnvironmentFile=-$BASE/config.env
ExecStart=$BASE/venv/bin/python $BASE/squirrel_motion.py --debug
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload

echo "== Checking the connection to the desktop (needs an SSH key, see PI_SETUP.md step 2)"
HOST="${DEST%%:*}"
if ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" true 2>/dev/null; then
  echo "OK: can log in to $HOST without a password."
else
  echo "NOT YET: cannot log in to $HOST without a password. Do step 2 of PI_SETUP.md before starting the service."
fi

echo
echo "Done. Next: python3 $BASE/squirrel_motion.py --snapshot   (then see PI_SETUP.md step 4)"