#!/usr/bin/env bash
# Record the Chrome window that shows the Cyberwave environment page (X11) while the
# bridge drives the Cyberwave simulation. Usage:
#   scripts/record_cyberwave_run.sh <checkpoint> <out.mp4> [bridge args...]
# The page must be open in Simulate mode. Only the 3D viewport is kept (crop below is
# for a 1854x1048 Chrome window with the bottom panel open).
set -u
CKPT=$1; OUT=$2; shift 2
ID=$(xwininfo -root -tree | grep -i "Cyberwave" | grep -i chrome | head -1 | awk '{print $1}')
[ -z "$ID" ] && { echo "no Chrome window with a Cyberwave page"; exit 1; }
ffmpeg -loglevel error -y -f x11grab -framerate 30 -window_id "$ID" -i :0 \
  -vf "crop=1544:582:310:245" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$OUT" &
FF=$!
date +"recording started %H:%M:%S"
.venv/bin/python scripts/drive_cyberwave_sim.py "$CKPT" "$@"
sleep 2
kill -INT $FF; wait $FF 2>/dev/null
date +"recording stopped %H:%M:%S"
