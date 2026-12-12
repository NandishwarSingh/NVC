#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: tools/bench/compare_same_size.sh <source-video> [out-dir]" >&2
  exit 2
fi

SRC=$1
OUT=${2:-.nvc-bench/same-size}
NVC=./zig-out/bin/nvc
MODEL=ml/exports/nvc-tinysr-v0-xiph-3gb.modl
mkdir -p "$OUT"

bytes() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1"; }

vmaf() {
  ffmpeg -v error -i "$1" -i "$SRC" -lavfi \
    "[0:v]setpts=PTS-STARTPTS,fps=$2,format=yuv420p[d];[1:v]setpts=PTS-STARTPTS,fps=$2,format=yuv420p[r];[d][r]libvmaf=n_threads=8:log_fmt=json:log_path=$OUT/vmaf.json" \
    -f null -
  python3 -c "import json,sys;print(round(json.load(open(sys.argv[1]))['pooled_metrics']['vmaf']['mean'],2))" "$OUT/vmaf.json"
}

same_size() {
  local codec=$1 kbps=$2 fps=$3 out=$4
  ffmpeg -v error -y -i "$SRC" -vf fps="$fps" -c:v "$codec" -b:v "${kbps}k" -pass 1 -passlogfile "$OUT/pass" -an -f null -
  ffmpeg -v error -y -i "$SRC" -vf fps="$fps" -c:v "$codec" -b:v "${kbps}k" -pass 2 -passlogfile "$OUT/pass" -an "$out"
}

DURATION_MS=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC" | awk '{printf "%d", $1 * 1000}')

for p in w1 xc; do
  "$NVC" encode "$SRC" "$OUT/$p.nvc" --profile "$p" --model "$MODEL" >/dev/null
  "$NVC" decode "$OUT/$p.nvc" "$OUT/$p.mp4" --enhancer none >/dev/null
  "$NVC" decode "$OUT/$p.nvc" "$OUT/$p-realesrgan.mp4" --enhancer realesrgan >/dev/null
done

W1=$(bytes "$OUT/w1.nvc")
XC=$(bytes "$OUT/xc.nvc")
same_size libx264 $((W1 * 8 / DURATION_MS)) 30 "$OUT/h264-w1.mp4"
same_size libvpx-vp9 $((W1 * 8 / DURATION_MS)) 30 "$OUT/vp9-w1.webm"
same_size libx264 $((XC * 8 / DURATION_MS)) 12 "$OUT/h264-xc.mp4"

echo "name,bytes,vmaf"
echo "source,$(bytes "$SRC"),"
echo "NVC W1,$W1,$(vmaf "$OUT/w1.mp4" 30)"
echo "NVC W1 + Real-ESRGAN,$W1,$(vmaf "$OUT/w1-realesrgan.mp4" 30)"
echo "H.264,$(bytes "$OUT/h264-w1.mp4"),$(vmaf "$OUT/h264-w1.mp4" 30)"
echo "VP9,$(bytes "$OUT/vp9-w1.webm"),$(vmaf "$OUT/vp9-w1.webm" 30)"
echo "NVC XC,$XC,$(vmaf "$OUT/xc.mp4" 12)"
echo "NVC XC + Real-ESRGAN,$XC,$(vmaf "$OUT/xc-realesrgan.mp4" 12)"
echo "H.264 at XC size,$(bytes "$OUT/h264-xc.mp4"),$(vmaf "$OUT/h264-xc.mp4" 12)"
