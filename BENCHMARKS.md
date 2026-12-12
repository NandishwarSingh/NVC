# Benchmarks

## What is measured

How close an NVC file looks to its source, against H.264 and VP9 files of the
same size. That is the question a codec has to answer: at this many bytes, does
it look better than what people already use?

## Results

FourPeople, 12 Dec 2026. VMAF against the source, higher is better.

| Encode | Bytes | VMAF |
|---|---:|---:|
| Source (Xiph's VP9 file) | 8,616,489 | |
| VP9, same size as W1 | 654,680 | 90.92 |
| NVC W1 with Real-ESRGAN | 654,298 | 89.18 |
| H.264, same size as W1 | 674,789 | 89.00 |
| NVC W1 | 654,298 | 77.91 |
| H.264, same size as XC | 113,390 | 64.06 |
| NVC XC with Real-ESRGAN | 103,529 | 59.65 |
| NVC XC | 103,529 | 37.81 |

Raw output: [docs/bench/2026-12-12-fourpeople-m5.csv](docs/bench/2026-12-12-fourpeople-m5.csv).

## Setup

- Clip: [FourPeople_1280x720_60.webm](https://media.xiph.org/video/derf/webm/FourPeople_1280x720_60.webm)
  from Xiph.org's test media, 10 s, 1280x720, 60 fps. A static camera on four
  people talking at a table.
- NVC: this repository's CLI built with Zig 0.15.2 (`-Doptimize=ReleaseSafe`),
  the bundled `ml/exports/nvc-tinysr-v0-xiph-3gb.modl`, profiles W1 and XC with
  their default CRFs.
- Enhancer: realesrgan-ncnn-vulkan v0.2.0, `realesr-animevideov3`, scale picked
  by the decoder.
- H.264 and VP9: FFmpeg 9.0.2, libx264 and libvpx-vp9, two-pass at the bitrate
  that gives the NVC file's size, from the source resampled to the NVC profile's
  frame rate (30 fps for W1, 12 fps for XC).
- VMAF: FFmpeg's libvmaf with its default model. Both sides are resampled to the
  encode's frame rate before comparing, so this scores each frame, not motion.
- Machine: Apple M5, macOS 26.5.2. One run of each; the encoders are
  deterministic.

## Reproduce it

```sh
zig build -Doptimize=ReleaseSafe
tools/bench/compare_same_size.sh FourPeople_1280x720_60.webm
```

About four minutes on the machine above, most of it in Real-ESRGAN. Needs
FFmpeg with libx264, libvpx and libvmaf, and realesrgan-ncnn-vulkan on `PATH`.

## Caveats

- One clip, and an easy one: a fixed camera and little motion.
- The NVC file includes a 156 KB preview track (`PRVW`) for instant playback in
  the browser. The other files have nothing like it, and it is counted.
- VMAF rewards sharpening. Real-ESRGAN raises the score by about 11 points on W1,
  but its model was trained on animation, and faces come out slightly painted.
  Compare the frames in the README as well as the numbers.
- The H.264 file at W1's size came out 3% larger than the NVC file.
- XC keeps 12 of every 60 frames. Scoring at 12 fps leaves that loss out, so XC
  looks better here than it plays.
