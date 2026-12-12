# NVC

An experimental video codec with its own `.nvc` file format: a small VP9 base
stream, a tiny neural upscaler and a few kinds of side data in one file,
written by a Zig CLI and played back in the browser with WebGPU.

| Source, 8.6 MB | NVC W1, 654 KB | NVC W1 with Real-ESRGAN, 654 KB |
| --- | --- | --- |
| ![Crop of the FourPeople source frame: two people at a table with cans and paper cups](docs/images/fourpeople-source.jpg) | ![The same crop decoded from NVC W1: the same scene, visibly softer](docs/images/fourpeople-w1.jpg) | ![The same crop decoded with the Real-ESRGAN enhancer: sharp again, faces slightly painted](docs/images/fourpeople-w1-realesrgan.jpg) |

<p align="center"><i>The same crop of the same frame from the FourPeople test clip (10 s, 1280x720, Xiph.org). Both NVC files are 13 times smaller than the source; <a href="BENCHMARKS.md">sizes and scores</a>.</i></p>

Status: alpha. On that clip, at the same file size, W1 with its enhancer scores
about the same as H.264 and a little under plain VP9. It is not a better codec
yet. What works is the whole path: container, encoder, decoder, browser player
and model training, so neural reconstruction can be tried end to end.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/same-size-vmaf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/same-size-vmaf-light.svg">
    <img alt="Bar chart: VMAF at about 654 KB on FourPeople, VP9 90.9, NVC W1 with Real-ESRGAN 89.2, H.264 89.0, NVC W1 77.9" src="docs/images/same-size-vmaf-light.svg">
  </picture>
</p>

<p align="center"><i>VMAF against the source at the same file size (about 654 KB), FourPeople, Apple M5, 12 Dec 2026. W1 is NVC W1; ESRGAN is its Real-ESRGAN enhancer. Higher is better. <a href="BENCHMARKS.md">Method and all numbers</a>.</i></p>

- The enhancer is worth about 11 VMAF points on W1 (77.9 to 89.2).
- A quarter of the W1 file (156 KB) is the preview track the browser plays at
  once; the VP9 base inside it is 468 KB. The comparison counts the whole file.
- XC is 104 KB, 83 times smaller than the source. With the enhancer it scores
  59.7, under H.264 at the same size (64.1), and faces smear:
  [see the crop](docs/images/fourpeople-xc-realesrgan.jpg).
- VMAF rewards sharpening, and Real-ESRGAN's model was trained on animation,
  so faces come out slightly painted. Look at the frames, not only the score.

## Try it

Needs Zig 0.15.2, FFmpeg with libvpx, and Python 3. The enhancer needs
[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases)
on `PATH`; the benchmark needs FFmpeg with libvmaf.

```sh
zig build -Doptimize=ReleaseSafe
zig build test

./zig-out/bin/nvc encode input.mp4 out.nvc --profile w1 --model ml/exports/nvc-tinysr-v0-xiph-3gb.modl
./zig-out/bin/nvc decode out.nvc plain.mp4
./zig-out/bin/nvc decode out.nvc sharp.mp4 --enhancer realesrgan
./zig-out/bin/nvc info out.nvc
```

`nvc encode` takes the whole video unless you pass `--frames N`. `nvc inspect`
lists every chunk. [HOW_TO_SETUP_FROM_SCRATCH.md](HOW_TO_SETUP_FROM_SCRATCH.md)
walks through a fresh Mac step by step.

## Profiles

| | W1 | XC |
|---|---|---|
| Base stream | half resolution, up to 30 fps | quarter resolution, up to 12 fps |
| VP9 CRF | 36 | 44 |
| FourPeople file | 654 KB | 104 KB |
| For | playback in the browser | the smallest files, with more loss |

XC decodes at 12 fps; `--interpolate-rife` brings it back to the source frame
rate with [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan/releases).

## How a file is made

```mermaid
flowchart LR
  src[source video] --> down[downscale and drop frames]
  down --> vp9[VP9 base stream]
  src --> side[colour, grain and luma corrections]
  vp9 --> nvc[(.nvc)]
  side --> nvc
  model[TinySR model] --> nvc
  nvc --> dec[decode base]
  dec --> up[upscale: TinySR or Real-ESRGAN]
  up --> out[MP4 or canvas]
```

A `.nvc` file is a list of chunks, each with a CRC32. The FourPeople W1 file
has 13: `BASE` (the VP9 stream, 468 KB), `PRVW` (a small preview track the
browser can play at once, 156 KB), `MODL` (the TinySR weights, 19 KB), and small
`HEAD`, `FEAT` (per-tile luma corrections), `COLR` (colour tuning), `GRAN`
(grain to add back), `MOTN`, `SEEK` and `META` chunks. `nvc inspect` lists them;
[spec/nvc-v0.md](spec/nvc-v0.md) has the format.

The base stream used to be NVC's own codec. Five versions of it (`BAS0` to
`BAS5`) went from run-length coding to motion compensation and Huffman coding,
and then plain VP9 made the W1 base stream 9 times smaller than `BAS5`
(1.59 MB to 174 KB, [STATS.md](STATS.md)). New files are VP9 (`BAS6`);
the old ones still decode.

## NVC Studio

A web app that encodes and decodes through the CLI and plays `.nvc` files in the
browser: VP9 through WebCodecs, then TinySR on WebGPU (with a CPU fallback),
feature corrections, colour and grain.

```sh
cd web
bun install
bun run dev
```

## Training the upscaler

`ml/train_tinysr.py` trains NVC-TinySR, a small x2 super-resolution CNN, and
writes it as a `MOD0` file the encoder embeds. The bundled
`nvc-tinysr-v0-xiph-3gb.modl` was trained on about 3 GB of Xiph test clips:

```sh
python3 ml/download_xiph_corpus.py --preset xiph-3gb --out datasets/xiph-3gb-temp
python3 ml/train_tinysr.py --train --source-dir datasets/xiph-3gb-temp --frames-per-video 180 \
  --epochs 20 --train-width 384 --train-height 216 --batch-size 8 --device mps \
  --export ml/exports/nvc-tinysr-v0-xiph-3gb.modl
```

Without PyTorch, `python3 ml/train_tinysr.py --export <path>` writes fixed
bootstrap weights so the rest of the pipeline still runs.

## Repository

```text
core/         the codec and CLI (Zig)
web/          NVC Studio and the browser player (Bun, TypeScript, WebGPU)
ml/           model training, export and benchmarks (Python)
spec/         the file format
tools/bench/  benchmark scripts
```

## Common problems

- `ffmpeg` not found, or no libvpx: install FFmpeg (`brew install ffmpeg`).
- WebGPU unavailable: use a current Chrome or Edge; the player falls back to the CPU.
- Unsupported `.nvc` version, a damaged file (`CrcMismatch`) or a model
  mismatch: re-encode with the current CLI.
