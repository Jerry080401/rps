# vgg_imagenet — Pre-trained VGG webcam classifier

Loads a torchvision VGG model with ImageNet-pretrained weights and runs
real-time top-K classification from your webcam. No training, no data
collection — the assignment exercises only the *load → camera → predict →
display → loop* flow.

## Quick start

From the project root:

```bash
# Camera (default)
uv run python workspaces/vgg_imagenet/infer.py

# Single image
uv run python workspaces/vgg_imagenet/infer.py --source path/to/photo.jpg

# Folder of images (any-key advances, q quits)
uv run python workspaces/vgg_imagenet/infer.py --source path/to/folder/
```

First run downloads VGG16 weights (~528 MB) to the torch hub cache; later
runs use the cached file.

In the camera window: `s` saves a screenshot, `q` quits.
In image/folder window: any key advances, `q` quits.

## Options

| Flag | Default | Notes |
|------|---------|-------|
| `--source` | `camera` | `camera`, an image file, or a folder of images |
| `--arch` | `vgg16` | vgg11/13/16/19 (± _bn) |
| `--camera-index` | `0` | webcam index (camera mode only) |
| `--device` | `auto` | `auto` / `cpu` / `cuda` |
| `--top-k` | `3` | predictions to display |
| `--infer-every-n-frames` | `2` | bump up if CPU is slow (camera mode only) |
| `--save-dir` | camera: `outputs/infer_results`; image/folder: off | save destination |
| `--no-record` | off | (camera) disable mp4 recording |
| `--no-window` | off | (image/folder) skip imshow — pure CLI batch mode |

Suggested image source: clone
[`EliSchwartz/imagenet-sample-images`](https://github.com/EliSchwartz/imagenet-sample-images)
— 1 sample per ImageNet class (~75 MB), great for sanity-checking the model.

## What you should see

A window with the live webcam feed. The top-left shows the architecture
and per-call inference time; below that, the top-K ImageNet predictions
with confidence percentages. A yellow square in the centre of the frame
marks the model's view (everything outside is cropped before inference).
Each new prediction also prints to the console. The window records to
`outputs/infer_results/inference_YYYYMMDD_HHMMSS.mp4` (Taiwan time)
unless `--no-record` is passed.

## Tips for the demo video (3 different things correctly detected)

ImageNet has 1000 classes — best results come from **objects ImageNet
actually knows**. Reliable picks:

- `coffee mug`, `cup`, `water bottle`, `wine bottle`
- `mouse`, `computer keyboard`, `cellular telephone`, `laptop`
- `banana`, `orange`, `lemon`, `Granny Smith`
- `book`, `notebook`, `binder`, `ballpoint pen`

Avoid hands, faces, or arbitrary household items not in ImageNet — they
will produce confident-but-wrong labels.

## Files

- `config.py` — `InferConfig` dataclass
- `models.py` — `build_pretrained_vgg(arch)` factory + `VGG_REGISTRY`
- `infer.py` — camera loop, preprocessing, overlay, recording
