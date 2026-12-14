# Lane perception and evaluation in CARLA

Classical and CLRNet lane detection, steering control and a waypoint-based evaluation covering 9,770 logged observations.

[Technical report and validation](RESULTS.md) · [Engineering portfolio](https://github.com/adityamourya6)

## First check

Run from the repository root in a fresh Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python check.py
```

## Simulator workflow

1. Use a CARLA 0.9.15 client matching your server and Python version. Install the base requirements plus `pygame pandas matplotlib scipy pyttsx3 pillow`. Start a local simulator on port 2000 in a dedicated session.
2. Run `python carla_spawn.py`, then `python carla_main.py` in a second terminal. Start with the classical detector. Use **D** for debug views, **R** to reload the hood ROI, **P** for statistics and **Q** to exit.
3. Inspect the [geometry conversion](modules/geometry.py) and [controller](modules/adaptive_controller.py) before interpreting sign or scale. The optional [driver monitoring modules](https://github.com/adityamourya6/dms_workspace_face_mesh) are discovered in a sibling checkout or via `DMS_WORKSPACE`. The standalone lane workflow needs no driver data.

## Repeating the neural experiment

Use a separate environment with PyTorch, a compatible MMCV 1.x with `Config`, and the dependencies for [CLRNet](https://github.com/Turoad/CLRNet/tree/7269e9d1c1c650343b6c7febb8e764be538b1aed). Place its checkout at `CLRNet/` and the CULane ResNet-18 checkpoint at `weights/culane_r18.pth`. The local research tree used a modified CLRNet with confidence threshold 0.2, NMS overlap 35, compatibility edits and extra score outputs. The [adapter](modules/clrnet_torch.py) provides Python lane suppression in memory. Upstream alone may give different results.

Run `python test_clrnet_carla.py` in a dedicated simulator instance. It manages the scene and autopilot. Then run `python summarize.py reports` to print the table. The summarizer uses only the Python standard library. The external model and simulator were unavailable for an end-to-end rerun.
