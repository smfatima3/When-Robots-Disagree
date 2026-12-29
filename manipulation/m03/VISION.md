# M03 camera measurements

This is a simulation instrument for estimating the center of a marked, fixed socket. It has no object detector or learned visual encoder. The two views are mounted on the same workcell. The wrist and overhead cameras can disagree because of viewpoint, visibility or a controlled observation fault. Keep the injected offsets and reply drops separate from the raw measurements when reporting results.

## What is observed

- Both cameras provide 640 × 480 RGB and axial depth in meters. The clipping range is 15 mm to 1.5 m. The overhead camera is calibrated once to face the nominal work area. The wrist mount moves rigidly with the fingertip frame. Its optical center is 105 mm along local X and −105 mm along local Z.
- Two 12 mm visual tiles flank the socket along environment Y at offsets of ±35 mm. They have no collision or rigid body properties. At reset, the renderer places the tiles using the fixture position. This assumes a calibrated jig with known marker spacing. The marks remain world-aligned even if the circular socket rotates.
- The estimator receives RGB, depth, pinhole intrinsics and camera pose. Red and green pixels are back-projected at pixel centers using optical +Z forward and +Y down. The midpoint of the two measured tiles gives XY in the local environment frame, in meters. There is no ground truth substitution for a missing view.
- The controller must account for the acquisition wait in physics steps. The six render calls inside each capture flush the renderer without advancing physics. A hidden-tile reference checks for stale frames or confusable colors. The marked frame supplies the measurement. Both cameras are registered with the scene, so rendering overhead may include both views. Capture wall time and simulated wait are distinct quantities.
- Each capture writes a new `frames/<tag>_<view>.npz` in the caller's output directory. The archive contains the marked RGB, axial depth, hidden reference RGB, intrinsics, and requested and read-back camera transforms. The receipt includes archive bytes (`bytes`), uncompressed visible RGB-D payload (`rgbd_bytes`), a frame counter and capture wall time before the file write. Neither byte count measures network traffic.

## GPU checks before using the measurements

Run the smoke protocol from the [M03 guide](README.md) with cameras enabled and one CUDA environment. The pinned [Isaac Lab simulation configuration](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sim/simulation_cfg.py#L353-L367) requires Fabric for GPU pose updates. Marker poses use [XformPrimView](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sim/views/xform_prim_view.py) with USD synchronization. The [camera sensor](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sensors/camera/camera.py) reads back the latest pose.

1. Inspect both views at multiple known calibration placements. Check that tiles move with the socket between episodes. Confirm that the wrist view changes with the arm and the overhead camera stays fixed. A frame counter alone cannot establish image freshness.
2. Compare XY errors and missing-view rates for each view on independent calibration data, before applying observation faults. Summarize median and 95th percentile error, invalid-frame counts by reason and ambiguous cases with severe occlusion. Check whether the configured disagreement threshold exceeds typical calibration errors. Freeze any changes before held-out evaluation.
3. Inspect a fresh reply and a matched masked reply. Confirm that both consume the same number of physics steps and that a masked frame cannot change the controller's position estimate.

Missing, clipped, geometrically inconsistent or ambiguous markers yield `xy_m=None` and an explicit reason. A stale background reference or camera pose mismatch also suppresses the estimate. An initialization or readback failure raises an error and should be logged as a technical failure. Stop calibration if every measurement is missing. Keep failed captures and inspect the renderer before running a larger panel.

## CPU replay

From `manipulation/m03`, with NumPy installed, run the analytic checks and inspect a saved capture.

```sh
python -m unittest test_vision
python - /path/to/frames/capture_wrist.npz <<'PY'
import json, sys
import numpy as np
from vision import replay

with np.load(sys.argv[1], allow_pickle=False) as frame:
    print(json.dumps(replay(**frame), indent=2, allow_nan=False))
PY
```

The CPU checks exercise projection, occlusion, clipping, calibration and the stale-frame checks on mathematical fixtures. Real GPU rendering, contact physics and camera calibration still require the simulator. A result on these marked fixtures cannot establish generalization to unmarked parts or real cameras.
