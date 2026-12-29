"""CPU tests with analytic pinhole images. These are not simulator trials."""
import io
import json
import unittest

import numpy as np

if __package__:
    from .vision import _pose, replay
else:
    from vision import _pose, replay


def scene(view="overhead", xy=(0.608, -0.013), yaw=0.0):
    """Intersect pixels with a horizontal target plane. No renderer required."""
    c, s = np.cos(yaw), np.sin(yaw)
    hand_rot = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
    eye, rotation = _pose(view, np.array([0.6, -0.002, 0.119]), hand_rot)
    focal = 640 * (24 if view == "overhead" else 16) / 20.955
    K = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1]])
    v, u = np.indices((480, 640))
    rays = np.stack([(u + 0.5 - 320) / focal, (v + 0.5 - 240) / focal, np.ones_like(v)], axis=-1)
    direction = rays @ rotation.T
    depth = (0.0757 - eye[2]) / direction[..., 2]
    world = eye + depth[..., None] * direction
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    for channel, offset in enumerate((-0.035, 0.035)):
        mask = (abs(world[..., 0] - xy[0]) <= 0.006) & (abs(world[..., 1] - xy[1] - offset) <= 0.006)
        rgb[mask, channel] = 200
    return dict(rgb=rgb, depth_m=depth.astype(np.float32), K=K, origin_m=eye, rotation=rotation,
                hidden_rgb=np.zeros_like(rgb), requested_origin_m=eye.copy(), requested_rotation=rotation.copy())


class VisionTests(unittest.TestCase):
    def test_calibrated_views_and_replay(self):
        for view, yaw in (("overhead", 0), ("wrist", 0.37), ("wrist", -0.52)):
            with self.subTest(view=view, yaw=yaw):
                fixture = scene(view=view, yaw=yaw)
                buf = io.BytesIO()
                np.savez_compressed(buf, **fixture)
                buf.seek(0)
                with np.load(buf, allow_pickle=False) as saved:
                    result = replay(**saved)
                self.assertIsNone(result["reason"])
                json.dumps(result, allow_nan=False)
                np.testing.assert_allclose(result["xy_m"], [0.608, -0.013], atol=0.0005, rtol=0)

    def test_no_prior_fallback(self):
        fixture = scene(xy=(0.558, 0.036))
        np.testing.assert_allclose(replay(**fixture)["xy_m"], [0.558, 0.036], atol=0.0005, rtol=0)
        fixture["rgb"][..., 0] = 0
        self.assertIsNone(replay(**fixture)["xy_m"])
        self.assertEqual(replay(**fixture)["reason"], "marker_missing")

    def test_depth_clipping(self):
        fixture = scene()
        for value in (0, 0.015, 1.5, 1e6, np.nan, np.inf):
            fixture["depth_m"][:] = value
            self.assertEqual(replay(**fixture)["reason"], "invalid_depth")

    def test_ambiguous_marker_pair(self):
        fixture = scene()
        fixture["rgb"] = fixture["rgb"][..., [1, 0, 2]]
        self.assertEqual(replay(**fixture)["reason"], "marker_pair_mismatch")

    def test_partial_occlusion(self):
        fixture = scene()
        v, u = np.nonzero(fixture["rgb"][..., 0])
        fixture["rgb"][v[u < np.median(u)], u[u < np.median(u)], 0] = 0
        self.assertEqual(replay(**fixture)["reason"], "ambiguous_marker_geometry")

    def test_border_and_calibration(self):
        fixture = scene()
        fixture["rgb"][0, 2, 0] = 220
        self.assertEqual(replay(**fixture)["reason"], "marker_clipped")
        fixture["K"][1, 1] = np.nan
        self.assertEqual(replay(**fixture)["reason"], "invalid_calibration")

    def test_stale_renderer(self):
        fixture = scene()
        fixture["hidden_rgb"] = fixture["rgb"].copy()
        self.assertEqual(replay(**fixture)["reason"], "stale_or_ambiguous_background")
        fixture["requested_origin_m"][0] += 0.001
        self.assertEqual(replay(**fixture)["reason"], "camera_pose_mismatch")


if __name__ == "__main__":
    unittest.main()
