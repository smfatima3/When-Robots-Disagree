"""RGB-D fiducial measurements for the single-environment FORGE evaluation.

The estimator can be replayed on CPU. Only VisionRig interacts with Isaac Lab.
"""
from pathlib import Path
import re
import time

import numpy as np


CLIP_M = (0.015, 1.5)
HALF_SPAN_M = 0.035
EDGE_M = 0.012


def _masks(rgb):
    r, g, b = np.moveaxis(rgb[..., :3].astype(np.float32), -1, 0)
    return ((r > 100) & (r > 1.7 * np.maximum(g, b) + 8),
            (g > 100) & (g > 1.7 * np.maximum(r, b) + 8))


def estimate(rgb, depth_m, K, origin_m, rotation):
    """Return an environment-local XY measurement or abstain with a reason.

    Input is uint8 RGB, axial depth, pinhole intrinsics, camera origin and
    the rotation from ROS optical coordinates to the environment frame.
    """
    K, origin_m, rotation = (np.asarray(x, dtype=np.float64) for x in (K, origin_m, rotation))
    result = {"xy_m": None, "reason": None, "markers": []}

    def reject(reason):
        result["reason"] = reason
        return result

    if (rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.dtype != np.uint8 or
            depth_m.ndim != 2 or depth_m.shape != rgb.shape[:2]):
        raise ValueError("Expected uint8 RGB and aligned H x W axial depth")
    if (K.shape != (3, 3) or origin_m.shape != (3,) or rotation.shape != (3, 3)
            or not all(np.isfinite(x).all() for x in (K, origin_m, rotation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or np.linalg.det(rotation) <= 0 or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0):
        return reject("invalid_calibration")
    centers = []
    for name, mask in zip(("red", "green"), _masks(rgb)):
        v, u = np.nonzero(mask)
        diagnostic = {"color": name, "pixels": int(len(u))}
        result["markers"].append(diagnostic)
        if len(u) < 12:
            return reject("marker_missing")
        if (not u.min() or not v.min() or u.max() >= mask.shape[1] - 1 or v.max() >= mask.shape[0] - 1):
            return reject("marker_clipped")
        z = depth_m[v, u]
        valid = np.isfinite(z) & (z > CLIP_M[0]) & (z < CLIP_M[1])
        if valid.mean() < 0.9:
            return reject("invalid_depth")
        z = z[valid]
        # Axial depth belongs to the pixel center. It is not the length of a ray.
        rays = np.stack(((u[valid] + 0.5 - K[0, 2]) / K[0, 0],
                         (v[valid] + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(z)), axis=1)
        xyz = (rays * z[:, None]) @ rotation.T + origin_m
        lo, hi = np.quantile(xyz, [0.04, 0.96], axis=0)
        center = (lo + hi) / 2
        span = hi - lo
        # Projected area of a small horizontal square in an oblique view.
        z_cam = np.median(z)
        expected = EDGE_M**2 * K[0, 0] * K[1, 1] * abs(center[2] - origin_m[2]) / z_cam**3
        diagnostic.update(center_m=center.tolist(), span_m=span.tolist())
        if (not 0.65 * expected <= len(z) <= 1.45 * expected or
                np.any(span[:2] < EDGE_M * 0.72) or np.any(span[:2] > EDGE_M * 1.15)
                or span[2] > 0.0015):
            return reject("ambiguous_marker_geometry")
        centers.append(center)
    if np.linalg.norm(centers[1] - centers[0] - [0, 2 * HALF_SPAN_M, 0]) > 0.0018:
        return reject("marker_pair_mismatch")
    result["xy_m"] = ((centers[0] + centers[1]) / 2)[:2].tolist()
    return result


def _pose(view, ee_m=None, ee_rot=None):
    """Rigid camera mount in the environment frame, without a target position input."""
    if view == "overhead":
        eye = np.array([0.89, 0, 0.42])
        forward, up = np.array([0.60, 0, 0.075]) - eye, np.array([0, 0, 1.0])
    elif view == "wrist":
        offset = np.array([0.105, 0, -0.105])
        eye = ee_m + ee_rot @ offset
        forward, up = ee_rot @ (np.array([0, 0, 0.031]) - offset), -ee_rot[:, 2]
    else:
        raise ValueError(f"Unknown view {view}")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return eye, np.column_stack((right, np.cross(forward, right), forward))


def replay(rgb, depth_m, K, origin_m, rotation, hidden_rgb, requested_origin_m, requested_rotation):
    """Repeat a saved measurement including the two renderer consistency checks."""
    if (not np.allclose(origin_m, requested_origin_m, atol=1e-5) or
            not np.allclose(rotation, requested_rotation, atol=1e-4)):
        return {"xy_m": None, "reason": "camera_pose_mismatch", "markers": []}
    if any(mask.sum() >= 12 for mask in _masks(hidden_rgb)):
        return {"xy_m": None, "reason": "stale_or_ambiguous_background", "markers": []}
    return estimate(rgb, depth_m, K, origin_m, rotation)


def _cpu(tensor):
    # Annotator buffers are reused on the next render.
    return tensor.detach().cpu().numpy().copy()


class VisionRig:
    """Create after ForgeEnv._setup_scene and before sim.reset. Call reset per episode."""

    def __init__(self, env):
        import isaaclab.sim as sim
        from isaaclab.sensors import Camera, CameraCfg
        from pxr import Gf, UsdGeom

        if env.num_envs != 1 or not env.cfg.sim.use_fabric or not str(env.device).startswith("cuda"):
            raise ValueError("VisionRig requires one CUDA environment with sim.use_fabric=True")
        self.env = env
        self.ready = False
        self.cameras = {}
        prefix = "/World/envs/env_0"
        for view, focal in (("overhead", 24.0), ("wrist", 16.0)):
            camera = Camera(CameraCfg(
                prim_path=f"{prefix}/M03_{view}", width=640, height=480, update_period=0.0,
                data_types=["rgb", "distance_to_image_plane"], update_latest_camera_pose=True,
                spawn=sim.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955,
                                           clipping_range=CLIP_M)))
            self.cameras[view] = camera
            env.scene.sensors[f"m03_{view}"] = camera

        self.markers = []
        self.mount_paths = []
        for name, color in (("red", (1.0, 0.0, 0.0)), ("green", (0.0, 1.0, 0.0))):
            path = f"{prefix}/M03_{name}"
            mount = UsdGeom.Xform.Define(self.cameras["overhead"].stage, path)
            mount.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
            mount.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0))
            mount.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0))
            material = sim.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color, roughness=1.0)
            tile = sim.CuboidCfg(size=(EDGE_M, EDGE_M, 0.0004), rigid_props=None,
                                 collision_props=None, visual_material=material)
            tile.func(path + "/Tile", tile)
            self.mount_paths.append(path)

    def reset(self):
        import torch
        from isaaclab.sim.views import XformPrimView

        self.ready = False
        if not self.markers:
            # Initialize after physics starts so both Fabric and USD see the same marker transforms.
            self.markers = [XformPrimView(p, device=self.env.device, sync_usd_on_fabric_write=True,
                                         stage=self.cameras["overhead"].stage) for p in self.mount_paths]
        self.origin = _cpu(self.env.scene.env_origins[0])
        # Renderer-only access. Never use this value in the estimator or missing-view fallback.
        socket = self.env.fixed_pos_obs_frame[:1] + self.env.scene.env_origins[:1]
        for mount, side in zip(self.markers, (-1, 1)):
            xyz = socket + socket.new_tensor([[0, side * HALF_SPAN_M, 0.0005]])
            mount.set_world_poses(positions=xyz)
            if not torch.allclose(mount.get_world_poses()[0], xyz, atol=1e-5):
                raise RuntimeError("Marker pose readback mismatch")
        self.ready = True

    def _capture(self, camera):
        for _ in range(3):
            self.env.sim.render()
        camera.update(0.0, force_recompute=True)
        return camera.data

    def read(self, view, directory, tag):
        import torch
        from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

        if not self.ready:
            raise RuntimeError("Call VisionRig.reset after the episode reset")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
            raise ValueError("Use a filename-safe capture tag")
        start = time.perf_counter()
        camera = self.cameras[view]
        if view == "wrist":
            eye, rot = _pose(view, _cpu(self.env.fingertip_midpoint_pos[0]),
                             _cpu(matrix_from_quat(self.env.fingertip_midpoint_quat)[0]))
        else:
            eye, rot = _pose(view)

        def tensor(value):
            return torch.as_tensor(value, device=self.env.device, dtype=torch.float32).unsqueeze(0)

        camera.set_world_poses(tensor(eye + self.origin), quat_from_matrix(tensor(rot)), convention="ros")
        # A visibly empty reference followed by a marked frame checks for rendering lag.
        try:
            for mount in self.markers:
                mount.set_visibility(torch.tensor([False], device=self.env.device))
            hidden = _cpu(self._capture(camera).output["rgb"][0])
        finally:
            for mount in self.markers:
                mount.set_visibility(torch.tensor([True], device=self.env.device))
        data = self._capture(camera)
        frame = dict(rgb=_cpu(data.output["rgb"][0]),
                     depth_m=_cpu(data.output["distance_to_image_plane"][0]).reshape(480, 640),
                     K=_cpu(data.intrinsic_matrices[0]), origin_m=_cpu(data.pos_w[0]) - self.origin,
                     rotation=_cpu(matrix_from_quat(data.quat_w_ros)[0]), hidden_rgb=hidden,
                     requested_origin_m=eye, requested_rotation=rot)
        result = replay(**frame)
        elapsed = time.perf_counter() - start
        path = Path(directory) / "frames" / f"{tag}_{view}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **frame)
        return dict(result, view=view, file=path.relative_to(directory).as_posix(),
                    bytes=path.stat().st_size, rgbd_bytes=frame["rgb"].nbytes + frame["depth_m"].nbytes,
                    render_calls=6, capture_wall_s=elapsed, sensor_frame=int(camera.frame[0].item()))
