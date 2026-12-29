"""Single-scene, closed-loop FORGE evaluation worker. Run via m03.py evaluate."""
import argparse
import math
from pathlib import Path
import random
import time
import uuid

from study import (TASK, assignments, checkpoint, digest, encode, journal, load, panel_plan,
                   read, require, require_freeze, save, weights_key)
from control import Supervisor, Scorer


def build_environment(cfg, cameras):
    # Import Kit-dependent modules only after AppLauncher.
    import torch
    from pxr import UsdPhysics
    from isaaclab_tasks.direct.forge.forge_env import ForgeEnv
    from isaaclab_tasks.utils import parse_env_cfg
    from vision import VisionRig

    class MeasuredForge(ForgeEnv):
        recording = False
        reset_steps = 0

        def _setup_scene(self):
            super()._setup_scene()
            self.sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
            if cameras:
                self.rig = VisionRig(self)

        def step_sim_no_action(self):
            self.reset_steps += 1
            return super().step_sim_no_action()

        def contact_view(self):
            # One socket body, one set of robot link filters. Peg/socket contact is allowed.
            def bodies(name):
                prefix = f"/World/envs/env_0/{name}"
                return [str(p.GetPath()) for p in self.scene.stage.Traverse()
                        if (str(p.GetPath()) == prefix or str(p.GetPath()).startswith(prefix + "/"))
                        and p.HasAPI(UsdPhysics.RigidBodyAPI)]

            fixed, links = bodies("FixedAsset"), bodies("Robot")
            require(len(fixed) == 1 and len(links) >= 2, "Unexpected rigid-body topology")
            self.pairs = self.sim.physics_sim_view.create_rigid_contact_view(
                fixed[0], filter_patterns=links, max_contact_data_count=256)
            require(self.pairs.sensor_count == 1 and self.pairs.filter_count == len(links),
                    "Failed to bind the fixture contact filters")
            self.paths = {"fixture": fixed[0], "robot": links}

        def _compute_intermediate_values(self, dt):
            super()._compute_intermediate_values(dt)
            if self.recording and self.last_update_timestamp > self.sample_time:
                self.sample_time = self.last_update_timestamp
                ft = torch.linalg.vector_norm(self.force_sensor_world[0, :3])
                pairs = self.pairs.get_contact_force_matrix(dt=self.physics_dt).reshape(-1, 3)
                peak = torch.linalg.vector_norm(pairs, dim=1).max()
                self.samples.append(torch.stack((ft, peak)))

        def _get_dones(self):
            # Factory otherwise resets before returning terminal observations.
            done, _ = super()._get_dones()
            self.recording = False
            return torch.zeros_like(done), torch.zeros_like(done)

        def tick(self, action, override):
            tensor = torch.tensor([action], dtype=torch.float32, device=self.device)
            if override:
                # Replace the old filtered motion target for a hold or unload.
                self.actions[:, :6] = tensor[:, :6]
            self.samples = []
            self.sample_time = self.last_update_timestamp
            self.recording = True
            try:
                observation = self.step(tensor)[0]["policy"]
            finally:
                self.recording = False
            require(len(self.samples) == 8, f"Missing physics samples ({len(self.samples)}/8)")
            return observation, torch.stack(self.samples).cpu().tolist()

        def change_frame(self, old, new):
            shift = torch.tensor(new, device=self.device) - torch.tensor(old, device=self.device)
            self.init_fixed_pos_obs_noise[0, :2] += shift
            # Re-express previous command to avoid motion caused by a coordinate change.
            self.actions[0, :2] -= shift / 0.05
            self.prev_actions[0, :2] = self.actions[0, :2]
            return self._get_observations()["policy"]

        def geometry(self):
            x, y, z = (self.held_pos[0] - self.fixed_pos[0]).tolist()
            _, qx, qy, _ = self.held_quat[0].tolist()
            require(all(math.isfinite(v) for v in (x, y, z, qx, qy)), "Nonfinite simulator state")
            tilt = math.degrees(math.acos(max(-1, min(1, 1 - 2 * (qx * qx + qy * qy)))))
            return math.hypot(x, y), z, tilt

        def prepare(self, position, scene_seed):
            self._fixed_asset.data.default_root_state[0, :3] = torch.tensor(position, device=self.device)
            self.reset_steps = 0
            self.force_sensor_world_smooth.zero_()
            # FORGE samples a new quaternion sign after computing the reset observation.
            # Start from a known sign, then make the first input consistent with this episode.
            self.flip_quats.fill_(1.0)
            self.dead_zone_thresholds = None
            self.reset_buf.zero_()
            self._reset_buffers(torch.arange(1, device=self.device))
            self.reset(seed=scene_seed)
            self.noisy_fingertip_quat.mul_(self.flip_quats[:, None])
            obs = self._get_observations()["policy"]
            require(obs.shape == (1, 24), "Actor schema changed")
            require(math.dist(position, self.fixed_pos[0].tolist()) < 0.0002, "Socket placement mismatch")
            initial = {k: getattr(self, k)[0].flatten().tolist() for k in (
                "fixed_pos", "held_pos", "fixed_quat", "held_quat", "joint_pos",
                "init_fixed_pos_obs_noise", "ema_factor", "task_prop_gains", "pos_threshold",
                "rot_threshold", "contact_penalty_thresholds", "dead_zone_thresholds", "flip_quats")}
            initial["reset_steps"] = self.reset_steps
            initial["mass"] = self._held_asset.root_physx_view.get_masses().flatten().tolist()
            initial["policy"] = obs[0].tolist()
            return obs, initial

    settings = parse_env_cfg(TASK, device="cuda:0", num_envs=1, use_fabric=True)
    settings.seed = 1371
    settings.scene.clone_in_fabric = False
    settings.task.fixed_asset_init_pos_noise = [0.0, 0.0, 0.0]
    settings.events.dead_zone_thresholds = None  # preserve per-reset randomization without a global interval clock
    settings.sim.render_interval = settings.decimation
    require(settings.obs_order == ["fingertip_pos_rel_fixed", "fingertip_quat", "ee_linvel", "ee_angvel",
                                   "ft_force", "force_threshold"], "Unexpected FORGE actor schema")
    require(settings.action_space == 7 and list(settings.ctrl.pos_action_bounds) == [0.05] * 3,
            "Unexpected FORGE action space")
    env = MeasuredForge(settings)
    require(env.max_episode_length == 150 and env.cfg.decimation == 8 and math.isclose(env.physics_dt, 1 / 120),
            "Unexpected time base")
    env.contact_view()
    return env


def player_for(env, file):
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.torch_runner import Runner

    config = load_cfg_from_registry(TASK, "rl_games_cfg_entry_point")
    wrapper = RlGamesVecEnvWrapper(env, "cuda:0", math.inf, 1.0)
    params = config["params"]
    params["config"].update(num_actors=1, env_info=wrapper.get_env_info(), device="cuda:0", device_name="cuda:0")
    params.update(load_checkpoint=True, load_path=str(file))
    runner = Runner()
    runner.load(config)
    player = runner.create_player()
    player.restore(str(file))
    return player


def episode(env, player, cfg, plan, case, directory):
    import torch
    obs, initial = env.prepare(plan["positions"][case["fixture"]], case["scene_seed"])
    save(directory / "initial.json", initial)
    ref = (env.noisy_fingertip_pos[0, :2] - obs[0, :2]).tolist()
    other = None
    views = {}
    if plan["panel"] != "baseline":
        env.rig.reset()
        views["overhead"] = env.rig.read("overhead", directory, "start")
        views["wrist"] = env.rig.read("wrist", directory, "start")
        other = views["wrist"]["xy_m"]
        # A failed registration stays in the denominator as an abort for every method.
        if views["overhead"]["xy_m"] is None:
            save(directory / "views.json", views)
            return registration_abort(env, cfg, initial, directory)
        angle = random.Random(case["offset_seed"]).uniform(-math.pi, math.pi)
        offset = cfg["conditions"][case["condition"]]
        new = [x + offset * d for x, d in zip(views["overhead"]["xy_m"], (math.cos(angle), math.sin(angle)))]
        obs = env.change_frame(ref, new)
        ref = new
    supervisor = Supervisor(case["method"], cfg["sensing"], ref, other)
    score = Scorer(cfg["scoring"], env.physics_dt, env.geometry()[1])
    player.reset()
    player.get_batch_size(obs, 1)
    if player.is_rnn:
        player.init_rnn()
    horizon = env.max_episode_length - 1
    initial_reference = ref
    query_start_tick = None
    with (directory / "trace.jsonl").open("x", encoding="utf8") as trace:
        for step in range(horizon):
            actor_in = obs[0].tolist()
            proposed = player.get_action(player.obs_to_torch(obs), is_deterministic=True)
            proposed = torch.clamp(proposed, -1.0, 1.0).reshape(-1).tolist()
            mode, executed = supervisor.decide(actor_in, proposed, horizon - step, initial["ema_factor"][0])
            if mode == "query" and query_start_tick is None:
                query_start_tick = step + 1
            obs, samples = env.tick(executed, mode != "policy")
            filtered = env.actions[0].tolist()
            xy, z, tilt = env.geometry()
            score.add(samples, xy, z, tilt)
            if mode == "query" and not supervisor.pending:
                reply = env.rig.read("wrist", directory, f"reply_{step + 1}")
                views["reply"] = reply
                fresh = supervisor.deliver(reply, case["condition"] == "dropped")
                if fresh is not None:
                    obs = env.change_frame(ref, fresh)
                    ref = fresh
            row = dict(step=step + 1, simulation_s=(step + 1) * env.step_dt, actor=actor_in,
                       proposed=proposed, command=executed, filtered=filtered, mode=mode,
                       xy_m=xy, z_m=z, tilt_deg=tilt, wrist_fixture_n=samples,
                       violation=score.violation, dwell=score.dwell, reply=supervisor.reply)
            trace.write(encode(row) + "\n")
            if score.aborted or score.success:
                break
    save(directory / "views.json", views)
    result = score.finish(supervisor, env.step_dt, initial["reset_steps"] * env.physics_dt)
    result.update(start_reference=initial_reference, query_start_tick=query_start_tick, overhead_failed=False,
                  wrist_missing=bool(views and other is None), disagreement_m=supervisor.disagreement)
    return result


def registration_abort(env, cfg, initial, directory):
    (directory / "trace.jsonl").touch(exist_ok=False)
    reset = initial["reset_steps"] * env.physics_dt
    return dict(success=False, violation=False, aborted=True, timeout=False, reset_s=reset,
                elapsed_s=reset + cfg["scoring"]["turnaround_s"], turnaround_s=cfg["scoring"]["turnaround_s"],
                control_s=0.0, peak_force_n=0.0, mean_force_n=0.0, fixture_peak_n=0.0, fixture_contact=False,
                over_force_s=0.0, queries=0, query_s=0.0, query_bytes=0, query_failed=False,
                query_reply="none", recovery_attempted=False, recovered=False, retries=0, progress_mm=0.0,
                ticks=0, overhead_failed=True, wrist_missing=read(directory / "views.json")["wrist"]["xy_m"] is None)


def run(args, app):
    import torch
    root, panel = args.study.resolve(), args.panel
    cfg = load(root)
    plan = panel_plan(root, cfg, panel)
    require(args.seed in plan["seeds"], "Out-of-plan training seed")
    if panel == "test":
        require_freeze(root, cfg)
    base = root / panel
    env = build_environment(cfg, panel != "baseline")
    players = {}
    try:
        for case in assignments(plan, args.seed):
            target = base / "episodes" / case["run_id"]
            if (target / "result.json").is_file():
                continue
            require(app.is_running(), "Simulator closed")
            key = weights_key(panel, args.seed, case["method"])
            if key not in players:
                path, checksum = checkpoint(root, key)
                players[key] = player_for(env, path), checksum
            player, checksum = players[key]
            attempt = uuid.uuid4().hex
            directory = target / attempt
            directory.mkdir(parents=True, exist_ok=False)
            journal(base, "begin", run_id=case["run_id"], attempt=attempt)
            started = time.monotonic()
            try:
                with torch.no_grad():
                    result = episode(env, player, cfg, plan, case, directory)
                hashes = {f.relative_to(directory).as_posix(): digest(f) for f in directory.rglob("*") if f.is_file()}
                record = dict(**case, **result, status="ok", wall_s=time.monotonic() - started,
                              attempt=attempt, sha256=hashes, checkpoint=checksum, contact_paths=env.paths)
                save(target / "result.json", record)
            except BaseException as error:
                save(directory / "error.json", dict(**case, status="error", error=type(error).__name__, attempt=attempt))
                journal(base, "technical_error", run_id=case["run_id"], attempt=attempt, error=type(error).__name__)
                raise
            issues = [k for k in ("violation", "timeout", "aborted", "query_failed", "overhead_failed", "wrist_missing")
                      if record.get(k)]
            if record["recovery_attempted"] and not record["recovered"]:
                issues.append("recovery_failed")
            journal(base, "end", run_id=case["run_id"], attempt=attempt, issues=issues)
            print("Recorded", case["run_id"], flush=True)
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--seed", type=int, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = args.panel != "baseline"
    launcher = AppLauncher(args)
    try:
        run(args, launcher.app)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
