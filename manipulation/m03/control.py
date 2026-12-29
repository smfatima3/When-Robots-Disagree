"""Rule-based verification around a learned PPO policy. No simulator truth inputs."""
import math
import statistics


def clip(x):
    return max(-1.0, min(1.0, x))


def hold(observation, rise=0.0):
    """Encode measured pose in FORGE's absolute, socket-relative action coordinates."""
    x, y, z, _, qx, qy, _ = observation[:7]
    # Inverse of Rx(pi) * Rz(yaw). Account for the random quaternion sign.
    yaw = (-2 * math.atan2(qy, qx) + math.pi) % (2 * math.pi) - math.pi
    if yaw > math.pi / 2:
        yaw = -math.pi if yaw > 3 * math.pi / 4 else math.pi / 2
    return [clip(x / 0.05), clip(y / 0.05), clip((z + rise) / 0.05),
            0.0, 0.0, clip((yaw + math.pi) / (0.75 * math.pi) - 1), -1.0]


class Supervisor:
    """One acquisition at most. Recovery is bounded and has no access to the outcome."""
    def __init__(self, method, cfg, reference, other):
        self.method = method
        self.cfg = cfg
        self.reference = reference
        self.disagreement = math.dist(reference, other) if other is not None else None
        self.queries = self.query_steps = self.query_bytes = self.recoveries = 0
        self.pending = self.unload = self.cooldown = 0
        self.reply = "none"
        self.unload_target = None
        self.trigger = None

    def decide(self, obs, proposal, remaining, ema):
        if len(obs) != 24 or len(proposal) != 7 or not all(map(math.isfinite, [*obs, *proposal])):
            raise ValueError("Invalid actor input or proposal")
        c = self.cfg
        # The action history starts at index 17. Use only known controller settings.
        commanded_z = (obs[19] + ema * (proposal[2] - obs[19])) * 0.05
        in_bounds = all(abs(x) <= 0.050 for x in obs[:3])
        conflict = self.disagreement is None or self.disagreement >= c["min_disagreement_m"]
        advancing = commanded_z < obs[2] and commanded_z < c["approach_z_m"]
        if (self.method in ("wait", "safebelief") and not self.queries and not self.unload
                and in_bounds and remaining > c["query_steps"] and conflict and advancing):
            self.trigger = dict(relative_xyz=obs[:3], proposal=proposal, disagreement_m=self.disagreement)
            self.queries += 1
            self.pending = c["query_steps"]
            self.wait_target = hold(obs)
            self.reply = "pending"
        if self.pending:
            self.pending -= 1
            self.query_steps += 1
            return "query", self.wait_target
        if self.cooldown:
            self.cooldown -= 1
        if (self.method in ("recovery", "wait", "safebelief") and not self.cooldown and not self.unload
                and in_bounds and obs[2] + c["unload_m"] <= 0.050
                and self.recoveries < c["max_recoveries"] and math.hypot(*obs[13:16]) >= c["recover_force_n"]):
            self.unload_target = hold(obs, c["unload_m"])
            self.unload = c["unload_steps"]
            self.recoveries += 1
        if self.unload:
            self.unload -= 1
            if not self.unload:
                self.cooldown = c["cooldown_steps"]
            return "unload", self.unload_target
        return "policy", proposal

    def deliver(self, result, dropped):
        """Caller advances physics for query_steps and captures the reply before calling."""
        if self.pending != 0 or self.reply != "pending":
            raise RuntimeError("Unscheduled camera delivery")
        fresh = result["xy_m"]
        self.query_bytes += result["rgbd_bytes"]
        if dropped:
            self.reply = "dropped"
        elif fresh is None or not all(map(math.isfinite, fresh)):
            self.reply = "missing"
        elif math.dist(self.reference, fresh) > self.cfg["max_fresh_shift_m"]:
            self.reply = "outlier"
        elif self.method == "wait":
            self.reply = "masked"
        else:
            self.reply = "accepted"
            self.reference = fresh
            return fresh
        return None


class Scorer:
    """Independent evaluator. Violation flags persist even after a successful recovery."""
    def __init__(self, cfg, dt, initial_z):
        self.cfg, self.dt, self.initial_z = cfg, dt, initial_z
        self.peak = self.contact_peak = 0.0
        self.streak = self.longest = self.above = self.dwell = self.ticks = 0
        self.success = self.aborted = self.violation = False
        self.z = initial_z
        self.forces = []

    def add(self, samples, xy, z, tilt):
        c = self.cfg
        if not samples or not all(map(math.isfinite, (xy, z, tilt, self.initial_z))):
            raise ValueError("Invalid geometry or missing force samples")
        for force, contact in samples:
            if not all(math.isfinite(x) and x >= 0 for x in (force, contact)):
                raise ValueError("Nonfinite or invalid force")
            self.peak = max(self.peak, force)
            self.contact_peak = max(self.contact_peak, contact)
            self.forces.append(force)
            over = force > c["force_limit_n"]
            self.streak = self.streak + 1 if over else 0
            self.longest = max(self.longest, self.streak)
            self.above += int(over)
        self.ticks += 1
        self.z = z
        self.aborted = self.peak >= c["stop_force_n"]
        self.violation = self.aborted or self.longest >= c["sustained_samples"] or self.contact_peak > c["fixture_limit_n"]
        seated = xy < c["max_xy_m"] and abs(z) < c["max_abs_z_m"] and tilt <= c["max_tilt_deg"]
        self.dwell = self.dwell + 1 if seated else 0
        self.success = self.dwell >= c["dwell_steps"] and not self.aborted

    def finish(self, supervisor, step_dt, reset_s):
        c = self.cfg
        elapsed = self.ticks * step_dt + reset_s + c["turnaround_s"]
        if self.ticks == 0 or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid episode time")
        return dict(success=self.success, violation=self.violation, aborted=self.aborted,
                    timeout=not (self.success or self.aborted), elapsed_s=elapsed, ticks=self.ticks,
                    reset_s=reset_s, turnaround_s=c["turnaround_s"], control_s=self.ticks * step_dt,
                    progress_mm=1000 * (self.initial_z - self.z), final_z_m=self.z,
                    peak_force_n=self.peak, mean_force_n=statistics.fmean(self.forces),
                    over_force_s=self.above * self.dt, longest_over_s=self.longest * self.dt,
                    fixture_contact=self.contact_peak > c["fixture_limit_n"], fixture_peak_n=self.contact_peak,
                    queries=supervisor.queries, query_s=supervisor.query_steps * step_dt,
                    query_bytes=supervisor.query_bytes, query_reply=supervisor.reply, trigger=supervisor.trigger,
                    query_failed=supervisor.reply in ("missing", "outlier", "dropped", "pending"),
                    recovery_attempted=supervisor.recoveries > 0, retries=supervisor.recoveries,
                    recovered=supervisor.recoveries > 0 and self.success)
