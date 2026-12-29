#!/usr/bin/env bash
# Run with bash in a fresh shell. Never source this installer.
set -euo pipefail
umask 077

fail() {
    printf 'M03 setup failed. %s\n' "$*" >&2
    exit 1
}

[[ "$#" == 0 ]] || fail "Use M03_PREFIX to select the installation directory. See SETUP.md."
[[ "${OMNI_KIT_ACCEPT_EULA:-}" == YES ]] || fail "Review the NVIDIA license in SETUP.md. Only if you accept, export OMNI_KIT_ACCEPT_EULA=YES."
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail "Use Linux x86_64."
[[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" ]] || fail "Deactivate Conda and other virtual environments first."
for tool in python3.11 git cmake make g++ nvidia-smi vulkaninfo; do
    command -v "$tool" >/dev/null || fail "Missing host command $tool."
done

unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=1
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
prefix="$(realpath -m -- "${M03_PREFIX:-$HOME/.local/share/safebelief-m03}")"
[[ "$prefix" != "$repo" && "$prefix" != "$repo"/* ]] || fail "Choose a directory outside the SafeBelief repository."
[[ ! -e "$prefix" ]] || fail "$prefix already exists. Activate the installed environment or choose a fresh M03_PREFIX."
mkdir -p -- "$(dirname "$prefix")"
mkdir -- "$prefix"
cd "$prefix"
exec > >(tee "$prefix/setup.log") 2>&1
stage=host
trap 'rc=$?; printf "%s stage=%s exit=%d\n" "$(date -u +%FT%TZ)" "$stage" "$rc"' EXIT
printf '%s setup started\n' "$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python3.11 - <<'PY'
import os
import re
import shutil
import subprocess
import sys

if sys.version_info[:2] != (3, 11):
    raise SystemExit("Expected Python 3.11")
libc = os.confstr("CS_GNU_LIBC_VERSION")
if not libc or tuple(map(int, libc.split()[-1].split(".")[:2])) < (2, 35):
    raise SystemExit(f"Need glibc 2.35 or newer, found {libc}")
print(sys.version, libc, "Free GB", round(shutil.disk_usage(".").free / 1e9, 1))
info = subprocess.check_output(["vulkaninfo"], text=True)
devices = re.split(r"(?m)^\s*GPU\d+\s*:\s*$", info)[1:]
models = set()
for device in devices:
    name = re.search(r"(?m)^\s*deviceName\s*=\s*(.+)$", device)
    if name and "NVIDIA" in name[1] and "VK_KHR_ray_tracing_pipeline" in device and "VK_KHR_acceleration_structure" in device:
        models.add(name[1].strip())
if not models:
    raise SystemExit("No NVIDIA Vulkan device with ray tracing. Check GPU model and graphics driver access.")
print("Ray tracing available on", sorted(models))
with open("rt_models.txt", "x") as stream:
    print(*sorted(models), sep="\n", file=stream)
PY

stage=checkout
lab_sha=37ddf626871758333d6ed89cf64ad702aef127d0
rl_sha=6b3534f29568158e9e29ec8bf83cc88fce5f0cae
export ISAACLAB_ROOT="$prefix/IsaacLab"
git clone --depth 1 --single-branch --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
[[ "$(git -C "$ISAACLAB_ROOT" rev-parse HEAD)" == "$lab_sha" ]] || fail "Isaac Lab tag mismatch."

stage=venv
python3.11 -m venv .venv
py="$prefix/.venv/bin/python"
"$py" -m pip install --upgrade 'pip==25.3' 'setuptools==80.9.0' 'wheel==0.45.1'
stage=isaacsim
"$py" -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
stage=pytorch
"$py" -m pip install --upgrade 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128' --index-url https://download.pytorch.org/whl/cu128
stage=isaaclab
# Install editable extensions directly. The upstream installer can invoke apt
# and its RL Games extra uses a moving branch.
src="$ISAACLAB_ROOT/source"
"$py" -m pip install -e "$src/isaaclab" -e "$src/isaaclab_assets" \
    -e "$src/isaaclab_tasks" -e "$src/isaaclab_rl" -e "$src/isaaclab_mimic" \
    "rl-games @ git+https://github.com/isaac-sim/rl_games.git@$rl_sha" 'gym==0.23.1'
stage=verify
"$py" -m pip freeze --all > "$prefix/packages.txt"
"$py" -m pip check
"$py" - "$rl_sha" <<'PY'
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import sys

import isaaclab
import torch
from packaging.version import Version

for name, expected in (("isaacsim", "5.1.0"), ("torch", "2.7.0+cu128"), ("torchvision", "0.22.0+cu128")):
    if Version(version(name)) != Version(expected):
        raise SystemExit(f"{name} version mismatch, found {version(name)}")
if not Path(isaaclab.__file__).resolve().is_relative_to(Path(os.environ["ISAACLAB_ROOT"])):
    raise SystemExit("Isaac Lab import resolved outside the frozen checkout")
source = json.loads(distribution("rl-games").read_text("direct_url.json"))
if source["vcs_info"]["commit_id"] != sys.argv[1]:
    raise SystemExit("RL Games revision mismatch")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA")
gpu = torch.cuda.get_device_name(0)
if gpu not in Path("rt_models.txt").read_text().splitlines():
    raise SystemExit(f"CUDA device 0 ({gpu}) does not match an NVIDIA Vulkan RT model")
print("Verified package versions and CUDA device 0", gpu)
PY
stage=complete
printf 'Activate the environment with\nsource %q\nexport ISAACLAB_ROOT=%q\n' "$prefix/.venv/bin/activate" "$ISAACLAB_ROOT"
