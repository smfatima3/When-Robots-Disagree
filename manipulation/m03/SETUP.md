# M03 Linux installation

Use a dedicated Ubuntu 22.04 or 24.04 x86_64 host with Python 3.11, the matching `venv` module, glibc 2.35 or newer, Git, CMake, Make, G++, `nvidia-smi` and `vulkaninfo` (Ubuntu package `vulkan-tools`). Install host prerequisites through the machine administrator. The script uses a private virtual environment and never invokes `sudo`.

## Before provisioning

Check [NVIDIA's Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html). NVIDIA lists 32 GB RAM, 50 GB SSD and a 16 GB RTX 4080 as the baseline. Reserve additional room for package caches, simulation assets, checkpoints and traces. A100 and H100 lack the required RT cores. Even headless jobs need a working NVIDIA graphics driver and Vulkan device. The host must reach GitHub, PyPI, NVIDIA and PyTorch package indexes and the Isaac asset service.

The installer checks Vulkan ray tracing extensions on an NVIDIA device and matches the CUDA device 0 model against the available models. On mixed or multi-GPU hosts, verify the actual renderer selection in the Isaac startup log. Matching a model name cannot uniquely identify a physical board. Confirm that the compatibility check and the M03 smoke run succeed before starting a training sweep.

## Install once

Use a fresh Bash shell at the repository root, with Conda and other virtual environments deactivated. Read the [NVIDIA Omniverse license](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) and [Isaac Sim installation terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). Run the following only if you accept those terms.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export M03_PREFIX="$HOME/.local/share/safebelief-m03"
bash manipulation/m03/setup_linux.sh
```

Choose a fresh directory outside the checkout. Set the same prefix below if using another path. Installation stops if that directory already exists. The script downloads packages and verifies dependencies. It starts no training or evaluation.

## Activate for each session

```bash
export M03_PREFIX="$HOME/.local/share/safebelief-m03"
source "$M03_PREFIX/.venv/bin/activate"
export ISAACLAB_ROOT="$M03_PREFIX/IsaacLab"
python --version
git -C "$ISAACLAB_ROOT" rev-parse HEAD
python -m pip check
```

In a new shell, repeat the license opt-in above if you agree to run unattended. Keep the Habitat dependencies in a separate environment. Use the activated Python for every M03 command. On a desktop, run the [compatibility checker](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html#running-isaac-sim) with `isaacsim isaacsim.exp.compatibility_check`. Follow the [M03 runbook](README.md) for simulation checks and evaluation.

## What is pinned

| Component | Research version |
| --- | --- |
| Isaac Sim | [5.1.0](https://pypi.nvidia.com/isaacsim/) with all extensions and extension cache. Its wheel metadata reads `5.1.0.0`. NVIDIA now labels this release unsupported. |
| Isaac Lab | [v2.3.2](https://github.com/isaac-sim/IsaacLab/tree/37ddf626871758333d6ed89cf64ad702aef127d0) checked against the full commit ID |
| PyTorch and torchvision | [2.7.0 and 0.22.0 for CUDA 12.8](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/docs/source/setup/installation/pip_installation.rst) |
| RL Games | [Python 3.11 fork revision](https://github.com/isaac-sim/rl_games/tree/6b3534f29568158e9e29ec8bf83cc88fce5f0cae) with Gym 0.23.1 |

The installer uses the [Isaac Lab editable extensions](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/isaaclab.sh) directly to avoid the system package installation step and pin the [RL Games dependency](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/setup.py) to a commit. Some transitive dependencies resolve at install time. Preserve `$M03_PREFIX/packages.txt` with the run to compare environments, including after any upgrade.

## If setup stops

Once the fresh directory exists, `$M03_PREFIX/setup.log` records the installer output, stage and exit status. If a prerequisite check fails earlier, keep the terminal error. Record the failure, corrective change and retry outcome in the study log. Strip local paths and sensitive details before sharing logs. Keep the failed directory intact and select a new prefix for a retry. A successful installation checks dependency resolution and device availability only. The simulator, robot asset loading and PPO still require a GPU smoke run.
