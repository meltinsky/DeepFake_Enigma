"""
Hardware detection and profiles (configs/hardware.yaml).

    get_profile()         the active profile: --profile / DEEPFAKE_PROFILE if given, otherwise detected
    set_profile(name)     choose the profile for this process (command-line --profile)
    select_device()       cuda, mps (Apple GPU) or cpu
    autocast_ctx(...)     mixed-precision context that only does something on CUDA
    synchronize(device)   wait for queued GPU work (timing)

On macOS the CPU fallback for operators missing in the Metal backend is switched on before torch is imported.
"""

import os
import platform
from contextlib import nullcontext

import yaml

from src.utils.paths import CONFIGS_DIR

if platform.system() == "Darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

HARDWARE_CONFIG = CONFIGS_DIR / "hardware.yaml"
_state = {"name": None}


def _config():
    with open(HARDWARE_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def mps_available():
    import torch

    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def detect_profile_name():
    import torch

    detect = _config()["detect"]
    if torch.cuda.is_available():
        gigabytes = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        for rule in detect["cuda_memory_gb"]:
            if gigabytes >= rule["min"]:
                return rule["profile"]
    if mps_available():
        return detect["mps"]
    return detect["fallback"]


def set_profile(name):
    """Fix the profile of this process (None = leave it to the environment variable / detection)."""
    _state["name"] = name


def get_profile(name=None):
    """Profile dict (with a 'name' key). Order: explicit name > set_profile > DEEPFAKE_PROFILE > detection."""
    config = _config()
    name = name or _state["name"] or os.environ.get("DEEPFAKE_PROFILE") or detect_profile_name()
    name = config.get("aliases", {}).get(name, name)
    if name not in config["profiles"]:
        raise ValueError(f"Unknown hardware profile '{name}'. Available: {sorted(config['profiles'])}")
    return {"name": name, **config["profiles"][name]}


def add_profile_argument(parser):
    parser.add_argument("--profile", default=None,
                        help="Hardware profile from configs/hardware.yaml (rtx3060_6gb, cuda_mid, l40s_48gb, "
                             "apple_silicon, cpu). Default: detected automatically.")


def select_device():
    import torch

    if get_profile()["device"] == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device, enabled, dtype="float16"):
    """torch.autocast on CUDA when enabled, otherwise a no-op (also on mps/cpu, where it is not used)."""
    import torch

    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=getattr(torch, dtype))


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def describe(device):
    import torch

    profile = get_profile()
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(0)
        hardware = f"{properties.name}, {properties.total_memory / 2 ** 30:.0f} GB"
    else:
        hardware = device.type
    return f"profile {profile['name']} ({hardware})"
