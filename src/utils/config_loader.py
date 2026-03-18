import os
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

def load_config(config_path=None):
    path = config_path or DEFAULT_CONFIG
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    config["_root"] = str(PROJECT_ROOT)
    config = _resolve_paths(config, PROJECT_ROOT)
    return config

def _resolve_paths(config, root):
    if "paths" in config:
        for key, val in config["paths"].items():
            if isinstance(val, str) and not os.path.isabs(val):
                config["paths"][key] = str(root / val)
    return config

def get(config, *keys, default=None):
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
