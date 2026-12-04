"""Print environment facts needed for Phase 0 (run on the laptop AND on the Pi)."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MODULES = [
    "numpy",
    "cv2",
    "mediapipe",
    "moderngl",
    "glfw",
    "yaml",
    "PIL",
    "dotenv",
    "supabase",
    "requests",
]


def main() -> int:
    from tryon.platform import is_raspberry_pi, machine_name

    print(f"Machine        : {machine_name()} (raspberry_pi={is_raspberry_pi()})")
    print(f"OS             : {platform.platform()}")
    print(f"Python         : {sys.version.split()[0]} ({platform.architecture()[0]}, {platform.machine()})")
    missing = []
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
            print(f"{name:<15}: OK {getattr(mod, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001 - we want to report any import problem
            print(f"{name:<15}: MISSING ({exc.__class__.__name__}: {exc})")
            missing.append(name)
    model = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"
    print(f"pose model     : {'present' if model.exists() else 'MISSING (run scripts/download_models.py)'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
