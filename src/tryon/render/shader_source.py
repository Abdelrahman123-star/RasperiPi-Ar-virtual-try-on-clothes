"""Load shaders for the OpenGL version we actually got.

The shaders are written for GLSL 3.30 (laptop) using only features that also exist in GLSL 1.40, so
on an OpenGL 3.1 driver (about what the Raspberry Pi 5 offers) only the version line has to change.
"""

from __future__ import annotations

from pathlib import Path

SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_HEADER = "#version 330 core"


def load_shader(name: str, version_code: int = 330, directory: Path = SHADER_DIR) -> str:
    source = (directory / name).read_text(encoding="utf-8")
    if version_code >= 330:
        return source
    return source.replace(_HEADER, "#version 140", 1)
