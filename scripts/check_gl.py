"""Probe the OpenGL context (run on the laptop AND on the Pi BEFORE writing the renderer)."""

from __future__ import annotations

import sys


def main() -> int:
    import glfw
    import moderngl

    if not glfw.init():
        print("glfw.init() failed (no display?)")
        return 1
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    window = glfw.create_window(64, 64, "gl-probe", None, None)
    if not window:
        print("Could not create a window/context with default hints.")
        glfw.terminate()
        return 1
    glfw.make_context_current(window)
    try:
        ctx = moderngl.create_context()
        info = ctx.info
        print("GL_VERSION  :", info.get("GL_VERSION"))
        print("GL_RENDERER :", info.get("GL_RENDERER"))
        print("GL_VENDOR   :", info.get("GL_VENDOR"))
        print("GLSL version:", info.get("GL_SHADING_LANGUAGE_VERSION"))
        print("max texture :", ctx.info.get("GL_MAX_TEXTURE_SIZE"))
        print("moderngl ctx version_code:", ctx.version_code)
        print("\nRecord these values in docs/PROGRESS.md. Shaders must stay within this GLSL version.")
        return 0
    except Exception as exc:  # noqa: BLE001
        print("moderngl context failed:", exc)
        return 1
    finally:
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    sys.exit(main())
