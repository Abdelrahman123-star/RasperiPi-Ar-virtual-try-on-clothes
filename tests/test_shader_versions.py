"""The shaders must also compile as GLSL 1.40, for OpenGL 3.1 drivers such as the Raspberry Pi's."""

import pytest

from tryon.render.shader_source import SHADER_DIR, load_shader

PROGRAMS = sorted(p.stem for p in SHADER_DIR.glob("*.vert"))


def test_old_drivers_get_the_older_version_line():
    assert load_shader("garment.vert", 330).startswith("#version 330 core")
    assert load_shader("garment.vert", 310).startswith("#version 140\n")


@pytest.mark.parametrize("name", PROGRAMS)
def test_every_program_compiles_as_glsl_140(name):
    import moderngl

    try:
        ctx = moderngl.create_context(standalone=True)
    except Exception as exc:  # no OpenGL on this machine
        pytest.skip(f"no OpenGL: {exc}")
    try:
        ctx.program(
            vertex_shader=load_shader(f"{name}.vert", 310), fragment_shader=load_shader(f"{name}.frag", 310)
        ).release()
    finally:
        ctx.release()
