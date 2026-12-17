#version 330 core

// Text and buttons over the finished picture. The texture holds premultiplied BGRA.
uniform sampler2D u_overlay;

in vec2 v_uv;

out vec4 frag_color;

void main() {
    frag_color = texture(u_overlay, v_uv).bgra;
}
