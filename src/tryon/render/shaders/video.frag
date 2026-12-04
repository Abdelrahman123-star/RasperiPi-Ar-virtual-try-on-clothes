#version 330 core

uniform sampler2D u_video;

in vec2 v_uv;

out vec4 frag_color;

void main() {
    frag_color = vec4(texture(u_video, v_uv).rgb, 1.0);
}

