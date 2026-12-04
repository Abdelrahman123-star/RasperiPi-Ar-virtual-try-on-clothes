#version 330 core

out vec4 frag_color;

void main() {
    // Color writes are disabled during the occluder pass; depth buffer is updated automatically.
    frag_color = vec4(0.0);
}

