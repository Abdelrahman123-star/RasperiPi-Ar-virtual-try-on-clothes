#version 330 core

uniform mat4 u_proj;
uniform mat4 u_model;

in vec3 in_pos;
in vec3 in_normal;

out vec3 v_normal;

void main() {
    mat3 normal_mat = transpose(inverse(mat3(u_model)));
    v_normal = normalize(normal_mat * in_normal);
    gl_Position = u_proj * u_model * vec4(in_pos, 1.0);
}

