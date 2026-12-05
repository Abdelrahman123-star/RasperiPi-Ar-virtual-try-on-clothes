#version 330 core

uniform mat4 u_proj;
uniform mat4 u_bones[16];
uniform float u_normal_offset;

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec2 in_bone_ids;
in vec2 in_bone_weights;
in float in_ao;

out vec3 v_normal;
out vec3 v_view_pos;
out vec4 v_clip_pos;
out vec2 v_uv;
out float v_ao;

void main() {
    int b0 = clamp(int(floor(in_bone_ids.x + 0.5)), 0, 15);
    int b1 = clamp(int(floor(in_bone_ids.y + 0.5)), 0, 15);
    mat4 skin = in_bone_weights.x * u_bones[b0] + in_bone_weights.y * u_bones[b1];
    mat3 normal_mat = transpose(inverse(mat3(skin)));
    vec3 world_norm = normalize(normal_mat * in_normal);
    vec4 skinned_pos = skin * vec4(in_pos, 1.0);
    skinned_pos.xyz += world_norm * u_normal_offset;
    v_normal = world_norm;
    v_view_pos = skinned_pos.xyz;
    v_uv = in_uv;
    v_ao = in_ao;
    vec4 clip = u_proj * skinned_pos;
    v_clip_pos = clip;
    gl_Position = clip;
}
