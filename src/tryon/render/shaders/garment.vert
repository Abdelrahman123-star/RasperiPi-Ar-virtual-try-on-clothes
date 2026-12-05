#version 330 core

uniform mat4 u_proj;
uniform mat4 u_bones[16];
uniform float u_normal_offset;
uniform vec3 u_sway_vec;
uniform vec2 u_hem_y_bounds;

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

// Convert pure orthonormal 3x3 rotation matrix to unit quaternion (x, y, z, w).
vec4 mat3_to_quat(mat3 m) {
    float trace = m[0][0] + m[1][1] + m[2][2];
    vec4 q;
    if (trace > 0.0) {
        float s = sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m[1][2] - m[2][1]) / s;
        q.y = (m[2][0] - m[0][2]) / s;
        q.z = (m[0][1] - m[1][0]) / s;
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        float s = sqrt(max(1.0 + m[0][0] - m[1][1] - m[2][2], 1e-8)) * 2.0;
        q.w = (m[1][2] - m[2][1]) / s;
        q.x = 0.25 * s;
        q.y = (m[0][1] + m[1][0]) / s;
        q.z = (m[2][0] + m[0][2]) / s;
    } else if (m[1][1] > m[2][2]) {
        float s = sqrt(max(1.0 + m[1][1] - m[0][0] - m[2][2], 1e-8)) * 2.0;
        q.w = (m[2][0] - m[0][2]) / s;
        q.x = (m[0][1] + m[1][0]) / s;
        q.y = 0.25 * s;
        q.z = (m[1][2] + m[2][1]) / s;
    } else {
        float s = sqrt(max(1.0 + m[2][2] - m[0][0] - m[1][1], 1e-8)) * 2.0;
        q.w = (m[0][1] - m[1][0]) / s;
        q.x = (m[2][0] + m[0][2]) / s;
        q.y = (m[1][2] + m[2][1]) / s;
        q.z = 0.25 * s;
    }
    return normalize(q);
}

mat3 extract_rot(mat4 m) {
    vec3 c0 = m[0].xyz / max(length(m[0].xyz), 1e-5);
    vec3 c1 = m[1].xyz / max(length(m[1].xyz), 1e-5);
    vec3 c2 = m[2].xyz / max(length(m[2].xyz), 1e-5);
    return mat3(c0, c1, c2);
}

vec4 quat_mul(vec4 a, vec4 b) {
    return vec4(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz)
    );
}

vec3 quat_rotate(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void main() {
    int b0 = clamp(int(floor(in_bone_ids.x + 0.5)), 0, 15);
    int b1 = clamp(int(floor(in_bone_ids.y + 0.5)), 0, 15);
    float w0 = in_bone_weights.x;
    float w1 = in_bone_weights.y;

    mat4 m0 = u_bones[b0];
    mat4 m1 = u_bones[b1];

    // Scale-preserving Dual-Quaternion Skinning (prevents elbow/shoulder candy-wrapper pinching).
    mat3 r0 = extract_rot(m0);
    mat3 r1 = extract_rot(m1);
    vec4 q0 = mat3_to_quat(r0);
    vec4 q1 = mat3_to_quat(r1);
    if (dot(q0, q1) < 0.0) {
        q1 = -q1;
    }

    vec3 t0 = (m0 * vec4(in_pos, 1.0)).xyz - r0 * in_pos;
    vec3 t1 = (m1 * vec4(in_pos, 1.0)).xyz - r1 * in_pos;
    vec4 d0 = 0.5 * quat_mul(vec4(t0, 0.0), q0);
    vec4 d1 = 0.5 * quat_mul(vec4(t1, 0.0), q1);

    vec4 q_sum = w0 * q0 + w1 * q1;
    float q_len = max(length(q_sum), 1e-6);
    vec4 q_r = q_sum / q_len;
    vec4 q_d = (w0 * d0 + w1 * d1) / q_len;

    vec3 t_blend = 2.0 * (q_r.w * q_d.xyz - q_d.w * q_r.xyz + cross(q_r.xyz, q_d.xyz));
    vec3 world_norm = normalize(quat_rotate(q_r, in_normal));
    vec3 pos_cam = quat_rotate(q_r, in_pos) + t_blend + world_norm * u_normal_offset;

    // Gentle spring-damper inertia sway on the lower hem (0 on chest/shoulders).
    float y_mid = mix(u_hem_y_bounds.x, u_hem_y_bounds.y, 0.42);
    float hem_t = 1.0 - smoothstep(u_hem_y_bounds.x, max(y_mid, u_hem_y_bounds.x + 1e-3), in_pos.y);
    pos_cam += u_sway_vec * (hem_t * hem_t);

    v_normal = world_norm;
    v_view_pos = pos_cam;
    v_uv = in_uv;
    v_ao = in_ao;
    vec4 clip = u_proj * vec4(pos_cam, 1.0);
    v_clip_pos = clip;
    gl_Position = clip;
}
