#version 330 core

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_brightness;
uniform vec3 u_light_dir;

in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

void main() {
    // Flip normal on interior back-faces (visible inside open collars, cuffs, and hems).
    vec3 n = normalize(gl_FrontFacing ? v_normal : -v_normal);
    float ndotl = max(dot(n, normalize(u_light_dir)), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.4, 0.2, 0.9))), 0.0) * 0.20;
    float ambient = 0.34;
    float back_tint = gl_FrontFacing ? 1.0 : 0.72;
    // Subtle procedural fabric weave using UVs (also keeps in_uv active for Phase 5 textures).
    float weave = 0.985 + 0.015 * sin(v_uv.x * 160.0) * sin(v_uv.y * 160.0);
    float shade = (ambient + 0.62 * ndotl + fill) * back_tint * weave * clamp(0.48 + 0.85 * u_brightness, 0.38, 1.25);
    frag_color = vec4(u_color * shade, u_alpha);
}
