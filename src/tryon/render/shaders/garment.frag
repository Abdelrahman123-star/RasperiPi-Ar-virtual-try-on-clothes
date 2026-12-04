#version 330 core

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_brightness;
uniform vec3 u_ambient_tint;
uniform vec3 u_light_dir;

in vec3 v_normal;
in vec3 v_view_pos;
in vec2 v_uv;

out vec4 frag_color;

void main() {
    // Flip normal on interior back-faces (visible inside open collars, cuffs, and hems).
    vec3 n = normalize(gl_FrontFacing ? v_normal : -v_normal);
    vec3 view_dir = normalize(-v_view_pos);
    vec3 key_dir = normalize(u_light_dir);

    // Soft wrapped diffuse simulates broad indoor room lighting (avoids harsh plastic shadows).
    float wrap_ndotl = clamp((dot(n, key_dir) + 0.45) / 1.45, 0.0, 1.0);
    float fill_ndotl = max(dot(n, normalize(vec3(-0.55, 0.20, 0.80))), 0.0) * 0.22;
    float hemi = mix(0.84, 1.08, n.y * 0.5 + 0.5);

    // Subtle cotton cloth Fresnel sheen along grazing edges and fold ridges.
    float ndotv = clamp(dot(n, view_dir), 0.0, 1.0);
    float sheen = pow(1.0 - ndotv, 2.6) * 0.14;

    // Gentle fabric grain using UVs (avoids visible moire while keeping in_uv active for Phase 5).
    float grain = 0.992 + 0.008 * fract(sin(dot(floor(v_uv * 220.0), vec2(12.9898, 78.233))) * 43758.5453);

    float back_tint = gl_FrontFacing ? 1.0 : 0.62;
    float exposure = clamp(0.55 + 0.78 * u_brightness, 0.42, 1.22);
    float diffuse = (0.32 + 0.62 * wrap_ndotl + fill_ndotl) * hemi * back_tint * grain;

    vec3 lit = (u_color * diffuse + vec3(sheen * back_tint)) * u_ambient_tint * exposure;
    frag_color = vec4(clamp(lit, 0.0, 1.0), u_alpha);
}
