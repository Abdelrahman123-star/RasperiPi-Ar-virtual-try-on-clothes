#version 330 core

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_brightness;
uniform vec3 u_light_dir;

in vec3 v_normal;

out vec4 frag_color;

void main() {
    vec3 n = normalize(v_normal);
    float ndotl = max(dot(n, normalize(u_light_dir)), 0.0);
    float ambient = 0.35;
    float shade = (ambient + 0.65 * ndotl) * clamp(0.45 + 0.9 * u_brightness, 0.35, 1.25);
    frag_color = vec4(u_color * shade, u_alpha);
}

