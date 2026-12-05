#version 330 core

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_brightness;
uniform vec3 u_ambient_tint;
uniform vec3 u_light_dir;
uniform sampler2D u_person_mask;
uniform float u_use_mask;
uniform sampler2D u_albedo_tex;
uniform float u_has_tex;

in vec3 v_normal;
in vec3 v_view_pos;
in vec4 v_clip_pos;
in vec2 v_uv;
in float v_ao;

out vec4 frag_color;

void main() {
    // Optional soft person-mask silhouette clipping (prevents garment spill outside the body).
    float mask_alpha = 1.0;
    if (u_use_mask > 0.5) {
        vec2 ndc = v_clip_pos.xy / max(v_clip_pos.w, 1e-5);
        vec2 screen_uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        float person_m = texture(u_person_mask, screen_uv).r;
        mask_alpha = smoothstep(0.15, 0.52, person_m);
        if (mask_alpha < 0.02) {
            discard;
        }
    }

    // Flip normal on interior back-faces (visible inside open collars, cuffs, and hems).
    vec3 n = normalize(gl_FrontFacing ? v_normal : -v_normal);
    vec3 view_dir = normalize(-v_view_pos);
    vec3 key_dir = normalize(u_light_dir);

    // Real 3D directional fold contrast + soft indoor fill + baked fold/armpit AO.
    float ndotl = max(dot(n, key_dir), 0.0);
    float wrap = clamp((dot(n, key_dir) + 0.25) / 1.25, 0.0, 1.0);
    float fill = max(dot(n, normalize(vec3(-0.65, 0.15, 0.74))), 0.0) * 0.20;
    float hemi = mix(0.76, 1.12, n.y * 0.5 + 0.5);

    // Subtle cotton cloth Fresnel sheen on grazing folds.
    float ndotv = clamp(dot(n, view_dir), 0.0, 1.0);
    float sheen = pow(1.0 - ndotv, 2.8) * 0.10 * v_ao;

    // Fine non-repeating cotton micro-grain (also keeps in_uv live for Phase 5 textures).
    float grain = 0.988 + 0.012 * fract(sin(dot(floor(v_uv * 260.0), vec2(12.9898, 78.233))) * 43758.5453);

    // Sample mipmapped fabric texture when attached; fall back to flat u_color otherwise.
    vec3 albedo = (u_has_tex > 0.5) ? texture(u_albedo_tex, v_uv).rgb : u_color;

    float back_tint = gl_FrontFacing ? 1.0 : 0.78;
    float exposure = clamp(0.52 + 0.80 * u_brightness, 0.40, 1.22);
    float diffuse = (0.20 + 0.54 * ndotl + 0.20 * wrap + fill) * hemi * v_ao * back_tint * grain;

    vec3 lit = (albedo * diffuse + vec3(sheen * back_tint)) * u_ambient_tint * exposure;

    // Subtle silhouette anti-aliasing without making shirt edges look transparent.
    float edge_soft = smoothstep(0.0, 0.12, ndotv);
    frag_color = vec4(clamp(lit, 0.0, 1.0), u_alpha * mask_alpha * (0.78 + 0.22 * edge_soft));
}
