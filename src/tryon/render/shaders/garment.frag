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
uniform sampler2D u_normal_tex;
uniform float u_has_normal;
uniform sampler2D u_orm_tex;
uniform float u_has_orm;
uniform float u_black_floor;
uniform float u_white_ceil;
uniform float u_frame_seed;

in vec3 v_normal;
in vec3 v_view_pos;
in vec4 v_clip_pos;
in vec2 v_uv;
in float v_ao;

out vec4 frag_color;

vec3 perturb_normal(vec3 geom_n, vec3 view_dir, vec2 uv) {
    vec3 map_n = texture(u_normal_tex, uv).xyz * 2.0 - 1.0;
    map_n.y = -map_n.y;  // match vertically flipped OpenGL upload
    vec3 dp1 = dFdx(-view_dir);
    vec3 dp2 = dFdy(-view_dir);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, geom_n);
    vec3 dp1perp = cross(geom_n, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invmax, B * invmax, geom_n);
    return normalize(TBN * map_n);
}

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
    vec3 geom_n = normalize(gl_FrontFacing ? v_normal : -v_normal);
    vec3 view_dir = normalize(-v_view_pos);
    vec3 n = (u_has_normal > 0.5 && gl_FrontFacing) ? perturb_normal(geom_n, view_dir, v_uv) : geom_n;
    vec3 key_dir = normalize(u_light_dir);
    vec3 fill_dir = normalize(vec3(-key_dir.x * 0.85, 0.20, 0.72));

    // Sample PBR albedo, AO, roughness, and metallic maps when present.
    vec3 albedo = (u_has_tex > 0.5) ? texture(u_albedo_tex, v_uv).rgb : u_color;
    float tex_ao = 1.0;
    float roughness = 0.84;
    float metallic = 0.0;
    if (u_has_orm > 0.5) {
        vec3 orm = texture(u_orm_tex, v_uv).rgb;
        tex_ao = mix(1.0, clamp(orm.r, 0.25, 1.0), 0.75);
        roughness = clamp(orm.g, 0.20, 0.96);
        metallic = clamp(orm.b, 0.0, 1.0);
    }
    float ao = v_ao * tex_ao;

    // Room-direction key light + opposite soft fill + hemisphere sky/floor bounce.
    float ndotl = max(dot(n, key_dir), 0.0);
    float wrap = clamp((dot(n, key_dir) + 0.25) / 1.25, 0.0, 1.0);
    float fill = max(dot(n, fill_dir), 0.0) * 0.22;
    float hemi = mix(0.76, 1.12, n.y * 0.5 + 0.5);

    // Roughness-driven specular highlight (matte cotton vs satin/nylon/zippers) + cloth Fresnel sheen.
    vec3 half_v = normalize(key_dir + view_dir);
    float spec_pow = mix(96.0, 6.0, roughness * roughness);
    float spec_strength = mix(0.22, 0.02, roughness) + 0.32 * metallic;
    float spec = pow(max(dot(n, half_v), 0.0), spec_pow) * spec_strength * ao;
    vec3 spec_tint = mix(vec3(1.0), albedo, metallic);

    float ndotv = clamp(dot(geom_n, view_dir), 0.0, 1.0);
    float sheen = pow(1.0 - ndotv, 2.8) * (0.04 + 0.05 * roughness) * ao;

    // Fine non-repeating micro-grain (kept subtle when normal map already supplies weave detail).
    float grain_amt = (u_has_normal > 0.5) ? 0.004 : 0.012;
    float grain = (1.0 - grain_amt) + grain_amt * fract(sin(dot(floor(v_uv * 260.0), vec2(12.9898, 78.233))) * 43758.5453);

    float back_tint = gl_FrontFacing ? 1.0 : 0.76;
    float exposure = clamp(0.54 + 0.78 * u_brightness, 0.42, 1.22);
    float diffuse_energy = (0.22 + 0.52 * ndotl + 0.20 * wrap + fill) * hemi * ao * back_tint * grain;
    vec3 diffuse_col = albedo * (1.0 - 0.55 * metallic) * diffuse_energy;
    vec3 spec_col = spec_tint * (spec + sheen) * back_tint;

    vec3 lit = (diffuse_col + spec_col) * u_ambient_tint * exposure;

    // Match the webcam's real lifted shadow floor, highlight ceiling, and subtle sensor grain
    // so the 3D garment blends into live video instead of popping out like sterile CGI.
    lit = mix(vec3(u_black_floor), vec3(u_white_ceil), clamp(lit, 0.0, 1.0));
    float cam_noise = fract(sin(dot(gl_FragCoord.xy + vec2(u_frame_seed * 17.3, u_frame_seed * 31.7), vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    lit = clamp(lit + vec3(cam_noise * 0.022), 0.0, 1.0);

    // Soft silhouette edge blending to match natural webcam softness.
    float edge_soft = smoothstep(0.0, 0.16, ndotv);
    frag_color = vec4(lit, u_alpha * mask_alpha * (0.68 + 0.32 * edge_soft));
}
