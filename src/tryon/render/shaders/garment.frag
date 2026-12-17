#version 330 core

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_brightness;
uniform vec3 u_ambient_tint;
uniform vec3 u_light_dir;
uniform sampler2D u_person_mask;
uniform float u_use_mask;
uniform sampler2D u_front_mask;  // real arm/hand pixels (from depth)
uniform float u_use_front;
uniform sampler2D u_albedo_tex;
uniform float u_has_tex;
uniform sampler2D u_normal_tex;
uniform float u_has_normal;
uniform sampler2D u_orm_tex;
uniform float u_has_orm;
uniform sampler2D u_env_tex;
uniform float u_has_env;
uniform sampler2D u_light_map;  // blurred room light from the video, 0.5 = the person's average
uniform float u_has_light_map;
uniform sampler2D u_fold_map;  // wrinkles of the real clothes from the video, 0.5 = flat
uniform float u_has_fold_map;
uniform float u_black_floor;
uniform float u_white_ceil;
uniform float u_frame_seed;
uniform vec4 u_bend_factors;  // (l_elbow_bend, r_elbow_bend, l_armpit_fold, r_armpit_fold)
uniform float u_shadow_pass;

in vec3 v_normal;
in vec3 v_view_pos;
in vec4 v_clip_pos;
in vec2 v_uv;
in float v_ao;
in vec3 v_bind_pos;
in vec4 v_crease_weights;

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
    // The inside of a worn garment is filled by the body, so never paint it: the real neck and arms
    // show through the openings instead of the dark inside of the back panel.
    if (!gl_FrontFacing) {
        discard;
    }

    // Optional soft person-mask silhouette clipping (prevents garment spill outside the body).
    float mask_alpha = 1.0;
    if (u_use_mask > 0.5) {
        vec2 ndc = v_clip_pos.xy / max(v_clip_pos.w, 1e-5);
        vec2 screen_uv = clamp(vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), vec2(0.0), vec2(1.0));
        float person_m = texture(u_person_mask, screen_uv).r;
        mask_alpha = smoothstep(0.22, 0.48, person_m);
        if (mask_alpha < 0.05) {
            discard;
        }
    }

    // The depth sensor saw a real arm or hand in front here: leave the video showing.
    if (u_use_front > 0.5) {
        vec2 ndc = v_clip_pos.xy / max(v_clip_pos.w, 1e-5);
        vec2 screen_uv = clamp(vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), vec2(0.0), vec2(1.0));
        mask_alpha *= 1.0 - smoothstep(0.35, 0.65, texture(u_front_mask, screen_uv).r);
        if (mask_alpha < 0.05) {
            discard;
        }
    }

    // Soft skin contact-shadow pre-pass: casts a gentle dark rim around collar, cuffs, and hem.
    if (u_shadow_pass > 0.5) {
        vec3 gn = normalize(v_normal);
        vec3 vd = normalize(-v_view_pos);
        float rim = 1.0 - clamp(dot(gn, vd), 0.0, 1.0);
        float shadow_a = smoothstep(0.25, 0.85, rim) * 0.26 * u_alpha * mask_alpha;
        if (shadow_a < 0.01) {
            discard;
        }
        frag_color = vec4(0.02, 0.02, 0.03, shadow_a);
        return;
    }

    vec3 geom_n = normalize(v_normal);
    vec3 view_dir = normalize(-v_view_pos);
    vec3 n = (u_has_normal > 0.5) ? perturb_normal(geom_n, view_dir, v_uv) : geom_n;
    vec3 key_dir = normalize(u_light_dir);
    vec3 fill_dir = normalize(vec3(-key_dir.x * 0.85, 0.20, 0.72));

    // Sample PBR albedo, AO, roughness, and metallic maps when present.
    vec3 albedo = (u_has_tex > 0.5) ? texture(u_albedo_tex, v_uv, 0.6).rgb : u_color;  // bias: as soft as the camera picture
    float tex_ao = 1.0;
    float roughness = 0.86;
    float metallic = 0.0;
    if (u_has_orm > 0.5) {
        vec3 orm = texture(u_orm_tex, v_uv).rgb;
        tex_ao = mix(1.0, clamp(orm.r, 0.30, 1.0), 0.72);
        // Real fabric rarely drops below ~0.52 roughness (prevents wet-plastic specular blobs).
        roughness = clamp(mix(0.52, 0.96, orm.g), 0.52, 0.96);
        metallic = clamp(orm.b * 0.75, 0.0, 0.75);
    }

    // Dynamic bend-driven wrinkle occlusion at the elbows only. At the armpits it striped short
    // sleeves whenever the arms simply hung down.
    float bend_amt = dot(v_crease_weights.xy, u_bend_factors.xy);
    float crease_wave = 0.5 + 0.5 * sin(v_bind_pos.y * 85.0 + v_bind_pos.x * 45.0);
    float dynamic_wrinkle_ao = 1.0 - clamp(bend_amt * (0.14 + 0.16 * crease_wave), 0.0, 0.32);
    float ao = v_ao * tex_ao * dynamic_wrinkle_ao;

    // Room-direction key light + opposite soft fill + live 16x9 webcam environment IBL bounce.
    // The body under the cloth is modelled as smooth ovals. Lit as they are they read as a pipe, with
    // dark sides and a line wherever two ovals meet, so the big shading uses a much flatter normal and
    // the shape comes from the video instead (light map and fold map below).
    vec3 shade_n = normalize(mix(n, vec3(0.0, 0.0, 1.0), 0.72));
    float ndotl = max(dot(shade_n, key_dir), 0.0);
    float wrap = clamp((dot(shade_n, key_dir) + 0.30) / 1.30, 0.0, 1.0);
    float fill = max(dot(shade_n, fill_dir), 0.0) * 0.24;
    float hemi = mix(0.78, 1.10, shade_n.y * 0.5 + 0.5);

    vec3 env_bounce = u_ambient_tint;
    if (u_has_env > 0.5) {
        vec2 env_uv = vec2(clamp(n.x * 0.45 + 0.5, 0.05, 0.95), clamp(0.5 - n.y * 0.45, 0.05, 0.95));
        vec3 env_sample = texture(u_env_tex, env_uv).rgb;
        float env_lum = max(dot(env_sample, vec3(0.299, 0.587, 0.114)), 0.08);
        // Normalize brightness while preserving real room color tint across shoulders/sides.
        vec3 env_norm = clamp(env_sample / env_lum, 0.65, 1.35);
        env_bounce = mix(u_ambient_tint, env_norm, 0.45);
    }

    // Cloth-calibrated specular (subtle soft fabric sheen, never wet-plastic blobs).
    vec3 half_v = normalize(key_dir + view_dir);
    float spec_pow = mix(36.0, 6.0, roughness * roughness);
    float spec_strength = mix(0.10, 0.015, roughness) + 0.22 * metallic;
    float spec = pow(max(dot(n, half_v), 0.0), spec_pow) * spec_strength * ao;
    vec3 spec_tint = mix(env_bounce, albedo, metallic);

    float ndotv = clamp(dot(geom_n, view_dir), 0.0, 1.0);
    float sheen = pow(1.0 - ndotv, 3.0) * (0.03 + 0.04 * roughness) * ao;

    // Fine non-repeating micro-grain (kept subtle when normal map already supplies weave detail).
    float grain_amt = (u_has_normal > 0.5) ? 0.004 : 0.012;
    float grain = (1.0 - grain_amt) + grain_amt * fract(sin(dot(floor(v_uv * 260.0), vec2(12.9898, 78.233))) * 43758.5453);

    float exposure = clamp(0.56 + 0.76 * u_brightness, 0.44, 1.18);
    float diffuse_energy = (0.24 + 0.50 * ndotl + 0.20 * wrap + fill) * hemi * ao * grain;
    vec3 diffuse_col = albedo * (1.0 - 0.50 * metallic) * diffuse_energy;
    vec3 spec_col = spec_tint * (spec + sheen);

    vec3 lit = (diffuse_col + spec_col) * env_bounce * exposure * 1.38;  // light on flat cloth ~ the photo
    vec2 video_ndc = v_clip_pos.xy / max(v_clip_pos.w, 1e-5);
    vec2 video_uv = clamp(vec2(video_ndc.x * 0.5 + 0.5, 0.5 - video_ndc.y * 0.5), vec2(0.0), vec2(1.0));
    if (u_has_light_map > 0.5) {
        float room = 2.0 * texture(u_light_map, video_uv).r;
        lit *= clamp(mix(1.0, room, 0.55), 0.68, 1.12);
    }
    if (u_has_fold_map > 0.5) {
        float fold = 2.0 * texture(u_fold_map, video_uv).r;
        lit *= clamp(1.0 + (fold - 1.0) * 1.7, 0.80, 1.16);
    }
    // Soft highlight rolloff only: colours below 0.8 stay as photographed.
    vec3 over = max(lit - 0.8, vec3(0.0));
    lit = min(lit, vec3(0.8)) + 0.2 * (1.0 - exp(-over / 0.2));

    // Match the webcam's real lifted shadow floor, highlight ceiling, and subtle sensor grain
    // so the 3D garment blends into live video instead of popping out like sterile CGI.
    lit = mix(vec3(0.2 * u_black_floor), vec3(u_white_ceil), clamp(lit, 0.0, 1.0));
    float cam_noise = fract(sin(dot(gl_FragCoord.xy + vec2(u_frame_seed * 17.3, u_frame_seed * 31.7), vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    lit = clamp(lit + vec3(cam_noise * 0.020), 0.0, 1.0);

    // Opaque garment materials must remain opaque. Earlier versions applied a
    // permanent 0.72 alpha floor, making every jacket and shirt translucent when
    // blending over the camera. Only tracking fade and person-mask clipping may
    // reduce opacity now.
    frag_color = vec4(lit, u_alpha * mask_alpha);
}
