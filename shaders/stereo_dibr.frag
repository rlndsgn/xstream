#version 450

// Single-pass Zero-Copy Vulkan Watertight Stereo Parallax Occlusion Mapping (Stereo POM)
// + Native SBS Fragment Shader for Meta Quest 3.
//
// Modes (pc.mode):
//   0 = 2D passthrough (direct 1:1 1440p sample)
//   1 = Native Side-by-Side (SBS) 3D (left eye = [0..0.5], right eye = [0.5..1.0])
//   2 = AI Stereo 3D via continuous 24-step front-to-back Stereo POM raymarch
//       (physically correct crossed/uncrossed disparity, zero multi-copy edge ghosting!)

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;
layout(set = 1, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;    // calibrated cinema IPD parallax in UV units (0.008 / 0.014 / 0.022)
    float convergence; // zero-parallax screen plane depth [0..1] (0.62 = comfortable window-into-world)
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI Stereo POM
    float inv_w;       // 1.0 / depth_width  (1/224)
    float inv_h;       // 1.0 / depth_height (1/126)
    float srgb_out;    // 1.0 when rendering into VK_FORMAT_R8G8B8A8_SRGB
    float _pad;
} pc;

// Exact IEC 61966-2-1 sRGB -> Linear conversion to avoid double-gamma washout on SRGB swapchains.
vec3 srgb_to_linear(vec3 c) {
    vec3 clamped = clamp(c, 0.0, 1.0);
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((clamped + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), clamped));
}

vec4 finalize_color(vec3 rgb) {
    vec3 out_rgb = (pc.srgb_out > 0.5) ? srgb_to_linear(rgb) : clamp(rgb, 0.0, 1.0);
    return vec4(out_rgb, 1.0);
}

// Smooth 5-tap depth heightfield sample (prevents stair-stepping along car silhouettes).
float sample_height(vec2 uv) {
    vec2 c = clamp(uv, vec2(0.001), vec2(0.999));
    float d0 = texture(u_depth, c).r * 0.40;
    float d1 = texture(u_depth, clamp(c + vec2( pc.inv_w, 0.0), vec2(0.001), vec2(0.999))).r * 0.15;
    float d2 = texture(u_depth, clamp(c + vec2(-pc.inv_w, 0.0), vec2(0.001), vec2(0.999))).r * 0.15;
    float d3 = texture(u_depth, clamp(c + vec2(0.0,  pc.inv_h), vec2(0.001), vec2(0.999))).r * 0.15;
    float d4 = texture(u_depth, clamp(c + vec2(0.0, -pc.inv_h), vec2(0.001), vec2(0.999))).r * 0.15;
    return d0 + d1 + d2 + d3 + d4;
}

void main() {
    // Mode 0: Crisp 1:1 1440p 2D
    if (pc.mode < 0.5) {
        out_color = finalize_color(texture(u_video, v_uv).rgb);
        return;
    }

    // Mode 1: Native Side-by-Side (SBS) 3D
    if (pc.mode < 1.5) {
        float base_x = (pc.eye_sign > 0.0) ? 0.5 : 0.0;
        vec2 sbs_uv = vec2(base_x + v_uv.x * 0.5, v_uv.y);
        out_color = finalize_color(texture(u_video, sbs_uv).rgb);
        return;
    }

    // Mode 2: Watertight 24-step Front-to-Back Stereo Parallax Occlusion Mapping (Stereo POM).
    //
    // Physically verified stereo geometry:
    //   - Near object (depth = 1.0 > convergence): crossed disparity (pops out toward viewer)
    //     -> Left eye (eye_sign = -1) sees it shifted RIGHT on screen -> samples LEFT  (x_src = v_uv.x - d)
    //     -> Right eye (eye_sign = +1) sees it shifted LEFT on screen -> samples RIGHT (x_src = v_uv.x + d)
    //   - Far object (depth = 0.0 < convergence): uncrossed disparity (recedes deep into screen)
    //     -> Left eye samples RIGHT, Right eye samples LEFT.
    //   Unified exact formula: x_src(z) = v_uv.x + eye_sign * (z - convergence) * max_shift.
    //
    // Marching z monotonically from 1.0 (front) -> 0.0 (back) guarantees a single smooth, watertight
    // first crossing with the sculpted 3D surface — ZERO multi-copy edge echoes and ZERO holes!
    float edge_fade = smoothstep(0.0, 0.04, v_uv.x) * smoothstep(0.0, 0.04, 1.0 - v_uv.x);
    float max_shift = pc.strength * edge_fade;

    const int STEPS = 24;
    float z_prev = 1.0;
    float x_prev = v_uv.x + pc.eye_sign * (z_prev - pc.convergence) * max_shift;
    float h_prev = sample_height(vec2(x_prev, v_uv.y));
    float hit_x = x_prev;
    bool hit = (h_prev >= z_prev);

    if (!hit) {
        for (int i = 1; i <= STEPS; ++i) {
            float z_cur = 1.0 - (float(i) / float(STEPS));
            float x_cur = v_uv.x + pc.eye_sign * (z_cur - pc.convergence) * max_shift;
            float h_cur = sample_height(vec2(x_cur, v_uv.y));

            if (h_cur >= z_cur) {
                // Exact linear interpolation of the continuous heightfield intersection
                float diff_prev = z_prev - h_prev;
                float diff_cur  = z_cur  - h_cur;
                float frac = clamp(diff_prev / max(diff_prev - diff_cur, 1e-5), 0.0, 1.0);
                hit_x = mix(x_prev, x_cur, frac);
                hit = true;
                break;
            }
            z_prev = z_cur;
            x_prev = x_cur;
            h_prev = h_cur;
        }
    }

    if (!hit) {
        hit_x = x_prev;
    }

    vec2 final_uv = clamp(vec2(hit_x, v_uv.y), vec2(0.001), vec2(0.999));
    out_color = finalize_color(texture(u_video, final_uv).rgb);
}
