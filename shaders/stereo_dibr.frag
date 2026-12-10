#version 450

// Single-pass Zero-Copy Vulkan Watertight Stereo Parallax Occlusion Mapping (Stereo POM)
// driven by a 16-bit Pure-Depth-Bilateral-Filtered heightfield.
//
// Modes (pc.mode):
//   0 = 2D passthrough (direct 1:1 1440p sample)
//   1 = Native Side-by-Side (SBS) 3D (left eye = [0..0.5], right eye = [0.5..1.0])
//   2 = AI Stereo 3D (16-bit depth + consistent 24-step watertight POM + 4 binary refinement steps)

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;
layout(set = 1, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;    // calibrated cinema IPD parallax in UV units (0.008 / 0.014 / 0.022)
    float convergence; // zero-parallax screen plane depth [0..1] (0.62 = comfortable window-into-world)
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI Stereo POM
    float inv_w;       // 1.0 / depth_width
    float inv_h;       // 1.0 / depth_height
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

// Single consistent hardware-linear sampler used by BOTH the coarse POM march and binary search
// so the [z_cur, z_prev] bracket invariant is 100% mathematically exact (zero step snaps,
// zero luma-to-depth face warping, ~5x fewer GPU texture fetches!).
float sample_depth(vec2 uv) {
    return texture(u_depth, clamp(uv, vec2(0.001), vec2(0.999))).r;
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

    // Mode 2: Pure Watertight 24-step Front-to-Back Stereo POM + 4 binary-search refinement
    // steps (1/384 effective depth precision). Zero post-POM face-chopping or luma warping!
    float edge_fade = smoothstep(0.0, 0.04, v_uv.x) * smoothstep(0.0, 0.04, 1.0 - v_uv.x);
    float max_shift = pc.strength * edge_fade;

    const int STEPS = 24;
    float z_prev = 1.0;
    float x_prev = v_uv.x + pc.eye_sign * (z_prev - pc.convergence) * max_shift;
    float h_prev = sample_depth(vec2(x_prev, v_uv.y));
    float hit_x = x_prev;
    bool hit = (h_prev >= z_prev);

    if (!hit) {
        for (int i = 1; i <= STEPS; ++i) {
            float z_cur = 1.0 - (float(i) / float(STEPS));
            float x_cur = v_uv.x + pc.eye_sign * (z_cur - pc.convergence) * max_shift;
            float h_cur = sample_depth(vec2(x_cur, v_uv.y));

            if (h_cur >= z_cur) {
                // 4-step exact binary search on the same continuous function (1/384 precision)
                float z_hi = z_prev;
                float z_lo = z_cur;
                for (int b = 0; b < 4; ++b) {
                    float z_mid = 0.5 * (z_hi + z_lo);
                    float x_mid = v_uv.x + pc.eye_sign * (z_mid - pc.convergence) * max_shift;
                    float h_mid = sample_depth(vec2(x_mid, v_uv.y));
                    if (h_mid >= z_mid) {
                        z_lo = z_mid;
                    } else {
                        z_hi = z_mid;
                    }
                }
                float z_hit = 0.5 * (z_hi + z_lo);
                hit_x = v_uv.x + pc.eye_sign * (z_hit - pc.convergence) * max_shift;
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
