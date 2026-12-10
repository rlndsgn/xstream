#version 450

// Single-pass Zero-Copy Vulkan Watertight Stereo Parallax Occlusion Mapping (Stereo POM)
// with 1440p Video-Guided Joint Bilateral Upsampling (JBU) + Subtle Foreground Micro-Relief.
//
// Modes (pc.mode):
//   0 = 2D passthrough (direct 1:1 1440p sample)
//   1 = Native Side-by-Side (SBS) 3D (left eye = [0..0.5], right eye = [0.5..1.0])
//   2 = AI Stereo 3D (16-bit depth heightfield + 1440p edge-guided JBU + 24-step watertight POM)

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

float luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

// 1440p Video-Guided Joint Bilateral Upsampling (JBU) of the 16-bit AI depth map.
// Snaps depth boundaries cleanly to razor-sharp 1440p car silhouettes (spoilers, mirrors, rims)
// without blurring fine details into pillows!
float sample_jbu_height(vec2 uv) {
    vec2 c = clamp(uv, vec2(0.001), vec2(0.999));
    vec3 center_rgb = texture(u_video, c).rgb;
    float d_sum = texture(u_depth, c).r;
    float w_sum = 1.0;

    vec2 step_uv = vec2(pc.inv_w, pc.inv_h);
    vec2 offs[4] = vec2[4](
        vec2( step_uv.x, 0.0),
        vec2(-step_uv.x, 0.0),
        vec2(0.0,  step_uv.y),
        vec2(0.0, -step_uv.y)
    );
    for (int i = 0; i < 4; ++i) {
        vec2 suv = clamp(c + offs[i], vec2(0.001), vec2(0.999));
        vec3 srgb = texture(u_video, suv).rgb;
        vec3 dc = srgb - center_rgb;
        // Tight color-distance Gaussian: drops rapidly across high-contrast object borders
        float w = exp(-dot(dc, dc) * 44.0) * 0.55;
        d_sum += texture(u_depth, suv).r * w;
        w_sum += w;
    }
    return d_sum / w_sum;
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

    // Mode 2: Watertight 24-step Front-to-Back Stereo POM with 1440p JBU edge refinement
    // and subtle foreground micro-relief for smaller car/object details.
    float edge_fade = smoothstep(0.0, 0.04, v_uv.x) * smoothstep(0.0, 0.04, 1.0 - v_uv.x);
    float max_shift = pc.strength * edge_fade;

    const int STEPS = 24;
    float z_prev = 1.0;
    float x_prev = v_uv.x + pc.eye_sign * (z_prev - pc.convergence) * max_shift;
    float h_prev = texture(u_depth, clamp(vec2(x_prev, v_uv.y), vec2(0.001), vec2(0.999))).r;
    float hit_x = x_prev;
    bool hit = (h_prev >= z_prev);

    if (!hit) {
        for (int i = 1; i <= STEPS; ++i) {
            float z_cur = 1.0 - (float(i) / float(STEPS));
            float x_cur = v_uv.x + pc.eye_sign * (z_cur - pc.convergence) * max_shift;
            float h_cur = texture(u_depth, clamp(vec2(x_cur, v_uv.y), vec2(0.001), vec2(0.999))).r;

            if (h_cur >= z_cur) {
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

    // Refine the hit location with 1440p video-guided JBU so fine car contours snap cleanly
    // to full-resolution edges, plus subtle foreground local micro-relief (body lines, grilles, rims).
    vec2 hit_uv = clamp(vec2(hit_x, v_uv.y), vec2(0.001), vec2(0.999));
    float refined_h = sample_jbu_height(hit_uv);

    // Subtle 1440p micro-relief on foreground objects only (zero noise in sky or distant road)
    float fg_mask = smoothstep(0.42, 0.86, refined_h);
    vec2 px2 = vec2(2.0 / 2560.0, 2.0 / 1440.0);
    float lc = luma(texture(u_video, hit_uv).rgb);
    float l_avg = 0.25 * (
        luma(texture(u_video, clamp(hit_uv + vec2( px2.x, 0.0), vec2(0.001), vec2(0.999))).rgb) +
        luma(texture(u_video, clamp(hit_uv + vec2(-px2.x, 0.0), vec2(0.001), vec2(0.999))).rgb) +
        luma(texture(u_video, clamp(hit_uv + vec2(0.0,  px2.y), vec2(0.001), vec2(0.999))).rgb) +
        luma(texture(u_video, clamp(hit_uv + vec2(0.0, -px2.y), vec2(0.001), vec2(0.999))).rgb)
    );
    float micro_relief = clamp((lc - l_avg) * 0.10, -0.020, 0.020) * fg_mask;
    float final_h = clamp(refined_h + micro_relief, 0.0, 1.0);

    // Blend smoothly between watertight POM hit and JBU+micro-relief refined coordinate
    float refined_x = v_uv.x + pc.eye_sign * (final_h - pc.convergence) * max_shift;
    float out_x = mix(hit_x, refined_x, 0.45);

    vec2 final_uv = clamp(vec2(out_x, v_uv.y), vec2(0.001), vec2(0.999));
    out_color = finalize_color(texture(u_video, final_uv).rgb);
}
