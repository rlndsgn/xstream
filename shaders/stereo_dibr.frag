#version 450

// Single-pass Zero-Copy Vulkan Stereoscopic 3D DIBR + Native SBS Fragment Shader for Meta Quest 3.
//
// Modes (pc.mode):
//   0 = 2D passthrough (direct full-frame sample)
//   1 = Native Side-by-Side (SBS) 3D (left eye = [0..0.5], right eye = [0.5..1.0])
//   2 = AI Stereo 3D (Depth Anything V2 Small UINT8 depth map + edge-aware joint bilateral filter
//       + 12-step epipolar parallax occlusion search + disocclusion background fill)

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;
layout(set = 1, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;    // max parallax in UV units (0.014 subtle, 0.024 medium, 0.036 strong)
    float convergence; // zero-parallax screen plane depth [0..1] (0.50 = balanced pop-out + depth)
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI DIBR
    float inv_w;       // 1.0 / depth_width  (1/224)
    float inv_h;       // 1.0 / depth_height (1/126)
    float srgb_out;    // 1.0 when rendering into VK_FORMAT_R8G8B8A8_SRGB (undo hardware double-gamma!)
    float _pad;
} pc;

float luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

// Exact IEC 61966-2-1 sRGB -> Linear conversion.
// VK_KHR_sampler_ycbcr_conversion outputs gamma-encoded Rec.709/sRGB values; converting to linear
// before writing to VK_FORMAT_R8G8B8A8_SRGB prevents double-gamma washout and preserves deep blacks.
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

// 5-tap edge-aware joint bilateral filter locks low-res (224x126) AI depth boundaries tightly
// onto razor-sharp 1440p video edges (prevents fuzzy halos around cars, characters, & foliage).
float sample_bilateral_depth(vec2 uv) {
    float center_l = luma(texture(u_video, uv).rgb);
    float d_sum = texture(u_depth, uv).r;
    float w_sum = 1.0;

    vec2 offsets[4] = vec2[4](
        vec2( pc.inv_w, 0.0),
        vec2(-pc.inv_w, 0.0),
        vec2(0.0,  pc.inv_h),
        vec2(0.0, -pc.inv_h)
    );

    for (int i = 0; i < 4; ++i) {
        vec2 suv = clamp(uv + offsets[i], vec2(0.001), vec2(0.999));
        float sl = luma(texture(u_video, suv).rgb);
        float dl = abs(sl - center_l);
        float w = exp(-dl * dl * 32.0) * 0.70;
        d_sum += texture(u_depth, suv).r * w;
        w_sum += w;
    }
    return smoothstep(0.03, 0.97, d_sum / w_sum);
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

    // Mode 2: AI Stereo 3D DIBR with 12-step epipolar foreground-occlusion search & background fill.
    // Smoothly taper parallax over the outer 3% horizontal border to avoid stereo window violations.
    float edge_fade = smoothstep(0.0, 0.03, v_uv.x) * smoothstep(0.0, 0.03, 1.0 - v_uv.x);
    float max_shift = pc.strength * edge_fade;

    float center_d = sample_bilateral_depth(v_uv);

    // Search along the epipolar horizontal segment for source pixels whose depth projects onto v_uv.
    // Picking the highest consistent depth ensures foreground objects properly occlude background;
    // when a gap is disoccluded behind a foreground edge, we sample the lowest-depth background pixel.
    float best_depth = -1.0;
    vec2 best_uv = v_uv;
    float min_bg_depth = center_d;
    vec2 bg_uv = v_uv;

    const int STEPS = 12;
    float step_tol = (max_shift / float(STEPS)) * 1.35;
    for (int i = 0; i <= STEPS; ++i) {
        float t = float(i) / float(STEPS);
        float disp = mix(-pc.convergence, 1.0 - pc.convergence, t) * max_shift * pc.eye_sign;
        vec2 cand_uv = clamp(vec2(v_uv.x - disp, v_uv.y), vec2(0.001), vec2(0.999));
        float cand_d = smoothstep(0.03, 0.97, texture(u_depth, cand_uv).r);
        float expected_disp = (cand_d - pc.convergence) * max_shift * pc.eye_sign;
        float err = abs((v_uv.x - cand_uv.x) - expected_disp);
        if (err <= step_tol && cand_d > best_depth) {
            best_depth = cand_d;
            best_uv = cand_uv;
        }
        if (cand_d < min_bg_depth) {
            min_bg_depth = cand_d;
            bg_uv = cand_uv;
        }
    }

    vec2 final_uv;
    if (best_depth >= 0.0) {
        // Refine sample position with edge-locked bilateral depth
        float refined_d = sample_bilateral_depth(best_uv);
        float shift = (refined_d - pc.convergence) * max_shift * pc.eye_sign;
        final_uv = clamp(vec2(v_uv.x - shift, v_uv.y), vec2(0.001), vec2(0.999));
    } else {
        // Disoccluded background gap behind foreground edge
        final_uv = bg_uv;
    }

    out_color = finalize_color(texture(u_video, final_uv).rgb);
}
