#version 450

// Single-pass Zero-Copy Vulkan Stereoscopic 3D DIBR + Native SBS Fragment Shader for Meta Quest 3.
//
// Modes (pc.mode):
//   0 = 2D passthrough (direct full-frame sample)
//   1 = Native Side-by-Side (SBS) 3D (left eye = [0..0.5], right eye = [0.5..1.0])
//   2 = AI Stereo 3D (Depth Anything V2 Small INT8 depth map + edge-aware joint bilateral filter
//       + reverse-ray epipolar disocclusion search + comfort HUD convergence clamping)

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;
layout(set = 1, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;    // max parallax in UV units (e.g. 0.008 subtle, 0.015 medium, 0.023 strong)
    float convergence; // zero-parallax screen plane depth [0..1] (0.45 = comfortable pop-out + depth)
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI DIBR
    float inv_w;       // 1.0 / depth_width  (1/224)
    float inv_h;       // 1.0 / depth_height (1/126)
} pc;

float luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

// 5-tap edge-aware joint bilateral filter locks low-res (224x126) AI depth boundaries tightly
// onto razor-sharp 1440p video edges (stops haloing around characters, cars, & UI!).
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
        // Tight color-edge weight: drops rapidly across high-contrast object borders
        float w = exp(-dl * dl * 28.0) * 0.65;
        d_sum += texture(u_depth, suv).r * w;
        w_sum += w;
    }
    return d_sum / w_sum;
}

void main() {
    // Mode 0: Crisp 2D full-frame
    if (pc.mode < 0.5) {
        out_color = vec4(texture(u_video, v_uv).rgb, 1.0);
        return;
    }

    // Mode 1: Native Side-by-Side (SBS) 3D
    if (pc.mode < 1.5) {
        float base_x = (pc.eye_sign > 0.0) ? 0.5 : 0.0;
        vec2 sbs_uv = vec2(base_x + v_uv.x * 0.5, v_uv.y);
        out_color = vec4(texture(u_video, sbs_uv).rgb, 1.0);
        return;
    }

    // Mode 2: AI Stereo 3D DIBR with epipolar foreground-occlusion search & disocclusion fill.
    // Smoothly taper parallax near left/right screen edges (outer 3.5%) so the screen border
    // stays cleanly anchored with zero window-violation eye strain.
    float edge_fade = smoothstep(0.0, 0.035, v_uv.x) * smoothstep(0.0, 0.035, 1.0 - v_uv.x);
    float max_shift = pc.strength * edge_fade;

    // Gentle comfort clamp on extreme foreground pop-out (protects crosshairs & close HUD)
    float center_d = clamp(sample_bilateral_depth(v_uv), 0.0, 0.92);

    // Reverse-ray search along the epipolar line: check candidate source pixels that could
    // project onto v_uv. Prefer the nearest (highest depth) consistent surface so foreground
    // objects cleanly occlude background instead of rubber-sheeting.
    float best_depth = -1.0;
    vec2 best_uv = v_uv;
    float min_bg_depth = center_d;
    vec2 bg_uv = v_uv;

    const int STEPS = 6;
    for (int i = 0; i <= STEPS; ++i) {
        float t = float(i) / float(STEPS);
        // Test candidate parallax offsets spanning [-convergence .. (1-convergence)]
        float disp = mix(-pc.convergence, 0.92 - pc.convergence, t) * max_shift * pc.eye_sign;
        vec2 cand_uv = clamp(vec2(v_uv.x - disp, v_uv.y), vec2(0.001), vec2(0.999));
        float cand_d = clamp(texture(u_depth, cand_uv).r, 0.0, 0.92);
        float expected_disp = (cand_d - pc.convergence) * max_shift * pc.eye_sign;
        float err = abs((v_uv.x - cand_uv.x) - expected_disp);
        if (err < (max_shift / float(STEPS)) * 1.15 && cand_d > best_depth) {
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
        // Refine with edge-locked bilateral depth at the winning sample
        float refined_d = clamp(sample_bilateral_depth(best_uv), 0.0, 0.92);
        float shift = (refined_d - pc.convergence) * max_shift * pc.eye_sign;
        final_uv = clamp(vec2(v_uv.x - shift, v_uv.y), vec2(0.001), vec2(0.999));
    } else {
        // Disoccluded gap behind a foreground edge -> cleanly fill from neighboring background
        final_uv = bg_uv;
    }

    out_color = vec4(texture(u_video, final_uv).rgb, 1.0);
}
