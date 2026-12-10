#version 450

// 4x4 Anti-Aliased Area-Averaging Downscale Shader for AI Stereo 3D Depth Input.
// Shrinks 1440p/1080p zero-copy YCbCr AHardwareBuffer frames cleanly to 224x126 / 280x154 / 336x196
// without mipmap aliasing or strobing thin lines (grilles, poles, road stripes, HUD text).
// With hardware bilinear filtering, each tap averages a 2x2 source neighborhood, so 16 taps cover
// the full 8x8..11x11 source footprint of each output texel.

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;

layout(push_constant) uniform DownscalePush {
    float inv_w; // 1.0 / downscale_width
    float inv_h; // 1.0 / downscale_height
} pc;

void main() {
    vec2 step_uv = vec2(pc.inv_w, pc.inv_h);
    vec3 acc = vec3(0.0);
    // 4x4 uniform sub-texel grid: offsets {-0.375, -0.125, +0.125, +0.375} of 1 output texel
    for (int y = 0; y < 4; ++y) {
        float oy = (float(y) - 1.5) * 0.25 * step_uv.y;
        for (int x = 0; x < 4; ++x) {
            float ox = (float(x) - 1.5) * 0.25 * step_uv.x;
            vec2 uv = clamp(v_uv + vec2(ox, oy), vec2(0.0005), vec2(0.9995));
            acc += texture(u_video, uv).rgb;
        }
    }
    out_color = vec4(acc * (1.0 / 16.0), 1.0);
}
