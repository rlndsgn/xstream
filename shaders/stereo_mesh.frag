#version 450

// Ultra-Fast 1-Fetch-Per-Pixel Stereo Mesh Fragment Shader (~25x fewer GPU texture fetches than POM!).
// Samples zero-copy YCbCr AHardwareBuffer video directly onto the 3D displaced triangle mesh
// with exact IEC 61966-2-1 sRGB -> Linear conversion for VK_FORMAT_R8G8B8A8_SRGB OpenXR swapchains.

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_video;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;
    float convergence;
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI 3D Displaced Mesh
    float inv_w;
    float inv_h;
    float srgb_out;    // 1.0 when rendering into VK_FORMAT_R8G8B8A8_SRGB
    float _pad;
} pc;

vec3 srgb_to_linear(vec3 c) {
    vec3 clamped = clamp(c, 0.0, 1.0);
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((clamped + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), clamped));
}

void main() {
    vec2 uv = v_uv;
    // Mode 1: Native Side-by-Side (SBS) 3D
    if (pc.mode > 0.5 && pc.mode < 1.5) {
        float base_x = (pc.eye_sign > 0.0) ? 0.5 : 0.0;
        uv = vec2(base_x + v_uv.x * 0.5, v_uv.y);
    }
    vec3 rgb = texture(u_video, clamp(uv, vec2(0.0005), vec2(0.9995))).rgb;
    vec3 out_rgb = (pc.srgb_out > 0.5) ? srgb_to_linear(rgb) : clamp(rgb, 0.0, 1.0);
    out_color = vec4(out_rgb, 1.0);
}
