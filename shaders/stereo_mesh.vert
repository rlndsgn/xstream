#version 450

// True GPU 3D Displaced Stereo Mesh Vertex Shader (240x135 grid = 32,776 vertices, 64,800 triangles).
// Zero vertex buffer needed: computes grid UV directly from gl_VertexIndex, samples the 16-bit
// Domain-Transform-smoothed AI depth heightfield, displaces vertices into true stereoscopic 3D
// space for Left/Right eyes, and writes hardware Z-buffer depth so foreground objects automatically
// occlude the background while staying solid, smoothly curved, and whole!

layout(set = 1, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform StereoPush {
    float eye_sign;    // -1.0 = Left Eye, +1.0 = Right Eye, 0.0 = Mono
    float strength;    // calibrated cinema IPD parallax in UV units (0.008 / 0.014 / 0.022)
    float convergence; // zero-parallax screen plane depth [0..1] (0.62 = comfortable window-into-world)
    float mode;        // 0.0 = 2D, 1.0 = SBS, 2.0 = AI 3D Displaced Mesh
    float inv_w;       // 1.0 / depth_width
    float inv_h;       // 1.0 / depth_height
    float srgb_out;    // 1.0 when rendering into VK_FORMAT_R8G8B8A8_SRGB
    float _pad;
} pc;

layout(location = 0) out vec2 v_uv;

const uint MESH_COLS = 240u;
const uint MESH_ROWS = 135u;
const uint MESH_STRIDE = MESH_COLS + 1u; // 241

void main() {
    uint vid = uint(gl_VertexIndex);
    uint gx = vid % MESH_STRIDE;
    uint gy = vid / MESH_STRIDE;
    vec2 uv = vec2(float(gx) / float(MESH_COLS), float(gy) / float(MESH_ROWS));
    v_uv = uv;

    if (pc.mode > 1.5) {
        float d = textureLod(u_depth, clamp(uv, vec2(0.001), vec2(0.999)), 0.0).r;
        // Lock left/right screen borders smoothly to zero displacement (no black edge gaps!)
        float edge_fade = smoothstep(0.0, 0.04, uv.x) * smoothstep(0.0, 0.04, 1.0 - uv.x);
        // Physically verified forward stereo projection:
        //   Near (d > convergence): Left eye (-1) shifts RIGHT (+), Right eye (+1) shifts LEFT (-) -> pops OUT!
        //   Far  (d < convergence): Left eye (-1) shifts LEFT  (-), Right eye (+1) shifts RIGHT (+) -> recedes IN!
        float x_dest = uv.x - pc.eye_sign * (d - pc.convergence) * pc.strength * edge_fade;
        // Closer objects (higher d) get smaller z_ndc so VK_COMPARE_OP_LESS hardware Z-buffer
        // automatically draws foreground characters/cars cleanly in front of background!
        float z_ndc = clamp(1.0 - d, 0.001, 0.999);
        gl_Position = vec4(x_dest * 2.0 - 1.0, uv.y * 2.0 - 1.0, z_ndc, 1.0);
    } else {
        gl_Position = vec4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.5, 1.0);
    }
}
