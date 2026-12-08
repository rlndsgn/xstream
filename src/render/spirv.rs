//! Minimal, self-contained, spec-compliant SPIR-V 1.0 shader bytecode builders for the
//! Linux/SteamOS Vulkan zero-copy YCbCr presentation pass (zero `shaderc`/`glslc` build deps).

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V 1.0 Opcodes
const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_FSUB: u16 = 131;
const OP_FMUL: u16 = 133;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_AND: u16 = 199;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// SPIR-V 1.0 Enumerants
const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const DIM_2D: u32 = 1;

fn push_op(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = (1 + operands.len()) as u32;
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

fn push_entry_point(out: &mut Vec<u32>, exec_model: u32, fn_id: u32, interfaces: &[u32]) {
    // Entry point literal string "main\0" packed into 2 little-endian u32 words:
    // b"main" = 0x6E69616D, NUL terminator word = 0x00000000
    let main_w0 = u32::from_le_bytes(*b"main");
    let main_w1 = 0u32;
    let count = (1 + 2 + 2 + interfaces.len()) as u32;
    out.push((count << 16) | u32::from(OP_ENTRY_POINT));
    out.push(exec_model);
    out.push(fn_id);
    out.push(main_w0);
    out.push(main_w1);
    out.extend_from_slice(interfaces);
}

/// Fullscreen triangle vertex shader (3 vertices, no vertex buffer):
/// ```glsl
/// #version 450
/// layout(location = 0) out vec2 v_uv;
/// void main() {
///     float x = float((gl_VertexIndex << 1) & 2);
///     float y = float(gl_VertexIndex & 2);
///     v_uv = vec2(x, y);
///     gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
/// }
/// ```
pub fn fullscreen_triangle_vert_spv() -> Vec<u32> {
    let mut w = Vec::with_capacity(128);
    // Result IDs (1..=35, bound = 36)
    const VOID: u32 = 1;
    const FN_TYPE: u32 = 2;
    const MAIN_FN: u32 = 3;
    const ENTRY_LBL: u32 = 4;
    const INT: u32 = 5;
    const FLOAT: u32 = 6;
    const VEC2: u32 = 7;
    const VEC4: u32 = 8;
    const PER_VERTEX: u32 = 9;
    const PTR_OUT_PER_VERTEX: u32 = 10;
    const VAR_OUT_PER_VERTEX: u32 = 11;
    const PTR_OUT_VEC4: u32 = 12;
    const PTR_OUT_VEC2: u32 = 13;
    const VAR_OUT_UV: u32 = 14;
    const PTR_IN_INT: u32 = 15;
    const VAR_IN_VERT_IDX: u32 = 16;

    const INT_0: u32 = 17;
    const INT_1: u32 = 18;
    const INT_2: u32 = 19;
    const FLT_0: u32 = 20;
    const FLT_1: u32 = 21;
    const FLT_2: u32 = 22;

    const V_IDX: u32 = 23;
    const V_SHL: u32 = 24;
    const V_X_INT: u32 = 25;
    const V_Y_INT: u32 = 26;
    const V_X: u32 = 27;
    const V_Y: u32 = 28;
    const V_UV: u32 = 29;
    const V_X2: u32 = 30;
    const V_NDC_X: u32 = 31;
    const V_Y2: u32 = 32;
    const V_NDC_Y: u32 = 33;
    const V_POS: u32 = 34;
    const V_POS_PTR: u32 = 35;
    const BOUND: u32 = 36;

    // Header
    w.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, BOUND, 0]);

    // Capabilities & Memory Model
    push_op(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_op(&mut w, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    // Entry point
    push_entry_point(
        &mut w,
        EXEC_MODEL_VERTEX,
        MAIN_FN,
        &[VAR_OUT_PER_VERTEX, VAR_OUT_UV, VAR_IN_VERT_IDX],
    );

    // Decorations
    push_op(
        &mut w,
        OP_MEMBER_DECORATE,
        &[PER_VERTEX, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    push_op(&mut w, OP_DECORATE, &[PER_VERTEX, DEC_BLOCK]);
    push_op(&mut w, OP_DECORATE, &[VAR_OUT_UV, DEC_LOCATION, 0]);
    push_op(
        &mut w,
        OP_DECORATE,
        &[VAR_IN_VERT_IDX, DEC_BUILTIN, BUILTIN_VERTEX_INDEX],
    );

    // Types & Constants
    push_op(&mut w, OP_TYPE_VOID, &[VOID]);
    push_op(&mut w, OP_TYPE_FUNCTION, &[FN_TYPE, VOID]);
    push_op(&mut w, OP_TYPE_INT, &[INT, 32, 1]);
    push_op(&mut w, OP_TYPE_FLOAT, &[FLOAT, 32]);
    push_op(&mut w, OP_TYPE_VECTOR, &[VEC2, FLOAT, 2]);
    push_op(&mut w, OP_TYPE_VECTOR, &[VEC4, FLOAT, 4]);
    push_op(&mut w, OP_TYPE_STRUCT, &[PER_VERTEX, VEC4]);
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_OUT_PER_VERTEX, SC_OUTPUT, PER_VERTEX]);
    push_op(&mut w, OP_VARIABLE, &[PTR_OUT_PER_VERTEX, VAR_OUT_PER_VERTEX, SC_OUTPUT]);
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_OUT_VEC4, SC_OUTPUT, VEC4]);
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_OUT_VEC2, SC_OUTPUT, VEC2]);
    push_op(&mut w, OP_VARIABLE, &[PTR_OUT_VEC2, VAR_OUT_UV, SC_OUTPUT]);
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_IN_INT, SC_INPUT, INT]);
    push_op(&mut w, OP_VARIABLE, &[PTR_IN_INT, VAR_IN_VERT_IDX, SC_INPUT]);

    push_op(&mut w, OP_CONSTANT, &[INT, INT_0, 0]);
    push_op(&mut w, OP_CONSTANT, &[INT, INT_1, 1]);
    push_op(&mut w, OP_CONSTANT, &[INT, INT_2, 2]);
    push_op(&mut w, OP_CONSTANT, &[FLOAT, FLT_0, 0.0f32.to_bits()]);
    push_op(&mut w, OP_CONSTANT, &[FLOAT, FLT_1, 1.0f32.to_bits()]);
    push_op(&mut w, OP_CONSTANT, &[FLOAT, FLT_2, 2.0f32.to_bits()]);

    // Function main()
    push_op(&mut w, OP_FUNCTION, &[VOID, MAIN_FN, 0, FN_TYPE]);
    push_op(&mut w, OP_LABEL, &[ENTRY_LBL]);

    push_op(&mut w, OP_LOAD, &[INT, V_IDX, VAR_IN_VERT_IDX]);
    push_op(&mut w, OP_SHIFT_LEFT_LOGICAL, &[INT, V_SHL, V_IDX, INT_1]);
    push_op(&mut w, OP_BITWISE_AND, &[INT, V_X_INT, V_SHL, INT_2]);
    push_op(&mut w, OP_BITWISE_AND, &[INT, V_Y_INT, V_IDX, INT_2]);
    push_op(&mut w, OP_CONVERT_S_TO_F, &[FLOAT, V_X, V_X_INT]);
    push_op(&mut w, OP_CONVERT_S_TO_F, &[FLOAT, V_Y, V_Y_INT]);

    // v_uv = vec2(x, y)
    push_op(&mut w, OP_COMPOSITE_CONSTRUCT, &[VEC2, V_UV, V_X, V_Y]);
    push_op(&mut w, OP_STORE, &[VAR_OUT_UV, V_UV]);

    // gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0)
    push_op(&mut w, OP_FMUL, &[FLOAT, V_X2, V_X, FLT_2]);
    push_op(&mut w, OP_FSUB, &[FLOAT, V_NDC_X, V_X2, FLT_1]);
    push_op(&mut w, OP_FMUL, &[FLOAT, V_Y2, V_Y, FLT_2]);
    push_op(&mut w, OP_FSUB, &[FLOAT, V_NDC_Y, V_Y2, FLT_1]);
    push_op(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[VEC4, V_POS, V_NDC_X, V_NDC_Y, FLT_0, FLT_1],
    );
    push_op(
        &mut w,
        OP_ACCESS_CHAIN,
        &[PTR_OUT_VEC4, V_POS_PTR, VAR_OUT_PER_VERTEX, INT_0],
    );
    push_op(&mut w, OP_STORE, &[V_POS_PTR, V_POS]);

    push_op(&mut w, OP_RETURN, &[]);
    push_op(&mut w, OP_FUNCTION_END, &[]);
    w
}

/// Combined-image-sampler YCbCr fragment shader (required by `VK_KHR_sampler_ycbcr_conversion`):
/// ```glsl
/// #version 450
/// layout(set = 0, binding = 0) uniform sampler2D u_video;
/// layout(location = 0) in vec2 v_uv;
/// layout(location = 0) out vec4 o_color;
/// void main() {
///     o_color = texture(u_video, v_uv);
/// }
/// ```
pub fn ycbcr_sample_frag_spv() -> Vec<u32> {
    let mut w = Vec::with_capacity(96);
    const VOID: u32 = 1;
    const FN_TYPE: u32 = 2;
    const MAIN_FN: u32 = 3;
    const ENTRY_LBL: u32 = 4;
    const FLOAT: u32 = 5;
    const VEC2: u32 = 6;
    const VEC4: u32 = 7;
    const IMAGE_2D: u32 = 8;
    const SAMPLED_IMAGE: u32 = 9;
    const PTR_UC_SAMPLED_IMAGE: u32 = 10;
    const VAR_VIDEO: u32 = 11;
    const PTR_IN_VEC2: u32 = 12;
    const VAR_IN_UV: u32 = 13;
    const PTR_OUT_VEC4: u32 = 14;
    const VAR_OUT_COLOR: u32 = 15;
    const V_SAMPLED: u32 = 16;
    const V_UV: u32 = 17;
    const V_COLOR: u32 = 18;
    const BOUND: u32 = 19;

    // Header
    w.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, BOUND, 0]);

    // Capabilities & Memory Model
    push_op(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_op(&mut w, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    // Entry point & Execution Mode
    push_entry_point(
        &mut w,
        EXEC_MODEL_FRAGMENT,
        MAIN_FN,
        &[VAR_IN_UV, VAR_OUT_COLOR],
    );
    push_op(
        &mut w,
        OP_EXECUTION_MODE,
        &[MAIN_FN, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );

    // Decorations
    push_op(&mut w, OP_DECORATE, &[VAR_VIDEO, DEC_DESCRIPTOR_SET, 0]);
    push_op(&mut w, OP_DECORATE, &[VAR_VIDEO, DEC_BINDING, 0]);
    push_op(&mut w, OP_DECORATE, &[VAR_IN_UV, DEC_LOCATION, 0]);
    push_op(&mut w, OP_DECORATE, &[VAR_OUT_COLOR, DEC_LOCATION, 0]);

    // Types & Global Variables
    push_op(&mut w, OP_TYPE_VOID, &[VOID]);
    push_op(&mut w, OP_TYPE_FUNCTION, &[FN_TYPE, VOID]);
    push_op(&mut w, OP_TYPE_FLOAT, &[FLOAT, 32]);
    push_op(&mut w, OP_TYPE_VECTOR, &[VEC2, FLOAT, 2]);
    push_op(&mut w, OP_TYPE_VECTOR, &[VEC4, FLOAT, 4]);
    // OpTypeImage: SampledType=float, Dim=2D, Depth=0, Arrayed=0, MS=0, Sampled=1, Format=Unknown(0)
    push_op(&mut w, OP_TYPE_IMAGE, &[IMAGE_2D, FLOAT, DIM_2D, 0, 0, 0, 1, 0]);
    push_op(&mut w, OP_TYPE_SAMPLED_IMAGE, &[SAMPLED_IMAGE, IMAGE_2D]);
    push_op(
        &mut w,
        OP_TYPE_POINTER,
        &[PTR_UC_SAMPLED_IMAGE, SC_UNIFORM_CONSTANT, SAMPLED_IMAGE],
    );
    push_op(
        &mut w,
        OP_VARIABLE,
        &[PTR_UC_SAMPLED_IMAGE, VAR_VIDEO, SC_UNIFORM_CONSTANT],
    );
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_IN_VEC2, SC_INPUT, VEC2]);
    push_op(&mut w, OP_VARIABLE, &[PTR_IN_VEC2, VAR_IN_UV, SC_INPUT]);
    push_op(&mut w, OP_TYPE_POINTER, &[PTR_OUT_VEC4, SC_OUTPUT, VEC4]);
    push_op(&mut w, OP_VARIABLE, &[PTR_OUT_VEC4, VAR_OUT_COLOR, SC_OUTPUT]);

    // Function main()
    push_op(&mut w, OP_FUNCTION, &[VOID, MAIN_FN, 0, FN_TYPE]);
    push_op(&mut w, OP_LABEL, &[ENTRY_LBL]);

    push_op(&mut w, OP_LOAD, &[SAMPLED_IMAGE, V_SAMPLED, VAR_VIDEO]);
    push_op(&mut w, OP_LOAD, &[VEC2, V_UV, VAR_IN_UV]);
    push_op(
        &mut w,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        &[VEC4, V_COLOR, V_SAMPLED, V_UV],
    );
    push_op(&mut w, OP_STORE, &[VAR_OUT_COLOR, V_COLOR]);

    push_op(&mut w, OP_RETURN, &[]);
    push_op(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_instruction_stream(words: &[u32]) {
        assert!(words.len() >= 5);
        assert_eq!(words[0], SPIRV_MAGIC);
        assert_eq!(words[1], SPIRV_VERSION_1_0);
        assert!(words[3] > 1);
        let mut idx = 5usize;
        while idx < words.len() {
            let count = (words[idx] >> 16) as usize;
            assert!(count >= 1, "invalid zero-length SPIR-V instruction at {idx}");
            assert!(
                idx + count <= words.len(),
                "truncated SPIR-V instruction at {idx}"
            );
            idx += count;
        }
        assert_eq!(idx, words.len());
    }

    #[test]
    fn spirv_vertex_and_fragment_streams_are_well_formed() {
        validate_instruction_stream(&fullscreen_triangle_vert_spv());
        validate_instruction_stream(&ycbcr_sample_frag_spv());
    }
}
