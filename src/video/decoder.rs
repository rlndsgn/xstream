use anyhow::{Result, anyhow, bail};
use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::time::Instant;
use tracing::warn;

#[repr(C)]
struct XbVideoDecoder {
    _private: [u8; 0],
}

#[repr(C)]
struct XbDecodedFrame {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XbDrmPrimePlane {
    pub object_index: i32,
    pub offset: u32,
    pub pitch: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XbDrmPrimeLayer {
    pub format: u32,
    pub num_planes: u32,
    pub planes: [XbDrmPrimePlane; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XbDrmPrimeObject {
    pub fd: i32,
    pub size: u32,
    pub modifier: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XbDrmPrimeInfo {
    pub va_surface_id: u32,
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub num_objects: u32,
    pub objects: [XbDrmPrimeObject; 4],
    pub num_layers: u32,
    pub layers: [XbDrmPrimeLayer; 4],
    pub color_range_full: i32,
    pub color_space_bt709: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct XbNv12PlanesRaw {
    width: u32,
    height: u32,
    y_ptr: *const u8,
    y_stride: u32,
    uv_ptr: *const u8,
    uv_stride: u32,
    is_yuv420p: i32,
    u_ptr: *const u8,
    u_stride: u32,
    v_ptr: *const u8,
    v_stride: u32,
}

impl Default for XbNv12PlanesRaw {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            y_ptr: ptr::null(),
            y_stride: 0,
            uv_ptr: ptr::null(),
            uv_stride: 0,
            is_yuv420p: 0,
            u_ptr: ptr::null(),
            u_stride: 0,
            v_ptr: ptr::null(),
            v_stride: 0,
        }
    }
}

unsafe extern "C" {
    fn xb_video_decoder_create(
        drm_render_node: *const c_char,
        allow_sw_fallback: i32,
        out_backend: *mut i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut XbVideoDecoder;

    fn xb_video_decoder_destroy(dec: *mut XbVideoDecoder);

    fn xb_video_decoder_flush(dec: *mut XbVideoDecoder);

    fn xb_video_decoder_set_async_vaapi_sync(dec: *mut XbVideoDecoder, enabled: i32);

    fn xb_video_decoder_decode(
        dec: *mut XbVideoDecoder,
        data: *const u8,
        len: usize,
        padded_len: usize,
        pts: i64,
        out_frame: *mut *mut XbDecodedFrame,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_decoded_frame_free(frame: *mut XbDecodedFrame);

    fn xb_decoded_frame_dimensions(
        frame: *const XbDecodedFrame,
        out_width: *mut u32,
        out_height: *mut u32,
    );

    fn xb_decoded_frame_is_vaapi(frame: *const XbDecodedFrame) -> i32;

    fn xb_decoded_frame_va_surface_id(frame: *const XbDecodedFrame) -> u32;

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn xb_decoded_frame_va_sync(frame: *mut XbDecodedFrame) -> i32;

    fn xb_decoded_frame_vcn_was_busy(frame: *const XbDecodedFrame) -> i32;

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn xb_dmabuf_export_sync_file(dmabuf_fd: i32) -> i32;

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn xb_decoded_frame_export_drm_prime(
        frame: *mut XbDecodedFrame,
        out_info: *mut XbDrmPrimeInfo,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_decoded_frame_lock_nv12(
        frame: *mut XbDecodedFrame,
        out_planes: *mut XbNv12PlanesRaw,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_decoded_frame_unlock_nv12(frame: *mut XbDecodedFrame);

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn xb_decoded_frame_cv_pixel_buffer(frame: *const XbDecodedFrame) -> *mut std::ffi::c_void;

    #[cfg(target_os = "android")]
    fn xb_decoded_frame_ahardware_buffer(frame: *const XbDecodedFrame) -> *mut std::ffi::c_void;

    #[cfg(target_os = "android")]
    fn xb_decoded_frame_ahb_id(frame: *const XbDecodedFrame) -> u64;

    #[cfg(target_os = "android")]
    fn xb_decoded_frame_take_ahb_fence(frame: *mut XbDecodedFrame) -> i32;
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn close(fd: i32) -> i32;
}

/// Active hardware or fallback H.264 decode backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeBackend {
    VaapiZeroCopy,
    VideoToolboxHw,
    MediaCodecZeroCopy,
    SoftwareFallback,
}

impl DecodeBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::VaapiZeroCopy => "VA-API ZERO-COPY",
            Self::VideoToolboxHw => "VideoToolbox DIRECT",
            Self::MediaCodecZeroCopy => "MediaCodec 0-COPY",
            Self::SoftwareFallback => "SOFTWARE FALLBACK (WARNING!)",
        }
    }

    pub fn is_hardware(self) -> bool {
        !matches!(self, Self::SoftwareFallback)
    }
}

/// Low-latency FFmpeg `libavcodec` H.264 hardware decoder (VA-API on Linux, VideoToolbox on macOS).
pub struct VideoDecoder {
    raw: *mut XbVideoDecoder,
    backend: DecodeBackend,
}

// SAFETY: `VideoDecoder` owns its `AVCodecContext` exclusively and is never shared concurrently.
unsafe impl Send for VideoDecoder {}

impl VideoDecoder {
    pub fn new(drm_render_node: Option<&str>, allow_sw_fallback: bool) -> Result<Self> {
        let c_node = drm_render_node.map(CString::new).transpose()?;
        let node_ptr = c_node.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let mut backend_raw: i32 = 0;
        let mut err_buf = [0 as c_char; 512];

        let raw = unsafe {
            xb_video_decoder_create(
                node_ptr,
                i32::from(allow_sw_fallback),
                &mut backend_raw,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if raw.is_null() {
            let msg = c_err_to_string(&err_buf);
            bail!("Failed to initialize H.264 hardware decoder: {msg}");
        }

        let backend = match backend_raw {
            1 => DecodeBackend::VaapiZeroCopy,
            2 => DecodeBackend::VideoToolboxHw,
            4 => DecodeBackend::MediaCodecZeroCopy,
            _ => DecodeBackend::SoftwareFallback,
        };

        if !backend.is_hardware() {
            let hw_err = c_err_to_string(&err_buf);
            warn!(
                "VIDEO DECODE WARNING: Hardware H.264 decode unavailable ({hw_err}); fell back to CPU software decode!"
            );
        }

        Ok(Self { raw, backend })
    }

    pub fn backend(&self) -> DecodeBackend {
        self.backend
    }

    pub fn flush(&mut self) {
        unsafe { xb_video_decoder_flush(self.raw) };
    }

    /// Enables or disables asynchronous VA-API GPU-to-GPU sync (skips CPU `vaSyncSurface()`
    /// in favor of `vaQuerySurfaceStatus()` + DMA-BUF `sync_file` -> Vulkan semaphore).
    pub fn set_async_vaapi_sync(&mut self, enabled: bool) {
        unsafe { xb_video_decoder_set_async_vaapi_sync(self.raw, i32::from(enabled)) };
    }

    /// Decodes one complete Annex-B Access Unit. Returns `Ok(Some(frame))` when a frame is ready.
    ///
    /// When `annex_b_padded.len() >= payload_len + 64` (with trailing zero bytes appended by
    /// `H264Depacketizer`), `libavcodec` decodes directly from `annex_b_padded` with zero `memcpy`.
    pub fn decode_access_unit(
        &mut self,
        annex_b_padded: &[u8],
        payload_len: usize,
        rtp_timestamp: u32,
        is_keyframe: bool,
        first_packet_at: Instant,
        assembled_at: Instant,
    ) -> Result<Option<DecodedFrame>> {
        let started = Instant::now();
        let mut frame_ptr: *mut XbDecodedFrame = ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let clamped_len = payload_len.min(annex_b_padded.len());

        let ret = unsafe {
            xb_video_decoder_decode(
                self.raw,
                annex_b_padded.as_ptr(),
                clamped_len,
                annex_b_padded.len(),
                i64::from(rtp_timestamp),
                &mut frame_ptr,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if ret < 0 {
            let msg = c_err_to_string(&err_buf);
            return Err(anyhow!("H.264 decode error: {msg}"));
        }
        if ret == 0 || frame_ptr.is_null() {
            return Ok(None);
        }

        let mut width = 0u32;
        let mut height = 0u32;
        unsafe { xb_decoded_frame_dimensions(frame_ptr, &mut width, &mut height) };
        let decoded_at = Instant::now();

        Ok(Some(DecodedFrame {
            raw: frame_ptr,
            width,
            height,
            rtp_timestamp,
            is_keyframe,
            au_bytes: clamped_len,
            au_gap_us: 0,
            first_packet_at,
            assembled_at,
            decoded_at,
            decode_us: decoded_at.saturating_duration_since(started).as_micros() as u64,
        }))
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { xb_video_decoder_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Owned hardware (or fallback) decoded frame holding its underlying `AVFrame` reference.
///
/// Dropping `DecodedFrame` releases its `VASurfaceID` / `CVPixelBuffer` back to the decoder pool.
pub struct DecodedFrame {
    raw: *mut XbDecodedFrame,
    pub width: u32,
    pub height: u32,
    pub rtp_timestamp: u32,
    pub is_keyframe: bool,
    pub au_bytes: usize,
    pub au_gap_us: u64,
    pub first_packet_at: Instant,
    pub assembled_at: Instant,
    pub decoded_at: Instant,
    pub decode_us: u64,
}

// SAFETY: `AVFrame` holds thread-safe refcounted hardware buffers (`AVBufferRef` / `CVBufferRetain`)
// and `DecodedFrame` enforces exclusive ownership via `&mut self` / `Drop`.
unsafe impl Send for DecodedFrame {}

impl DecodedFrame {
    pub fn is_vaapi(&self) -> bool {
        unsafe { xb_decoded_frame_is_vaapi(self.raw) != 0 }
    }

    pub fn va_surface_id(&self) -> Option<u32> {
        let id = unsafe { xb_decoded_frame_va_surface_id(self.raw) };
        if id != 0 { Some(id) } else { None }
    }

    /// Returns `true` if `vaQuerySurfaceStatus()` reported `VASurfaceRendering` at handoff time,
    /// confirming AMD VCN was still decoding asynchronously when handed to Vulkan.
    pub fn vcn_was_busy(&self) -> bool {
        unsafe { xb_decoded_frame_vcn_was_busy(self.raw) != 0 }
    }

    /// Synchronously waits for VA-API hardware decode completion on CPU (`vaSyncSurface`).
    /// Used as a safe runtime fallback if kernel DMA-BUF `sync_file` export is unavailable.
    #[cfg(target_os = "linux")]
    pub fn va_sync_surface(&self) -> bool {
        unsafe { xb_decoded_frame_va_sync(self.raw) != 0 }
    }

    /// Exports this Linux VA-API surface as zero-copy `DRM_PRIME_2` `DMA-BUF` file descriptors.
    #[cfg(target_os = "linux")]
    pub fn export_drm_prime(&mut self) -> Result<DrmPrimeSurface> {
        let mut info = XbDrmPrimeInfo::default();
        let mut err_buf = [0 as c_char; 512];
        let ret = unsafe {
            xb_decoded_frame_export_drm_prime(
                self.raw,
                &mut info,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ret < 0 {
            bail!("{}", c_err_to_string(&err_buf));
        }
        Ok(DrmPrimeSurface { info })
    }

    /// Returns the underlying `CVPixelBufferRef` on macOS VideoToolbox frames for 0-copy Metal
    /// presentation via `CVMetalTextureCache`.
    #[cfg(target_os = "macos")]
    pub fn cv_pixel_buffer(&self) -> Option<*mut std::ffi::c_void> {
        let p = unsafe { xb_decoded_frame_cv_pixel_buffer(self.raw) };
        if p.is_null() { None } else { Some(p) }
    }

    /// Returns the underlying `AHardwareBuffer*` on Android MediaCodec frames for 0-copy Vulkan
    /// presentation via `VK_ANDROID_external_memory_android_hardware_buffer`.
    #[cfg(target_os = "android")]
    pub fn ahardware_buffer(&self) -> Option<*mut std::ffi::c_void> {
        let p = unsafe { xb_decoded_frame_ahardware_buffer(self.raw) };
        if p.is_null() { None } else { Some(p) }
    }

    /// Returns the stable 64-bit `AHardwareBuffer_getId()` on Android API 31+ (Quest 3) for
    /// zero-allocation Vulkan image/memory caching.
    #[cfg(target_os = "android")]
    pub fn ahardware_buffer_id(&self) -> Option<u64> {
        let id = unsafe { xb_decoded_frame_ahb_id(self.raw) };
        if id != 0 { Some(id) } else { None }
    }

    /// Transfers ownership of the Android `acquireFenceFd` (`sync_file`) for true GPU-to-GPU
    /// Qualcomm Venus -> Adreno Vulkan synchronization via `VK_KHR_external_semaphore_fd`.
    #[cfg(target_os = "android")]
    pub fn take_ahb_acquire_fence(&self) -> Option<i32> {
        let fd = unsafe { xb_decoded_frame_take_ahb_fence(self.raw) };
        if fd >= 0 { Some(fd) } else { None }
    }

    /// Locks NV12 (or fallback YUV420P) planes for presentation on macOS / SDL2 fallback.
    pub fn lock_planes(&mut self) -> Result<LockedVideoPlanes<'_>> {
        let mut raw_planes = XbNv12PlanesRaw::default();
        let mut err_buf = [0 as c_char; 512];
        let ret = unsafe {
            xb_decoded_frame_lock_nv12(
                self.raw,
                &mut raw_planes,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ret < 0 {
            bail!("{}", c_err_to_string(&err_buf));
        }
        Ok(LockedVideoPlanes {
            frame: self,
            raw: raw_planes,
        })
    }
}

impl Drop for DecodedFrame {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { xb_decoded_frame_free(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Borrowed pixel planes returned while a frame (`CVPixelBuffer` or SW `AVFrame`) is locked.
pub enum PlaneFormat<'a> {
    Nv12 {
        y: &'a [u8],
        y_pitch: usize,
        uv: &'a [u8],
        uv_pitch: usize,
    },
    Yuv420p {
        y: &'a [u8],
        y_pitch: usize,
        u: &'a [u8],
        u_pitch: usize,
        v: &'a [u8],
        v_pitch: usize,
    },
}

pub struct LockedVideoPlanes<'a> {
    frame: &'a mut DecodedFrame,
    raw: XbNv12PlanesRaw,
}

impl<'a> LockedVideoPlanes<'a> {
    pub fn width(&self) -> u32 {
        self.raw.width
    }

    pub fn height(&self) -> u32 {
        self.raw.height
    }

    pub fn planes(&self) -> PlaneFormat<'_> {
        let h = self.raw.height as usize;
        let chroma_h = h.div_ceil(2);
        if self.raw.is_yuv420p != 0 {
            let y_pitch = self.raw.y_stride as usize;
            let u_pitch = self.raw.u_stride as usize;
            let v_pitch = self.raw.v_stride as usize;
            unsafe {
                PlaneFormat::Yuv420p {
                    y: std::slice::from_raw_parts(self.raw.y_ptr, y_pitch * h),
                    y_pitch,
                    u: std::slice::from_raw_parts(self.raw.u_ptr, u_pitch * chroma_h),
                    u_pitch,
                    v: std::slice::from_raw_parts(self.raw.v_ptr, v_pitch * chroma_h),
                    v_pitch,
                }
            }
        } else {
            let y_pitch = self.raw.y_stride as usize;
            let uv_pitch = self.raw.uv_stride as usize;
            unsafe {
                PlaneFormat::Nv12 {
                    y: std::slice::from_raw_parts(self.raw.y_ptr, y_pitch * h),
                    y_pitch,
                    uv: std::slice::from_raw_parts(self.raw.uv_ptr, uv_pitch * chroma_h),
                    uv_pitch,
                }
            }
        }
    }
}

impl Drop for LockedVideoPlanes<'_> {
    fn drop(&mut self) {
        unsafe { xb_decoded_frame_unlock_nv12(self.frame.raw) };
    }
}

/// Owned `DRM_PRIME_2` descriptor on Linux. Automatically closes any fds not transferred to Vulkan.
#[cfg(target_os = "linux")]
pub struct DrmPrimeSurface {
    pub info: XbDrmPrimeInfo,
}

#[cfg(target_os = "linux")]
impl DrmPrimeSurface {
    /// Transfers ownership of object `idx`'s DMA-BUF fd to Vulkan (`vkAllocateMemory`).
    pub fn take_fd(&mut self, idx: usize) -> Option<i32> {
        if idx < self.info.num_objects as usize {
            let fd = self.info.objects[idx].fd;
            if fd >= 0 {
                self.info.objects[idx].fd = -1;
                return Some(fd);
            }
        }
        None
    }
}

#[cfg(target_os = "linux")]
impl Drop for DrmPrimeSurface {
    fn drop(&mut self) {
        for i in 0..self.info.num_objects as usize {
            let fd = self.info.objects[i].fd;
            if fd >= 0 {
                unsafe { close(fd) };
                self.info.objects[i].fd = -1;
            }
        }
    }
}

/// Exports a Linux `sync_file` fd representing pending write fences (AMD VCN decode) on a cached
/// DMA-BUF fd via `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`DMA_BUF_SYNC_READ`).
#[cfg(target_os = "linux")]
pub fn export_dmabuf_sync_file(dmabuf_fd: i32) -> Option<i32> {
    let fd = unsafe { xb_dmabuf_export_sync_file(dmabuf_fd) };
    if fd >= 0 { Some(fd) } else { None }
}

fn c_err_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initializes_hardware_h264_decoder() {
        let dec = VideoDecoder::new(None, true).expect("H.264 decoder should initialize");
        let _backend = dec.backend();
        #[cfg(target_os = "macos")]
        assert_eq!(_backend, DecodeBackend::VideoToolboxHw);
    }
}
