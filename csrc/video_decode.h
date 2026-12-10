#ifndef XSTREAM_VIDEO_DECODE_H
#define XSTREAM_VIDEO_DECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbVideoDecoder XbVideoDecoder;
typedef struct XbDecodedFrame XbDecodedFrame;

typedef enum XbDecodeBackend {
    XB_BACKEND_VAAPI_ZEROCOPY = 1,
    XB_BACKEND_VIDEOTOOLBOX_HW = 2,
    XB_BACKEND_SOFTWARE_FALLBACK = 3,
    XB_BACKEND_MEDIACODEC_ZEROCOPY = 4,
} XbDecodeBackend;

typedef struct XbDrmPrimePlane {
    int32_t object_index;
    uint32_t offset;
    uint32_t pitch;
} XbDrmPrimePlane;

typedef struct XbDrmPrimeLayer {
    uint32_t format;
    uint32_t num_planes;
    XbDrmPrimePlane planes[4];
} XbDrmPrimeLayer;

typedef struct XbDrmPrimeObject {
    int32_t fd;
    uint32_t size;
    uint64_t modifier;
} XbDrmPrimeObject;

typedef struct XbDrmPrimeInfo {
    uint32_t va_surface_id;
    uint32_t width;
    uint32_t height;
    uint32_t fourcc;
    uint32_t num_objects;
    XbDrmPrimeObject objects[4];
    uint32_t num_layers;
    XbDrmPrimeLayer layers[4];
    int32_t color_range_full;
    int32_t color_space_bt709;
} XbDrmPrimeInfo;

typedef struct XbNv12Planes {
    uint32_t width;
    uint32_t height;
    const uint8_t *y_ptr;
    uint32_t y_stride;
    const uint8_t *uv_ptr;
    uint32_t uv_stride;
    int32_t is_yuv420p;
    const uint8_t *u_ptr;
    uint32_t u_stride;
    const uint8_t *v_ptr;
    uint32_t v_stride;
} XbNv12Planes;

XbVideoDecoder *xb_video_decoder_create(
    const char *drm_render_node,
    int32_t allow_sw_fallback,
    int32_t *out_backend,
    char *err_buf,
    size_t err_buf_len
);

void xb_video_decoder_destroy(XbVideoDecoder *dec);

void xb_video_decoder_flush(XbVideoDecoder *dec);

/*
 * Enables or disables asynchronous VA-API GPU-to-GPU synchronization (Linux VA-API + Vulkan).
 * When enabled (1), decode skips blocking CPU `vaSyncSurface()` and instead flushes Mesa's async
 * VCN command queue via `vaQuerySurfaceStatus()` so Vulkan can synchronize via DMA-BUF sync_file.
 * When disabled (0), decode calls `vaSyncSurface()` synchronously on the CPU decode thread.
 */
void xb_video_decoder_set_async_vaapi_sync(XbVideoDecoder *dec, int32_t enabled);

/*
 * Feeds one complete Annex-B H.264 Access Unit into libavcodec.
 * If `padded_len >= len + AV_INPUT_BUFFER_PADDING_SIZE` (with trailing bytes zeroed),
 * libavcodec reads `data` directly with zero memcpy; otherwise falls back to an internal padded copy.
 * Returns:
 *   1 if a decoded frame is returned in *out_frame (caller must call xb_decoded_frame_free)
 *   0 if decoder needs more input (EAGAIN)
 *  <0 on error (err_buf populated)
 */
int32_t xb_video_decoder_decode(
    XbVideoDecoder *dec,
    const uint8_t *data,
    size_t len,
    size_t padded_len,
    int64_t pts,
    XbDecodedFrame **out_frame,
    char *err_buf,
    size_t err_buf_len
);

void xb_decoded_frame_free(XbDecodedFrame *frame);

void xb_decoded_frame_dimensions(
    const XbDecodedFrame *frame,
    uint32_t *out_width,
    uint32_t *out_height
);

int32_t xb_decoded_frame_is_vaapi(const XbDecodedFrame *frame);

/*
 * Returns the underlying VASurfaceID on Linux VA-API frames (0 if not VA-API).
 * Used as the zero-copy VkImage cache key so vaExportSurfaceHandle is only called once per surface!
 */
uint32_t xb_decoded_frame_va_surface_id(const XbDecodedFrame *frame);

/*
 * Synchronously waits for AMD/Intel VCN hardware decode completion on this VA-API surface.
 * Used as a safety fallback if DMA_BUF_IOCTL_EXPORT_SYNC_FILE / Vulkan sync_fd import is unavailable.
 * Returns 1 if synced, 0 if not a VA-API frame.
 */
int32_t xb_decoded_frame_va_sync(XbDecodedFrame *frame);

/*
 * Returns 1 if `vaQuerySurfaceStatus()` reported `VASurfaceRendering` at handoff time
 * (confirming VCN was still decoding asynchronously when handed to Vulkan), else 0.
 */
int32_t xb_decoded_frame_vcn_was_busy(const XbDecodedFrame *frame);

/*
 * Exports a Linux `sync_file` fd representing pending write fences (e.g. VCN decode) on a DMA-BUF
 * fd via `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`DMA_BUF_SYNC_READ`).
 * Returns a valid fd >= 0 on success (caller owns fd), or -1 on error / unsupported kernel.
 */
int32_t xb_dmabuf_export_sync_file(int32_t dmabuf_fd);

/*
 * Exports VA-API surface as DRM_PRIME_2 DMA-BUF fds without copying any pixel data to CPU RAM.
 * Returns 0 on success, <0 on error. Caller owns returned fds in out_info->objects[].fd.
 */
int32_t xb_decoded_frame_export_drm_prime(
    XbDecodedFrame *frame,
    XbDrmPrimeInfo *out_info,
    char *err_buf,
    size_t err_buf_len
);

/*
 * Locks decoded frame planes for direct NV12 / IYUV presentation (macOS VideoToolbox CVPixelBuffer
 * unified-memory lock or software fallback frame). Must be paired with xb_decoded_frame_unlock_nv12.
 * Returns 0 on success, <0 on error.
 */
int32_t xb_decoded_frame_lock_nv12(
    XbDecodedFrame *frame,
    XbNv12Planes *out_planes,
    char *err_buf,
    size_t err_buf_len
);

void xb_decoded_frame_unlock_nv12(XbDecodedFrame *frame);

/*
 * Returns the borrowed underlying `CVPixelBufferRef` (as `void *`) on macOS VideoToolbox frames
 * for true zero-copy Metal `CVMetalTextureCache` presentation (NULL on non-macOS).
 */
void *xb_decoded_frame_cv_pixel_buffer(const XbDecodedFrame *frame);

/*
 * Returns the borrowed underlying `AHardwareBuffer *` (as `void *`) on Android MediaCodec frames
 * for true zero-copy Vulkan `VK_ANDROID_external_memory_android_hardware_buffer` presentation.
 */
void *xb_decoded_frame_ahardware_buffer(const XbDecodedFrame *frame);

/*
 * Returns the kernel-unique 64-bit `AHardwareBuffer_getId()` on Android API 31+ (0 if unavailable).
 * Used as the zero-allocation Vulkan VkImage/VkDeviceMemory cache key on Meta Quest 3.
 */
uint64_t xb_decoded_frame_ahb_id(const XbDecodedFrame *frame);

/*
 * Transfers ownership of the Android `AImageReader_acquireLatestImageAsync` hardware acquire
 * `sync_file` fd (returns >= 0 if a pending GPU decode fence exists, -1 if already signaled).
 * Caller MUST either transfer the fd to Vulkan `vkImportSemaphoreFdKHR(SYNC_FD)` or `close()` it.
 */
int32_t xb_decoded_frame_take_ahb_fence(XbDecodedFrame *frame);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_VIDEO_DECODE_H */
