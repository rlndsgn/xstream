/*
 * Direct Apple VideoToolbox H.264 hardware decoder for macOS (ZERO FFmpeg dependency!).
 *
 * Implements the exact `video_decode.h` C ABI used by Rust `VideoDecoder` / `DecodedFrame`:
 * - Parses Annex-B H.264 Access Units directly into reusable AVCC length-prefixed buffers
 *   (zero steady-state heap allocations).
 * - Creates `VTDecompressionSession` directly on Apple Media Engine with:
 *     * `kVTDecompressionPropertyKey_RealTime = kCFBooleanTrue` (minimum decode latency)
 *     * `kVTDecompressionPropertyKey_MaximizePowerEfficiency = kCFBooleanFalse` (no sleep stalls)
 *     * `kCVPixelBufferMetalCompatibilityKey = kCFBooleanTrue` + `IOSurface` backing for
 *       0-byte-copy `CVMetalTextureCache` presentation.
 * - Automatically recovers from `kVTInvalidSessionErr` (-12903) after MacBook sleep/wake.
 */

#include "video_decode.h"

#if defined(__APPLE__)

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct XbVideoDecoder {
    VTDecompressionSessionRef session;
    CMVideoFormatDescriptionRef fmt_desc;

    uint8_t *sps;
    size_t sps_len;
    size_t sps_cap;

    uint8_t *pps;
    size_t pps_len;
    size_t pps_cap;
    int param_sets_dirty;

    uint8_t *avcc_buf;
    size_t avcc_cap;
};

struct XbDecodedFrame {
    CVPixelBufferRef pixel_buf;
    int32_t cv_locked;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown error");
    }
}

static void set_os_err(char *buf, size_t len, const char *prefix, OSStatus st) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s (OSStatus %d)", prefix, (int)st);
    }
}

static int ensure_buf(uint8_t **ptr, size_t *cap, size_t needed) {
    if (needed <= *cap) {
        return 0;
    }
    size_t new_cap = *cap ? *cap : 4096;
    while (new_cap < needed) {
        new_cap *= 2;
    }
    uint8_t *grown = (uint8_t *)realloc(*ptr, new_cap);
    if (!grown) {
        return -1;
    }
    *ptr = grown;
    *cap = new_cap;
    return 0;
}

static void destroy_vt_session(XbVideoDecoder *dec) {
    if (!dec) {
        return;
    }
    if (dec->session) {
        VTDecompressionSessionWaitForAsynchronousFrames(dec->session);
        VTDecompressionSessionInvalidate(dec->session);
        CFRelease(dec->session);
        dec->session = NULL;
    }
    if (dec->fmt_desc) {
        CFRelease(dec->fmt_desc);
        dec->fmt_desc = NULL;
    }
}

typedef struct {
    CVPixelBufferRef out_pixel_buf;
    OSStatus status;
} DecodeFrameSlot;

static void vt_output_callback(
    void *decompressionOutputRefCon,
    void *sourceFrameRefCon,
    OSStatus status,
    VTDecodeInfoFlags infoFlags,
    CVImageBufferRef imageBuffer,
    CMTime presentationTimeStamp,
    CMTime presentationDuration
) {
    (void)decompressionOutputRefCon;
    (void)infoFlags;
    (void)presentationTimeStamp;
    (void)presentationDuration;

    DecodeFrameSlot *slot = (DecodeFrameSlot *)sourceFrameRefCon;
    if (!slot) {
        return;
    }
    slot->status = status;
    if (status == noErr && imageBuffer != NULL) {
        if (slot->out_pixel_buf) {
            CVPixelBufferRelease(slot->out_pixel_buf);
        }
        slot->out_pixel_buf = CVPixelBufferRetain((CVPixelBufferRef)imageBuffer);
    }
}

static int ensure_vt_session(XbVideoDecoder *dec, char *err_buf, size_t err_buf_len) {
    if (dec->sps_len == 0 || dec->pps_len == 0) {
        return 0; // Need SPS+PPS before first IDR can create VTDecompressionSession
    }
    if (dec->session && !dec->param_sets_dirty) {
        return 1;
    }

    const uint8_t *param_ptrs[2] = { dec->sps, dec->pps };
    const size_t param_sizes[2] = { dec->sps_len, dec->pps_len };
    CMVideoFormatDescriptionRef new_desc = NULL;
    OSStatus st = CMVideoFormatDescriptionCreateFromH264ParameterSets(
        kCFAllocatorDefault,
        2,
        param_ptrs,
        param_sizes,
        4,
        &new_desc
    );
    if (st != noErr || !new_desc) {
        set_os_err(err_buf, err_buf_len, "CMVideoFormatDescriptionCreateFromH264ParameterSets failed", st);
        return -1;
    }

    if (dec->session && VTDecompressionSessionCanAcceptFormatDescription(dec->session, new_desc)) {
        if (dec->fmt_desc) {
            CFRelease(dec->fmt_desc);
        }
        dec->fmt_desc = new_desc;
        dec->param_sets_dirty = 0;
        return 1;
    }

    destroy_vt_session(dec);
    dec->fmt_desc = new_desc;

    // Request hardware VideoToolbox decoder explicitly
    CFMutableDictionaryRef dec_spec = CFDictionaryCreateMutable(
        kCFAllocatorDefault,
        2,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks
    );
    if (dec_spec) {
        CFDictionarySetValue(
            dec_spec,
            kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder,
            kCFBooleanTrue
        );
    }

    // Request NV12 (`420v`) Metal-compatible IOSurface-backed CVPixelBuffer for 0-copy Metal
    CFMutableDictionaryRef dst_attrs = CFDictionaryCreateMutable(
        kCFAllocatorDefault,
        4,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks
    );
    if (dst_attrs) {
        int32_t pix_fmt = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        CFNumberRef pix_fmt_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pix_fmt);
        if (pix_fmt_num) {
            CFDictionarySetValue(dst_attrs, kCVPixelBufferPixelFormatTypeKey, pix_fmt_num);
            CFRelease(pix_fmt_num);
        }
        CFDictionarySetValue(dst_attrs, kCVPixelBufferMetalCompatibilityKey, kCFBooleanTrue);
        CFDictionaryRef empty_io = CFDictionaryCreate(
            kCFAllocatorDefault,
            NULL,
            NULL,
            0,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks
        );
        if (empty_io) {
            CFDictionarySetValue(dst_attrs, kCVPixelBufferIOSurfacePropertiesKey, empty_io);
            CFRelease(empty_io);
        }
    }

    VTDecompressionOutputCallbackRecord cb_rec;
    cb_rec.decompressionOutputCallback = vt_output_callback;
    cb_rec.decompressionOutputRefCon = dec;

    st = VTDecompressionSessionCreate(
        kCFAllocatorDefault,
        dec->fmt_desc,
        dec_spec,
        dst_attrs,
        &cb_rec,
        &dec->session
    );

    if (dec_spec) CFRelease(dec_spec);
    if (dst_attrs) CFRelease(dst_attrs);

    if (st != noErr || !dec->session) {
        destroy_vt_session(dec);
        set_os_err(err_buf, err_buf_len, "VTDecompressionSessionCreate failed", st);
        return -1;
    }

    // Force Apple Media Engine into minimum-latency real-time mode (no power batching)
    VTSessionSetProperty(dec->session, kVTDecompressionPropertyKey_RealTime, kCFBooleanTrue);
    VTSessionSetProperty(
        dec->session,
        kVTDecompressionPropertyKey_MaximizePowerEfficiency,
        kCFBooleanFalse
    );
    int32_t thread_count = 1;
    CFNumberRef tc_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &thread_count);
    if (tc_num) {
        VTSessionSetProperty(dec->session, kVTDecompressionPropertyKey_ThreadCount, tc_num);
        CFRelease(tc_num);
    }

    dec->param_sets_dirty = 0;
    return 1;
}

/* Finds the next Annex-B start code (00 00 01 or 00 00 00 01) starting at `pos`. */
static size_t find_start_code(const uint8_t *data, size_t len, size_t pos, size_t *out_sc_len) {
    for (size_t i = pos; i + 3 <= len; i++) {
        if (data[i] == 0x00 && data[i + 1] == 0x00) {
            if (data[i + 2] == 0x01) {
                *out_sc_len = 3;
                return i;
            }
            if (i + 3 < len && data[i + 2] == 0x00 && data[i + 3] == 0x01) {
                *out_sc_len = 4;
                return i;
            }
        }
    }
    *out_sc_len = 0;
    return len;
}

static int cache_param_set(
    uint8_t **dst,
    size_t *dst_len,
    size_t *dst_cap,
    const uint8_t *src,
    size_t src_len,
    int *dirty
) {
    if (*dst_len == src_len && src_len > 0 && memcmp(*dst, src, src_len) == 0) {
        return 0;
    }
    if (ensure_buf(dst, dst_cap, src_len) < 0) {
        return -1;
    }
    memcpy(*dst, src, src_len);
    *dst_len = src_len;
    *dirty = 1;
    return 0;
}

XbVideoDecoder *xb_video_decoder_create(
    const char *drm_render_node,
    int32_t allow_sw_fallback,
    int32_t *out_backend,
    char *err_buf,
    size_t err_buf_len
) {
    (void)drm_render_node;
    (void)allow_sw_fallback;

    XbVideoDecoder *dec = (XbVideoDecoder *)calloc(1, sizeof(XbVideoDecoder));
    if (!dec) {
        set_err(err_buf, err_buf_len, "Out of memory allocating macOS VideoToolbox decoder");
        return NULL;
    }
    if (out_backend) {
        *out_backend = XB_BACKEND_VIDEOTOOLBOX_HW;
    }
    return dec;
}

void xb_video_decoder_destroy(XbVideoDecoder *dec) {
    if (!dec) {
        return;
    }
    destroy_vt_session(dec);
    free(dec->sps);
    free(dec->pps);
    free(dec->avcc_buf);
    free(dec);
}

void xb_video_decoder_flush(XbVideoDecoder *dec) {
    if (!dec) {
        return;
    }
    if (dec->session) {
        VTDecompressionSessionWaitForAsynchronousFrames(dec->session);
    }
}

void xb_video_decoder_set_async_vaapi_sync(XbVideoDecoder *dec, int32_t enabled) {
    (void)dec;
    (void)enabled;
}

int32_t xb_video_decoder_decode(
    XbVideoDecoder *dec,
    const uint8_t *data,
    size_t len,
    size_t padded_len,
    int64_t pts,
    XbDecodedFrame **out_frame,
    char *err_buf,
    size_t err_buf_len
) {
    (void)padded_len;
    if (!dec || !data || len == 0 || !out_frame) {
        set_err(err_buf, err_buf_len, "Invalid arguments to xb_video_decoder_decode");
        return -1;
    }
    *out_frame = NULL;

    // 1. Parse Annex-B NALUs: cache SPS/PPS and assemble AVCC length-prefixed VCL slices
    size_t avcc_len = 0;
    size_t sc_len = 0;
    size_t pos = find_start_code(data, len, 0, &sc_len);

    while (pos < len && sc_len > 0) {
        size_t nalu_start = pos + sc_len;
        size_t next_sc_len = 0;
        size_t next_pos = find_start_code(data, len, nalu_start, &next_sc_len);
        size_t nalu_len = next_pos - nalu_start;

        // Trim any trailing zero padding bytes before next start code
        while (nalu_len > 0 && data[nalu_start + nalu_len - 1] == 0x00) {
            nalu_len--;
        }

        if (nalu_len > 0) {
            const uint8_t *nalu = data + nalu_start;
            uint8_t nal_type = nalu[0] & 0x1F;
            if (nal_type == 7) {
                if (cache_param_set(&dec->sps, &dec->sps_len, &dec->sps_cap, nalu, nalu_len, &dec->param_sets_dirty) < 0) {
                    set_err(err_buf, err_buf_len, "Out of memory caching SPS");
                    return -1;
                }
            } else if (nal_type == 8) {
                if (cache_param_set(&dec->pps, &dec->pps_len, &dec->pps_cap, nalu, nalu_len, &dec->param_sets_dirty) < 0) {
                    set_err(err_buf, err_buf_len, "Out of memory caching PPS");
                    return -1;
                }
            } else if (nal_type == 1 || nal_type == 5) {
                if (ensure_buf(&dec->avcc_buf, &dec->avcc_cap, avcc_len + 4 + nalu_len) < 0) {
                    set_err(err_buf, err_buf_len, "Out of memory growing AVCC slice buffer");
                    return -1;
                }
                uint32_t be_len = (uint32_t)nalu_len;
                dec->avcc_buf[avcc_len + 0] = (uint8_t)((be_len >> 24) & 0xFF);
                dec->avcc_buf[avcc_len + 1] = (uint8_t)((be_len >> 16) & 0xFF);
                dec->avcc_buf[avcc_len + 2] = (uint8_t)((be_len >> 8) & 0xFF);
                dec->avcc_buf[avcc_len + 3] = (uint8_t)(be_len & 0xFF);
                memcpy(dec->avcc_buf + avcc_len + 4, nalu, nalu_len);
                avcc_len += 4 + nalu_len;
            }
        }

        pos = next_pos;
        sc_len = next_sc_len;
    }

    if (avcc_len == 0) {
        // SPS/PPS-only or SEI-only packet: cached cleanly, no frame output yet
        return 0;
    }

    int sess_rc = ensure_vt_session(dec, err_buf, err_buf_len);
    if (sess_rc <= 0) {
        return sess_rc; // 0 = waiting for SPS+PPS, -1 = error
    }

    // 2. Wrap reusable AVCC buffer in CMBlockBuffer + CMSampleBuffer (0 extra memcpy!)
    CMBlockBufferRef block_buf = NULL;
    OSStatus st = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault,
        dec->avcc_buf,
        avcc_len,
        kCFAllocatorNull,
        NULL,
        0,
        avcc_len,
        0,
        &block_buf
    );
    if (st != noErr || !block_buf) {
        set_os_err(err_buf, err_buf_len, "CMBlockBufferCreateWithMemoryBlock failed", st);
        return -1;
    }

    CMSampleTimingInfo timing;
    timing.duration = kCMTimeInvalid;
    timing.presentationTimeStamp = CMTimeMake(pts, 90000);
    timing.decodeTimeStamp = kCMTimeInvalid;

    CMSampleBufferRef sample_buf = NULL;
    st = CMSampleBufferCreateReady(
        kCFAllocatorDefault,
        block_buf,
        dec->fmt_desc,
        1,
        1,
        &timing,
        1,
        &avcc_len,
        &sample_buf
    );
    CFRelease(block_buf);
    if (st != noErr || !sample_buf) {
        set_os_err(err_buf, err_buf_len, "CMSampleBufferCreateReady failed", st);
        return -1;
    }

    // 3. Decode synchronously on Apple Media Engine (decodeFlags = 0 -> zero reorder queue!)
    DecodeFrameSlot slot = { NULL, noErr };
    VTDecodeInfoFlags info_flags = 0;
    st = VTDecompressionSessionDecodeFrame(
        dec->session,
        sample_buf,
        0,
        &slot,
        &info_flags
    );

    // Recover automatically if macOS invalidated the VT session across lid sleep/wake
    if (st == kVTInvalidSessionErr) {
        destroy_vt_session(dec);
        dec->param_sets_dirty = 1;
        if (ensure_vt_session(dec, err_buf, err_buf_len) > 0) {
            slot.out_pixel_buf = NULL;
            slot.status = noErr;
            st = VTDecompressionSessionDecodeFrame(
                dec->session,
                sample_buf,
                0,
                &slot,
                &info_flags
            );
        }
    }

    CFRelease(sample_buf);

    if (st != noErr) {
        if (slot.out_pixel_buf) {
            CVPixelBufferRelease(slot.out_pixel_buf);
        }
        set_os_err(err_buf, err_buf_len, "VTDecompressionSessionDecodeFrame failed", st);
        return -1;
    }

    if (slot.status != noErr) {
        if (slot.out_pixel_buf) {
            CVPixelBufferRelease(slot.out_pixel_buf);
        }
        set_os_err(err_buf, err_buf_len, "VideoToolbox output callback error", slot.status);
        return -1;
    }

    if (!slot.out_pixel_buf) {
        return 0;
    }

    XbDecodedFrame *frame = (XbDecodedFrame *)calloc(1, sizeof(XbDecodedFrame));
    if (!frame) {
        CVPixelBufferRelease(slot.out_pixel_buf);
        set_err(err_buf, err_buf_len, "Out of memory allocating XbDecodedFrame");
        return -1;
    }
    frame->pixel_buf = slot.out_pixel_buf;
    *out_frame = frame;
    return 1;
}

void xb_decoded_frame_free(XbDecodedFrame *frame) {
    if (!frame) {
        return;
    }
    xb_decoded_frame_unlock_nv12(frame);
    if (frame->pixel_buf) {
        CVPixelBufferRelease(frame->pixel_buf);
        frame->pixel_buf = NULL;
    }
    free(frame);
}

void xb_decoded_frame_dimensions(
    const XbDecodedFrame *frame,
    uint32_t *out_width,
    uint32_t *out_height
) {
    uint32_t w = 0;
    uint32_t h = 0;
    if (frame && frame->pixel_buf) {
        w = (uint32_t)CVPixelBufferGetWidth(frame->pixel_buf);
        h = (uint32_t)CVPixelBufferGetHeight(frame->pixel_buf);
    }
    if (out_width) *out_width = w;
    if (out_height) *out_height = h;
}

int32_t xb_decoded_frame_is_vaapi(const XbDecodedFrame *frame) {
    (void)frame;
    return 0;
}

uint32_t xb_decoded_frame_va_surface_id(const XbDecodedFrame *frame) {
    (void)frame;
    return 0;
}

int32_t xb_decoded_frame_va_sync(XbDecodedFrame *frame) {
    (void)frame;
    return 0;
}

int32_t xb_decoded_frame_vcn_was_busy(const XbDecodedFrame *frame) {
    (void)frame;
    return 0;
}

int32_t xb_dmabuf_export_sync_file(int32_t dmabuf_fd) {
    (void)dmabuf_fd;
    return -1;
}

int32_t xb_decoded_frame_export_drm_prime(
    XbDecodedFrame *frame,
    XbDrmPrimeInfo *out_info,
    char *err_buf,
    size_t err_buf_len
) {
    (void)frame;
    (void)out_info;
    set_err(err_buf, err_buf_len, "DRM_PRIME export is Linux VA-API only");
    return -1;
}

void *xb_decoded_frame_cv_pixel_buffer(const XbDecodedFrame *frame) {
    if (!frame || !frame->pixel_buf) {
        return NULL;
    }
    return (void *)frame->pixel_buf;
}

int32_t xb_decoded_frame_lock_nv12(
    XbDecodedFrame *frame,
    XbNv12Planes *out_planes,
    char *err_buf,
    size_t err_buf_len
) {
    if (!frame || !frame->pixel_buf || !out_planes) {
        set_err(err_buf, err_buf_len, "Invalid frame or out_planes");
        return -1;
    }
    memset(out_planes, 0, sizeof(*out_planes));

    CVReturn lock_ret = CVPixelBufferLockBaseAddress(frame->pixel_buf, kCVPixelBufferLock_ReadOnly);
    if (lock_ret != kCVReturnSuccess) {
        set_err(err_buf, err_buf_len, "CVPixelBufferLockBaseAddress failed");
        return -1;
    }
    frame->cv_locked = 1;

    out_planes->width = (uint32_t)CVPixelBufferGetWidth(frame->pixel_buf);
    out_planes->height = (uint32_t)CVPixelBufferGetHeight(frame->pixel_buf);
    out_planes->y_ptr = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(frame->pixel_buf, 0);
    out_planes->y_stride = (uint32_t)CVPixelBufferGetBytesPerRowOfPlane(frame->pixel_buf, 0);
    out_planes->uv_ptr = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(frame->pixel_buf, 1);
    out_planes->uv_stride = (uint32_t)CVPixelBufferGetBytesPerRowOfPlane(frame->pixel_buf, 1);
    out_planes->is_yuv420p = 0;

    if (!out_planes->y_ptr || !out_planes->uv_ptr) {
        xb_decoded_frame_unlock_nv12(frame);
        set_err(err_buf, err_buf_len, "CVPixelBuffer plane pointers were NULL");
        return -1;
    }
    return 0;
}

void xb_decoded_frame_unlock_nv12(XbDecodedFrame *frame) {
    if (frame && frame->cv_locked && frame->pixel_buf) {
        CVPixelBufferUnlockBaseAddress(frame->pixel_buf, kCVPixelBufferLock_ReadOnly);
        frame->cv_locked = 0;
    }
}

#endif /* __APPLE__ */
