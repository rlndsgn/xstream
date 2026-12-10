#include "video_decode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/log.h>
#include <libavutil/pixfmt.h>

#if defined(__APPLE__)
#include <CoreVideo/CoreVideo.h>
#include <libavutil/hwcontext_videotoolbox.h>
#endif

#if defined(__linux__) && defined(XB_HAS_VAAPI)
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <libavutil/hwcontext_vaapi.h>
#include <va/va.h>
#include <va/va_drmcommon.h>

#ifndef DMA_BUF_BASE
#define DMA_BUF_BASE 'b'
#endif
#ifndef DMA_BUF_SYNC_READ
#define DMA_BUF_SYNC_READ (1 << 0)
#endif
#ifndef DMA_BUF_IOCTL_EXPORT_SYNC_FILE
struct xb_dma_buf_export_sync_file {
    uint32_t flags;
    int32_t fd;
};
#define XB_DMA_BUF_EXPORT_SYNC_FILE_STRUCT struct xb_dma_buf_export_sync_file
#define DMA_BUF_IOCTL_EXPORT_SYNC_FILE _IOWR(DMA_BUF_BASE, 2, struct xb_dma_buf_export_sync_file)
#else
#define XB_DMA_BUF_EXPORT_SYNC_FILE_STRUCT struct dma_buf_export_sync_file
#endif
#endif

struct XbVideoDecoder {
    AVCodecContext *ctx;
    AVBufferRef *hw_device_ctx;
    AVPacket *pkt;
    AVFrame *tmp_frame;
    uint8_t *padded_buf;
    size_t padded_cap;
    enum AVPixelFormat hw_pix_fmt;
    int32_t backend;
    int32_t async_vaapi_sync;
};

struct XbDecodedFrame {
    AVFrame *av_frame;
    AVFrame *sw_transfer;
    int32_t cv_locked;
    int32_t vcn_was_busy;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown error");
    }
}

static void set_av_err(char *buf, size_t len, const char *prefix, int av_err) {
    if (buf && len > 0) {
        char av_str[AV_ERROR_MAX_STRING_SIZE] = {0};
        av_strerror(av_err, av_str, sizeof(av_str));
        snprintf(buf, len, "%s: %s (%d)", prefix, av_str, av_err);
    }
}

static enum AVPixelFormat select_hw_format(
    AVCodecContext *ctx,
    const enum AVPixelFormat *pix_fmts
) {
    XbVideoDecoder *dec = (XbVideoDecoder *)ctx->opaque;
    if (dec && dec->hw_pix_fmt != AV_PIX_FMT_NONE) {
        for (const enum AVPixelFormat *p = pix_fmts; *p != AV_PIX_FMT_NONE; p++) {
            if (*p == dec->hw_pix_fmt) {
                return *p;
            }
        }
    }
    return pix_fmts[0];
}

XbVideoDecoder *xb_video_decoder_create(
    const char *drm_render_node,
    int32_t allow_sw_fallback,
    int32_t *out_backend,
    char *err_buf,
    size_t err_buf_len
) {
    av_log_set_level(AV_LOG_ERROR);

    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_H264);
    if (!codec) {
        set_err(err_buf, err_buf_len, "FFmpeg libavcodec H.264 decoder not found");
        return NULL;
    }

    XbVideoDecoder *dec = (XbVideoDecoder *)calloc(1, sizeof(XbVideoDecoder));
    if (!dec) {
        set_err(err_buf, err_buf_len, "Out of memory allocating XbVideoDecoder");
        return NULL;
    }
    dec->hw_pix_fmt = AV_PIX_FMT_NONE;

    dec->ctx = avcodec_alloc_context3(codec);
    dec->pkt = av_packet_alloc();
    dec->tmp_frame = av_frame_alloc();
    if (!dec->ctx || !dec->pkt || !dec->tmp_frame) {
        set_err(err_buf, err_buf_len, "Failed to allocate AVCodecContext/AVPacket/AVFrame");
        xb_video_decoder_destroy(dec);
        return NULL;
    }

    // Ultra-low-latency decoder flags: single-thread decode prevents multi-frame pipeline buffering.
    dec->ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    dec->ctx->flags2 |= AV_CODEC_FLAG2_FAST;
    dec->ctx->thread_count = 1;
    dec->ctx->thread_type = FF_THREAD_SLICE;
    dec->ctx->opaque = dec;

    int hw_ok = 0;

#if defined(__linux__) && defined(XB_HAS_VAAPI)
    {
        const char *node = (drm_render_node && drm_render_node[0] != '\0')
            ? drm_render_node
            : "/dev/dri/renderD128";
        int ret = av_hwdevice_ctx_create(
            &dec->hw_device_ctx,
            AV_HWDEVICE_TYPE_VAAPI,
            node,
            NULL,
            0
        );
        if (ret == 0 && dec->hw_device_ctx) {
            dec->ctx->hw_device_ctx = av_buffer_ref(dec->hw_device_ctx);
            dec->ctx->get_format = select_hw_format;
            dec->ctx->extra_hw_frames = 6;
            dec->hw_pix_fmt = AV_PIX_FMT_VAAPI;
            dec->backend = XB_BACKEND_VAAPI_ZEROCOPY;
            hw_ok = 1;
        } else {
            set_av_err(err_buf, err_buf_len, "VA-API hwdevice init failed", ret);
        }
    }
#elif defined(__APPLE__)
    {
        (void)drm_render_node;
        int ret = av_hwdevice_ctx_create(
            &dec->hw_device_ctx,
            AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
            NULL,
            NULL,
            0
        );
        if (ret == 0 && dec->hw_device_ctx) {
            dec->ctx->hw_device_ctx = av_buffer_ref(dec->hw_device_ctx);
            dec->ctx->get_format = select_hw_format;
            dec->hw_pix_fmt = AV_PIX_FMT_VIDEOTOOLBOX;
            dec->backend = XB_BACKEND_VIDEOTOOLBOX_HW;
            hw_ok = 1;
        } else {
            set_av_err(err_buf, err_buf_len, "VideoToolbox hwdevice init failed", ret);
        }
    }
#else
    (void)drm_render_node;
    set_err(err_buf, err_buf_len, "No hardware video decode backend compiled for this target");
#endif

    if (!hw_ok) {
        if (!allow_sw_fallback) {
            xb_video_decoder_destroy(dec);
            return NULL;
        }
        // Loud fallback requested explicitly; keep software decode low-delay as well.
        dec->hw_pix_fmt = AV_PIX_FMT_NONE;
        dec->backend = XB_BACKEND_SOFTWARE_FALLBACK;
        dec->ctx->thread_count = 2;
        dec->ctx->thread_type = FF_THREAD_SLICE;
    }

    int open_ret = avcodec_open2(dec->ctx, codec, NULL);
    if (open_ret < 0) {
        set_av_err(err_buf, err_buf_len, "avcodec_open2(H.264) failed", open_ret);
        xb_video_decoder_destroy(dec);
        return NULL;
    }

    if (out_backend) {
        *out_backend = dec->backend;
    }
    return dec;
}

void xb_video_decoder_destroy(XbVideoDecoder *dec) {
    if (!dec) {
        return;
    }
    if (dec->ctx) {
        avcodec_free_context(&dec->ctx);
    }
    if (dec->hw_device_ctx) {
        av_buffer_unref(&dec->hw_device_ctx);
    }
    if (dec->pkt) {
        av_packet_free(&dec->pkt);
    }
    if (dec->tmp_frame) {
        av_frame_free(&dec->tmp_frame);
    }
    free(dec->padded_buf);
    free(dec);
}

void xb_video_decoder_flush(XbVideoDecoder *dec) {
    if (dec && dec->ctx) {
        avcodec_flush_buffers(dec->ctx);
    }
}

void xb_video_decoder_set_async_vaapi_sync(XbVideoDecoder *dec, int32_t enabled) {
    if (dec) {
        dec->async_vaapi_sync = enabled ? 1 : 0;
    }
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
    if (!dec || !dec->ctx || !data || len == 0 || !out_frame) {
        set_err(err_buf, err_buf_len, "Invalid argument to xb_video_decoder_decode");
        return -1;
    }
    *out_frame = NULL;

    uint8_t *pkt_data = NULL;
    if (padded_len >= len + AV_INPUT_BUFFER_PADDING_SIZE) {
        // Zero-copy fast path: caller already appended AV_INPUT_BUFFER_PADDING_SIZE zero bytes!
        pkt_data = (uint8_t *)data;
    } else {
        // Safe fallback for unpadded callers: copy into internal padded buffer.
        size_t needed = len + AV_INPUT_BUFFER_PADDING_SIZE;
        if (needed > dec->padded_cap) {
            size_t new_cap = needed + (needed / 4) + 1024;
            uint8_t *new_buf = (uint8_t *)realloc(dec->padded_buf, new_cap);
            if (!new_buf) {
                set_err(err_buf, err_buf_len, "Out of memory growing H.264 decode buffer");
                return -1;
            }
            dec->padded_buf = new_buf;
            dec->padded_cap = new_cap;
        }
        memcpy(dec->padded_buf, data, len);
        memset(dec->padded_buf + len, 0, AV_INPUT_BUFFER_PADDING_SIZE);
        pkt_data = dec->padded_buf;
    }

    av_packet_unref(dec->pkt);
    dec->pkt->data = pkt_data;
    dec->pkt->size = (int)len;
    dec->pkt->pts = pts;
    dec->pkt->dts = pts;

    int send_ret = avcodec_send_packet(dec->ctx, dec->pkt);
    if (send_ret < 0 && send_ret != AVERROR(EAGAIN)) {
        av_packet_unref(dec->pkt);
        set_av_err(err_buf, err_buf_len, "avcodec_send_packet failed", send_ret);
        return -1;
    }

    AVFrame *latest = NULL;
    int need_resend = (send_ret == AVERROR(EAGAIN));
    for (;;) {
        av_frame_unref(dec->tmp_frame);
        int recv_ret = avcodec_receive_frame(dec->ctx, dec->tmp_frame);
        if (recv_ret == AVERROR(EAGAIN) || recv_ret == AVERROR_EOF) {
            if (need_resend) {
                need_resend = 0;
                int retry_ret = avcodec_send_packet(dec->ctx, dec->pkt);
                av_packet_unref(dec->pkt);
                if (retry_ret < 0 && retry_ret != AVERROR(EAGAIN)) {
                    if (latest) {
                        av_frame_free(&latest);
                    }
                    set_av_err(err_buf, err_buf_len, "avcodec_send_packet(retry) failed", retry_ret);
                    return -1;
                }
                continue;
            }
            break;
        }
        if (recv_ret < 0) {
            av_packet_unref(dec->pkt);
            if (latest) {
                av_frame_free(&latest);
            }
            set_av_err(err_buf, err_buf_len, "avcodec_receive_frame failed", recv_ret);
            return -1;
        }
        if (!latest) {
            latest = av_frame_alloc();
            if (!latest) {
                av_packet_unref(dec->pkt);
                set_err(err_buf, err_buf_len, "Out of memory allocating output AVFrame");
                return -1;
            }
        } else {
            av_frame_unref(latest);
        }
        av_frame_move_ref(latest, dec->tmp_frame);
    }
    // Clear non-refcounted data pointer before returning so caller can safely recycle `data`.
    av_packet_unref(dec->pkt);

    if (!latest) {
        return 0;
    }

    int32_t vcn_was_busy = 0;
#if defined(__linux__) && defined(XB_HAS_VAAPI)
    // Synchronize AMD VCN decode with Vulkan RADV:
    // - In async GPU-to-GPU mode (`async_vaapi_sync == 1`), `vaQuerySurfaceStatus` ensures Mesa's
    //   background CS thread has flushed the VCN command buffer into the kernel `dma_buf` reservation
    //   WITHOUT blocking CPU for VCN completion; Vulkan then waits on the exported `sync_file` fence.
    // - In synchronous mode (`async_vaapi_sync == 0`), `vaSyncSurface` blocks CPU until VCN finishes.
    if (latest->format == AV_PIX_FMT_VAAPI && latest->hw_frames_ctx) {
        AVHWFramesContext *fctx = (AVHWFramesContext *)latest->hw_frames_ctx->data;
        if (fctx && fctx->device_ctx && fctx->device_ctx->hwctx) {
            AVVAAPIDeviceContext *vactx = (AVVAAPIDeviceContext *)fctx->device_ctx->hwctx;
            VASurfaceID sid = (VASurfaceID)(uintptr_t)latest->data[3];
            if (dec->async_vaapi_sync) {
                VASurfaceStatus status = VASurfaceReady;
                if (vaQuerySurfaceStatus(vactx->display, sid, &status) == VA_STATUS_SUCCESS) {
                    vcn_was_busy = (status == VASurfaceRendering) ? 1 : 0;
                }
            } else {
                vaSyncSurface(vactx->display, sid);
            }
        }
    }
#endif

    XbDecodedFrame *wrapped = (XbDecodedFrame *)calloc(1, sizeof(XbDecodedFrame));
    if (!wrapped) {
        av_frame_free(&latest);
        set_err(err_buf, err_buf_len, "Out of memory allocating XbDecodedFrame");
        return -1;
    }
    wrapped->av_frame = latest;
    wrapped->vcn_was_busy = vcn_was_busy;
    *out_frame = wrapped;
    return 1;
}

void xb_decoded_frame_free(XbDecodedFrame *frame) {
    if (!frame) {
        return;
    }
    xb_decoded_frame_unlock_nv12(frame);
    if (frame->sw_transfer) {
        av_frame_free(&frame->sw_transfer);
    }
    if (frame->av_frame) {
        av_frame_free(&frame->av_frame);
    }
    free(frame);
}

void xb_decoded_frame_dimensions(
    const XbDecodedFrame *frame,
    uint32_t *out_width,
    uint32_t *out_height
) {
    if (!frame || !frame->av_frame) {
        if (out_width) *out_width = 0;
        if (out_height) *out_height = 0;
        return;
    }
    if (out_width) *out_width = (uint32_t)(frame->av_frame->width > 0 ? frame->av_frame->width : 0);
    if (out_height) *out_height = (uint32_t)(frame->av_frame->height > 0 ? frame->av_frame->height : 0);
}

int32_t xb_decoded_frame_is_vaapi(const XbDecodedFrame *frame) {
    if (!frame || !frame->av_frame) {
        return 0;
    }
    return frame->av_frame->format == AV_PIX_FMT_VAAPI ? 1 : 0;
}

uint32_t xb_decoded_frame_va_surface_id(const XbDecodedFrame *frame) {
#if defined(__linux__) && defined(XB_HAS_VAAPI)
    if (!frame || !frame->av_frame || frame->av_frame->format != AV_PIX_FMT_VAAPI) {
        return 0;
    }
    VASurfaceID surf = (VASurfaceID)(uintptr_t)frame->av_frame->data[3];
    return (uint32_t)surf;
#else
    (void)frame;
    return 0;
#endif
}

int32_t xb_decoded_frame_va_sync(XbDecodedFrame *frame) {
#if defined(__linux__) && defined(XB_HAS_VAAPI)
    if (!frame || !frame->av_frame || frame->av_frame->format != AV_PIX_FMT_VAAPI ||
        !frame->av_frame->hw_frames_ctx) {
        return 0;
    }
    AVHWFramesContext *fctx = (AVHWFramesContext *)frame->av_frame->hw_frames_ctx->data;
    if (!fctx || !fctx->device_ctx || !fctx->device_ctx->hwctx) {
        return 0;
    }
    AVVAAPIDeviceContext *vactx = (AVVAAPIDeviceContext *)fctx->device_ctx->hwctx;
    VASurfaceID sid = (VASurfaceID)(uintptr_t)frame->av_frame->data[3];
    vaSyncSurface(vactx->display, sid);
    return 1;
#else
    (void)frame;
    return 0;
#endif
}

int32_t xb_decoded_frame_vcn_was_busy(const XbDecodedFrame *frame) {
    if (!frame) {
        return 0;
    }
    return frame->vcn_was_busy ? 1 : 0;
}

int32_t xb_dmabuf_export_sync_file(int32_t dmabuf_fd) {
#if defined(__linux__) && defined(XB_HAS_VAAPI)
    if (dmabuf_fd < 0) {
        return -1;
    }
    XB_DMA_BUF_EXPORT_SYNC_FILE_STRUCT arg;
    memset(&arg, 0, sizeof(arg));
    arg.flags = DMA_BUF_SYNC_READ;
    arg.fd = -1;
    if (ioctl(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &arg) == 0 && arg.fd >= 0) {
        return arg.fd;
    }
    return -1;
#else
    (void)dmabuf_fd;
    return -1;
#endif
}

int32_t xb_decoded_frame_export_drm_prime(
    XbDecodedFrame *frame,
    XbDrmPrimeInfo *out_info,
    char *err_buf,
    size_t err_buf_len
) {
#if defined(__linux__) && defined(XB_HAS_VAAPI)
    if (!frame || !frame->av_frame || !out_info) {
        set_err(err_buf, err_buf_len, "Invalid argument to export_drm_prime");
        return -1;
    }
    if (frame->av_frame->format != AV_PIX_FMT_VAAPI || !frame->av_frame->hw_frames_ctx) {
        set_err(err_buf, err_buf_len, "Frame is not a VA-API hardware surface");
        return -1;
    }

    AVHWFramesContext *frames_ctx = (AVHWFramesContext *)frame->av_frame->hw_frames_ctx->data;
    if (!frames_ctx || !frames_ctx->device_ctx || !frames_ctx->device_ctx->hwctx) {
        set_err(err_buf, err_buf_len, "Missing AVVAAPIDeviceContext on VA-API frame");
        return -1;
    }
    AVVAAPIDeviceContext *va_ctx = (AVVAAPIDeviceContext *)frames_ctx->device_ctx->hwctx;
    VASurfaceID surface_id = (VASurfaceID)(uintptr_t)frame->av_frame->data[3];

    VADRMPRIMESurfaceDescriptor desc;
    memset(&desc, 0, sizeof(desc));

    // Prefer COMPOSED_LAYERS so Vulkan VK_FORMAT_G8_B8R8_2PLANE_420_UNORM + YCbCr sampler
    // binds a single multi-planar NV12 image directly. Fall back to SEPARATE_LAYERS if needed.
    VAStatus st = vaExportSurfaceHandle(
        va_ctx->display,
        surface_id,
        VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
        VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
        &desc
    );
    if (st != VA_STATUS_SUCCESS) {
        memset(&desc, 0, sizeof(desc));
        st = vaExportSurfaceHandle(
            va_ctx->display,
            surface_id,
            VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
            VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_SEPARATE_LAYERS,
            &desc
        );
    }
    if (st != VA_STATUS_SUCCESS) {
        if (err_buf && err_buf_len > 0) {
            snprintf(
                err_buf,
                err_buf_len,
                "vaExportSurfaceHandle(DRM_PRIME_2) failed: %s (0x%x)",
                vaErrorStr(st),
                (unsigned)st
            );
        }
        return -1;
    }

    memset(out_info, 0, sizeof(*out_info));
    out_info->va_surface_id = (uint32_t)surface_id;
    out_info->width = desc.width;
    out_info->height = desc.height;
    out_info->fourcc = desc.fourcc;
    out_info->num_objects = desc.num_objects > 4 ? 4 : desc.num_objects;
    for (uint32_t i = 0; i < out_info->num_objects; i++) {
        out_info->objects[i].fd = desc.objects[i].fd;
        out_info->objects[i].size = desc.objects[i].size;
        out_info->objects[i].modifier = desc.objects[i].drm_format_modifier;
    }

    out_info->num_layers = desc.num_layers > 4 ? 4 : desc.num_layers;
    for (uint32_t l = 0; l < out_info->num_layers; l++) {
        out_info->layers[l].format = desc.layers[l].drm_format;
        uint32_t np = desc.layers[l].num_planes > 4 ? 4 : desc.layers[l].num_planes;
        out_info->layers[l].num_planes = np;
        for (uint32_t p = 0; p < np; p++) {
            out_info->layers[l].planes[p].object_index = (int32_t)desc.layers[l].object_index[p];
            out_info->layers[l].planes[p].offset = desc.layers[l].offset[p];
            out_info->layers[l].planes[p].pitch = desc.layers[l].pitch[p];
        }
    }

    out_info->color_range_full = (frame->av_frame->color_range == AVCOL_RANGE_JPEG) ? 1 : 0;
    out_info->color_space_bt709 = (
        frame->av_frame->colorspace == AVCOL_SPC_BT709 ||
        frame->av_frame->colorspace == AVCOL_SPC_UNSPECIFIED
    ) ? 1 : 0;
    return 0;
#else
    (void)frame;
    (void)out_info;
    set_err(err_buf, err_buf_len, "VA-API DRM_PRIME_2 export is only available on Linux builds with libva");
    return -1;
#endif
}

int32_t xb_decoded_frame_lock_nv12(
    XbDecodedFrame *frame,
    XbNv12Planes *out_planes,
    char *err_buf,
    size_t err_buf_len
) {
    if (!frame || !frame->av_frame || !out_planes) {
        set_err(err_buf, err_buf_len, "Invalid argument to xb_decoded_frame_lock_nv12");
        return -1;
    }
    memset(out_planes, 0, sizeof(*out_planes));

    AVFrame *src = frame->av_frame;

#if defined(__APPLE__)
    if (src->format == AV_PIX_FMT_VIDEOTOOLBOX) {
        CVPixelBufferRef pixbuf = (CVPixelBufferRef)src->data[3];
        if (!pixbuf) {
            set_err(err_buf, err_buf_len, "VideoToolbox frame has NULL CVPixelBufferRef");
            return -1;
        }
        CVReturn cr = CVPixelBufferLockBaseAddress(pixbuf, kCVPixelBufferLock_ReadOnly);
        if (cr != kCVReturnSuccess) {
            set_err(err_buf, err_buf_len, "CVPixelBufferLockBaseAddress failed");
            return -1;
        }
        OSType fmt = CVPixelBufferGetPixelFormatType(pixbuf);
        if (CVPixelBufferIsPlanar(pixbuf) &&
            CVPixelBufferGetPlaneCount(pixbuf) == 2 &&
            (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
             fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)) {
            frame->cv_locked = 1;
            out_planes->width = (uint32_t)src->width;
            out_planes->height = (uint32_t)src->height;
            out_planes->y_ptr = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pixbuf, 0);
            out_planes->y_stride = (uint32_t)CVPixelBufferGetBytesPerRowOfPlane(pixbuf, 0);
            out_planes->uv_ptr = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pixbuf, 1);
            out_planes->uv_stride = (uint32_t)CVPixelBufferGetBytesPerRowOfPlane(pixbuf, 1);
            out_planes->is_yuv420p = 0;
            return 0;
        }
        // Unexpected pixel format in VideoToolbox buffer; unlock and use FFmpeg transfer fallback.
        CVPixelBufferUnlockBaseAddress(pixbuf, kCVPixelBufferLock_ReadOnly);
    }
#endif

    // If hardware surface reached lock_nv12 (only for fallback path, never normal Linux VA-API path),
    // transfer into sw_transfer frame so caller can still display it with a warning.
    if (src->format == AV_PIX_FMT_VAAPI || src->format == AV_PIX_FMT_VIDEOTOOLBOX) {
        if (!frame->sw_transfer) {
            frame->sw_transfer = av_frame_alloc();
            if (!frame->sw_transfer) {
                set_err(err_buf, err_buf_len, "Out of memory allocating transfer AVFrame");
                return -1;
            }
            int ret = av_hwframe_transfer_data(frame->sw_transfer, src, 0);
            if (ret < 0) {
                set_av_err(err_buf, err_buf_len, "av_hwframe_transfer_data failed", ret);
                av_frame_free(&frame->sw_transfer);
                return -1;
            }
        }
        src = frame->sw_transfer;
    }

    if (src->format == AV_PIX_FMT_NV12) {
        out_planes->width = (uint32_t)src->width;
        out_planes->height = (uint32_t)src->height;
        out_planes->y_ptr = src->data[0];
        out_planes->y_stride = (uint32_t)src->linesize[0];
        out_planes->uv_ptr = src->data[1];
        out_planes->uv_stride = (uint32_t)src->linesize[1];
        out_planes->is_yuv420p = 0;
        return 0;
    }

    if (src->format == AV_PIX_FMT_YUV420P || src->format == AV_PIX_FMT_YUVJ420P) {
        out_planes->width = (uint32_t)src->width;
        out_planes->height = (uint32_t)src->height;
        out_planes->y_ptr = src->data[0];
        out_planes->y_stride = (uint32_t)src->linesize[0];
        out_planes->u_ptr = src->data[1];
        out_planes->u_stride = (uint32_t)src->linesize[1];
        out_planes->v_ptr = src->data[2];
        out_planes->v_stride = (uint32_t)src->linesize[2];
        out_planes->is_yuv420p = 1;
        return 0;
    }

    if (err_buf && err_buf_len > 0) {
        snprintf(err_buf, err_buf_len, "Unsupported decoded AVPixelFormat: %d", src->format);
    }
    return -1;
}

void xb_decoded_frame_unlock_nv12(XbDecodedFrame *frame) {
#if defined(__APPLE__)
    if (frame && frame->cv_locked && frame->av_frame &&
        frame->av_frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
        CVPixelBufferRef pixbuf = (CVPixelBufferRef)frame->av_frame->data[3];
        if (pixbuf) {
            CVPixelBufferUnlockBaseAddress(pixbuf, kCVPixelBufferLock_ReadOnly);
        }
        frame->cv_locked = 0;
    }
#else
    (void)frame;
#endif
}

void *xb_decoded_frame_cv_pixel_buffer(const XbDecodedFrame *frame) {
    (void)frame;
    return NULL;
}
