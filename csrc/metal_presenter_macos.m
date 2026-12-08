/*
 * Direct Apple Metal zero-copy NV12 presenter (`CVMetalTextureCache` -> `CAMetalLayer`).
 *
 * Eliminates SDL2's `SDL_UpdateNVTexture()` CPU/RAM frame copy (~330 MB/s at 1440p60):
 * VideoToolbox's `IOSurface`-backed `CVPixelBuffer` is wrapped directly as `MTLTexture`
 * plane 0 (`R8Unorm`) + plane 1 (`RG8Unorm`) with 0 bytes copied, sampled in a BT.709
 * Metal fragment shader, and presented straight to `CAMetalLayer`.
 */

#include "metal_presenter_macos.h"

#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <CoreVideo/CoreVideo.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString *const kMetalShaderSource = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct VertexOut {\n"
"    float4 position [[position]];\n"
"    float2 uv;\n"
"};\n"
"\n"
"vertex VertexOut vs_fullscreen(uint vid [[vertex_id]]) {\n"
"    const float2 pos[4] = {\n"
"        float2(-1.0,  1.0),\n"
"        float2( 1.0,  1.0),\n"
"        float2(-1.0, -1.0),\n"
"        float2( 1.0, -1.0)\n"
"    };\n"
"    const float2 uvs[4] = {\n"
"        float2(0.0, 0.0),\n"
"        float2(1.0, 0.0),\n"
"        float2(0.0, 1.0),\n"
"        float2(1.0, 1.0)\n"
"    };\n"
"    VertexOut out;\n"
"    out.position = float4(pos[vid], 0.0, 1.0);\n"
"    out.uv = uvs[vid];\n"
"    return out;\n"
"}\n"
"\n"
"fragment float4 fs_nv12_bt709(\n"
"    VertexOut in [[stage_in]],\n"
"    texture2d<float> yTex [[texture(0)]],\n"
"    texture2d<float> uvTex [[texture(1)]],\n"
"    constant uint &fullRange [[buffer(0)]]\n"
") {\n"
"    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"    float yRaw = yTex.sample(s, in.uv).r;\n"
"    float2 uvRaw = uvTex.sample(s, in.uv).rg;\n"
"    float y, cb, cr;\n"
"    if (fullRange != 0u) {\n"
"        y = yRaw;\n"
"        cb = uvRaw.x - 0.5;\n"
"        cr = uvRaw.y - 0.5;\n"
"    } else {\n"
"        y = (yRaw - (16.0 / 255.0)) * (255.0 / 219.0);\n"
"        cb = (uvRaw.x - 0.5) * (255.0 / 224.0);\n"
"        cr = (uvRaw.y - 0.5) * (255.0 / 224.0);\n"
"    }\n"
"    float r = y + 1.5748 * cr;\n"
"    float g = y - 0.187324 * cb - 0.468124 * cr;\n"
"    float b = y + 1.8556 * cb;\n"
"    return float4(clamp(float3(r, g, b), 0.0, 1.0), 1.0);\n"
"}\n"
"\n"
"fragment float4 fs_rgba(\n"
"    VertexOut in [[stage_in]],\n"
"    texture2d<float> rgbaTex [[texture(0)]]\n"
") {\n"
"    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"    return rgbaTex.sample(s, in.uv);\n"
"}\n";

@interface XbPresentCounter : NSObject {
@public
    _Atomic int32_t pending;
}
@end

@implementation XbPresentCounter
@end

static uint64_t monotonic_ms_now(void) {
    static mach_timebase_info_data_t tb = { 0, 0 };
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t t = mach_absolute_time();
    return (t * tb.numer / tb.denom) / 1000000ULL;
}

struct XbMetalPresenter {
    __unsafe_unretained CAMetalLayer *layer;
    id<MTLDevice> device;
    id<MTLCommandQueue> cmd_queue;
    id<MTLRenderPipelineState> nv12_pipeline;
    id<MTLRenderPipelineState> rgba_pipeline;
    CVMetalTextureCacheRef tex_cache;

    id<MTLTexture> hud_tex;
    uint32_t hud_w;
    uint32_t hud_h;

    id<MTLTexture> boot_tex;
    uint32_t boot_w;
    uint32_t boot_h;

    CVPixelBufferRef last_pixel_buf;
    int32_t present_mode;
    XbPresentCounter *present_counter;
    uint64_t last_present_ms;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown Metal error");
    }
}

static MTLViewport compute_aspect_viewport(
    uint32_t win_w,
    uint32_t win_h,
    uint32_t vid_w,
    uint32_t vid_h
) {
    if (win_w == 0 || win_h == 0 || vid_w == 0 || vid_h == 0) {
        MTLViewport vp = { 0.0, 0.0, (double)(win_w ? win_w : 1), (double)(win_h ? win_h : 1), 0.0, 1.0 };
        return vp;
    }
    double win_aspect = (double)win_w / (double)win_h;
    double vid_aspect = (double)vid_w / (double)vid_h;
    double x = 0.0, y = 0.0, w = (double)win_w, h = (double)win_h;
    if (win_aspect > vid_aspect) {
        w = round((double)win_h * vid_aspect);
        if (w < 1.0) w = 1.0;
        if (w > (double)win_w) w = (double)win_w;
        x = floor(((double)win_w - w) * 0.5);
    } else {
        h = round((double)win_w / vid_aspect);
        if (h < 1.0) h = 1.0;
        if (h > (double)win_h) h = (double)win_h;
        y = floor(((double)win_h - h) * 0.5);
    }
    MTLViewport vp = { x, y, w, h, 0.0, 1.0 };
    return vp;
}

static void ensure_rgba_texture(
    id<MTLDevice> device,
    id<MTLTexture> __strong *tex_slot,
    uint32_t *cur_w,
    uint32_t *cur_h,
    uint32_t w,
    uint32_t h,
    const uint8_t *rgba,
    int upload
) {
    if (!*tex_slot || *cur_w != w || *cur_h != h) {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:w
                                        height:h
                                     mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        *tex_slot = [device newTextureWithDescriptor:desc];
        *cur_w = w;
        *cur_h = h;
        upload = 1;
    }
    if (upload && rgba && *tex_slot) {
        MTLRegion region = MTLRegionMake2D(0, 0, w, h);
        [*tex_slot replaceRegion:region mipmapLevel:0 withBytes:rgba bytesPerRow:(NSUInteger)w * 4];
    }
}

XbMetalPresenter *xb_metal_presenter_create(
    void *cametal_layer,
    int32_t present_mode,
    char *device_name_buf,
    size_t device_name_buf_len,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!cametal_layer) {
            set_err(err_buf, err_buf_len, "CAMetalLayer pointer was NULL");
            return NULL;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err_buf, err_buf_len, "MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            set_err(err_buf, err_buf_len, "Failed to create Metal command queue");
            return NULL;
        }

        NSError *ns_err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalShaderSource
                                                  options:nil
                                                    error:&ns_err];
        if (!lib) {
            set_err(
                err_buf,
                err_buf_len,
                ns_err ? ns_err.localizedDescription.UTF8String : "Failed to compile Metal shaders"
            );
            return NULL;
        }

        id<MTLFunction> vs = [lib newFunctionWithName:@"vs_fullscreen"];
        id<MTLFunction> fs_nv12 = [lib newFunctionWithName:@"fs_nv12_bt709"];
        id<MTLFunction> fs_rgba = [lib newFunctionWithName:@"fs_rgba"];
        if (!vs || !fs_nv12 || !fs_rgba) {
            set_err(err_buf, err_buf_len, "Missing Metal shader entrypoints");
            return NULL;
        }

        // Pipeline 1: Opaque BT.709 NV12 video
        MTLRenderPipelineDescriptor *nv12_desc = [[MTLRenderPipelineDescriptor alloc] init];
        nv12_desc.vertexFunction = vs;
        nv12_desc.fragmentFunction = fs_nv12;
        nv12_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> nv12_pso =
            [device newRenderPipelineStateWithDescriptor:nv12_desc error:&ns_err];
        if (!nv12_pso) {
            set_err(
                err_buf,
                err_buf_len,
                ns_err ? ns_err.localizedDescription.UTF8String : "NV12 pipeline creation failed"
            );
            return NULL;
        }

        // Pipeline 2: Alpha-blended RGBA overlay (BIOS boot screen & Telemetry HUD)
        MTLRenderPipelineDescriptor *rgba_desc = [[MTLRenderPipelineDescriptor alloc] init];
        rgba_desc.vertexFunction = vs;
        rgba_desc.fragmentFunction = fs_rgba;
        rgba_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        rgba_desc.colorAttachments[0].blendingEnabled = YES;
        rgba_desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        rgba_desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        rgba_desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        rgba_desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        rgba_desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        rgba_desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        id<MTLRenderPipelineState> rgba_pso =
            [device newRenderPipelineStateWithDescriptor:rgba_desc error:&ns_err];
        if (!rgba_pso) {
            set_err(
                err_buf,
                err_buf_len,
                ns_err ? ns_err.localizedDescription.UTF8String : "RGBA pipeline creation failed"
            );
            return NULL;
        }

        CVMetalTextureCacheRef cache = NULL;
        CVReturn cv_ret = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, device, NULL, &cache);
        if (cv_ret != kCVReturnSuccess || !cache) {
            set_err(err_buf, err_buf_len, "CVMetalTextureCacheCreate failed");
            return NULL;
        }

        CAMetalLayer *layer = (__bridge CAMetalLayer *)cametal_layer;
        layer.device = device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.maximumDrawableCount = (present_mode == 0) ? 2 : 3;
        // Tear-free VSync (`displaySyncEnabled = YES`) for both Fifo (0) and Mailbox (1);
        // only disable VSync if the user explicitly asks for Immediate mode (2).
        // In Mailbox mode, `present_counter` caps queued unpresented drawables at 2 (< 3)
        // so `nextDrawable()` NEVER blocks the main thread for 16.6 ms while staying 100% tear-free!
        layer.displaySyncEnabled = (present_mode != 2);
        layer.presentsWithTransaction = NO;

        XbMetalPresenter *pres = (XbMetalPresenter *)calloc(1, sizeof(XbMetalPresenter));
        if (!pres) {
            CFRelease(cache);
            set_err(err_buf, err_buf_len, "Out of memory allocating XbMetalPresenter");
            return NULL;
        }
        pres->layer = layer;
        pres->device = device;
        pres->cmd_queue = queue;
        pres->nv12_pipeline = nv12_pso;
        pres->rgba_pipeline = rgba_pso;
        pres->tex_cache = cache;
        pres->present_mode = present_mode;
        pres->present_counter = [[XbPresentCounter alloc] init];
        atomic_init(&pres->present_counter->pending, 0);
        pres->last_present_ms = monotonic_ms_now();

        if (device_name_buf && device_name_buf_len > 0) {
            const char *name = device.name ? device.name.UTF8String : "Apple GPU";
            snprintf(device_name_buf, device_name_buf_len, "%s", name);
        }
        return pres;
    }
}

void xb_metal_presenter_destroy(XbMetalPresenter *pres) {
    if (!pres) {
        return;
    }
    @autoreleasepool {
        if (pres->last_pixel_buf) {
            CVPixelBufferRelease(pres->last_pixel_buf);
            pres->last_pixel_buf = NULL;
        }
        if (pres->tex_cache) {
            CVMetalTextureCacheFlush(pres->tex_cache, 0);
            CFRelease(pres->tex_cache);
            pres->tex_cache = NULL;
        }
        pres->hud_tex = nil;
        pres->boot_tex = nil;
        pres->nv12_pipeline = nil;
        pres->rgba_pipeline = nil;
        pres->cmd_queue = nil;
        pres->device = nil;
        pres->layer = nil;
        pres->present_counter = nil;
        free(pres);
    }
}

void xb_metal_presenter_release_boot_texture(XbMetalPresenter *pres) {
    if (!pres) {
        return;
    }
    @autoreleasepool {
        pres->boot_tex = nil;
        pres->boot_w = 0;
        pres->boot_h = 0;
    }
}

static int32_t render_cv_frame_internal(
    XbMetalPresenter *pres,
    CVPixelBufferRef cv_buf,
    uint32_t drawable_w,
    uint32_t drawable_h,
    const uint8_t *hud_rgba,
    uint32_t hud_w,
    uint32_t hud_h,
    int32_t hud_dirty,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!pres || !cv_buf || !pres->layer) {
            set_err(err_buf, err_buf_len, "Invalid Metal presenter or CVPixelBuffer");
            return -1;
        }

        if (drawable_w > 0 && drawable_h > 0) {
            CGSize wanted = CGSizeMake((CGFloat)drawable_w, (CGFloat)drawable_h);
            if (pres->layer.drawableSize.width != wanted.width ||
                pres->layer.drawableSize.height != wanted.height) {
                pres->layer.drawableSize = wanted;
            }
        }

        // In Mailbox mode (present_mode == 1) with tear-free displaySyncEnabled = YES and 3 drawables:
        // if 2 drawables are already queued waiting for VSync (e.g. a startup/Wi-Fi frame burst),
        // avoid piling a 3rd drawable that would stall nextDrawable() for 16.6 ms and add VSync lag!
        if (pres->present_mode == 1 && pres->present_counter) {
            int32_t in_flight = atomic_load_explicit(&pres->present_counter->pending, memory_order_acquire);
            uint64_t now_ms = monotonic_ms_now();
            if (in_flight >= 2) {
                if (now_ms - pres->last_present_ms > 100ULL) {
                    // Safety reset if a previous drawable was retired while window was occluded/asleep
                    atomic_store_explicit(&pres->present_counter->pending, 0, memory_order_release);
                } else {
                    return 0;
                }
            }
        }

        id<CAMetalDrawable> drawable = [pres->layer nextDrawable];
        if (!drawable) {
            // Window minimized / occluded — skip silently without error
            return 0;
        }

        uint32_t vid_w = (uint32_t)CVPixelBufferGetWidth(cv_buf);
        uint32_t vid_h = (uint32_t)CVPixelBufferGetHeight(cv_buf);
        uint32_t uv_w = (uint32_t)CVPixelBufferGetWidthOfPlane(cv_buf, 1);
        uint32_t uv_h = (uint32_t)CVPixelBufferGetHeightOfPlane(cv_buf, 1);
        if (vid_w == 0 || vid_h == 0 || uv_w == 0 || uv_h == 0) {
            set_err(err_buf, err_buf_len, "CVPixelBuffer had zero plane dimensions");
            return -1;
        }

        // Reclaim completed CVMetalTextureRef cache entries (Apple recommended per-frame O(1) flush)
        CVMetalTextureCacheFlush(pres->tex_cache, 0);

        // Zero-copy Metal texture views backed directly by VideoToolbox's IOSurface!
        CVMetalTextureRef cv_y = NULL;
        CVMetalTextureRef cv_uv = NULL;
        CVReturn r0 = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            pres->tex_cache,
            cv_buf,
            NULL,
            MTLPixelFormatR8Unorm,
            vid_w,
            vid_h,
            0,
            &cv_y
        );
        CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            pres->tex_cache,
            cv_buf,
            NULL,
            MTLPixelFormatRG8Unorm,
            uv_w,
            uv_h,
            1,
            &cv_uv
        );
        if (r0 != kCVReturnSuccess || r1 != kCVReturnSuccess || !cv_y || !cv_uv) {
            if (cv_y) CFRelease(cv_y);
            if (cv_uv) CFRelease(cv_uv);
            set_err(err_buf, err_buf_len, "CVMetalTextureCacheCreateTextureFromImage failed");
            return -1;
        }

        id<MTLTexture> y_tex = CVMetalTextureGetTexture(cv_y);
        id<MTLTexture> uv_tex = CVMetalTextureGetTexture(cv_uv);
        if (!y_tex || !uv_tex) {
            CFRelease(cv_y);
            CFRelease(cv_uv);
            set_err(err_buf, err_buf_len, "CVMetalTextureGetTexture returned nil");
            return -1;
        }

        uint32_t dw = (uint32_t)drawable.texture.width;
        uint32_t dh = (uint32_t)drawable.texture.height;

        if (hud_rgba && hud_w > 0 && hud_h > 0) {
            ensure_rgba_texture(
                pres->device,
                &pres->hud_tex,
                &pres->hud_w,
                &pres->hud_h,
                hud_w,
                hud_h,
                hud_rgba,
                hud_dirty != 0
            );
        }

        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

        id<MTLCommandBuffer> cmd = [pres->cmd_queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];

        // Draw zero-copy NV12 video inside aspect-ratio-preserving viewport
        MTLViewport video_vp = compute_aspect_viewport(dw, dh, vid_w, vid_h);
        [enc setViewport:video_vp];
        [enc setRenderPipelineState:pres->nv12_pipeline];
        [enc setFragmentTexture:y_tex atIndex:0];
        [enc setFragmentTexture:uv_tex atIndex:1];
        OSType fmt = CVPixelBufferGetPixelFormatType(cv_buf);
        uint32_t full_range = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? 1u : 0u;
        [enc setFragmentBytes:&full_range length:sizeof(full_range) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

        // Optionally composite alpha-blended telemetry HUD in top-left corner
        if (hud_rgba && pres->hud_tex && pres->hud_w > 0 && pres->hud_h > 0) {
            double max_w = (double)dw * 0.56;
            double scale = (max_w / (double)pres->hud_w);
            if (scale > 1.25) scale = 1.25;
            if (scale < 0.45) scale = 0.45;
            double hw = round((double)pres->hud_w * scale);
            double hh = round((double)pres->hud_h * scale);
            double pad = round((double)dw * 0.012);
            if (pad < 10.0) pad = 10.0;
            if (hw > (double)dw - pad * 2.0) hw = (double)dw - pad * 2.0;
            if (hh > (double)dh - pad * 2.0) hh = (double)dh - pad * 2.0;
            MTLViewport hud_vp = { pad, pad, hw, hh, 0.0, 1.0 };
            [enc setViewport:hud_vp];
            [enc setRenderPipelineState:pres->rgba_pipeline];
            [enc setFragmentTexture:pres->hud_tex atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }

        [enc endEncoding];

        // Pin CVPixelBuffer + CVMetalTextureRef views until GPU finishes reading them!
        CVPixelBufferRetain(cv_buf);
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
            (void)completed;
            CFRelease(cv_y);
            CFRelease(cv_uv);
            CVPixelBufferRelease(cv_buf);
        }];

        if (pres->present_mode == 1 && pres->present_counter) {
            XbPresentCounter *counter = pres->present_counter;
            atomic_fetch_add_explicit(&counter->pending, 1, memory_order_acq_rel);
            pres->last_present_ms = monotonic_ms_now();
            [drawable addPresentedHandler:^(id<MTLDrawable> _Nonnull presented) {
                (void)presented;
                int32_t prev = atomic_fetch_sub_explicit(&counter->pending, 1, memory_order_acq_rel);
                if (prev <= 0) {
                    atomic_store_explicit(&counter->pending, 0, memory_order_release);
                }
            }];
        }

        [cmd presentDrawable:drawable];
        [cmd commit];
        return 0;
    }
}

int32_t xb_metal_presenter_present_cv_frame(
    XbMetalPresenter *pres,
    void *cv_pixel_buffer,
    uint32_t drawable_w,
    uint32_t drawable_h,
    const uint8_t *hud_rgba,
    uint32_t hud_w,
    uint32_t hud_h,
    int32_t hud_dirty,
    char *err_buf,
    size_t err_buf_len
) {
    if (!pres || !cv_pixel_buffer) {
        set_err(err_buf, err_buf_len, "Invalid presenter or CVPixelBuffer");
        return -1;
    }
    CVPixelBufferRef cv_buf = (CVPixelBufferRef)cv_pixel_buffer;
    if (pres->last_pixel_buf != cv_buf) {
        CVPixelBufferRetain(cv_buf);
        if (pres->last_pixel_buf) {
            CVPixelBufferRelease(pres->last_pixel_buf);
        }
        pres->last_pixel_buf = cv_buf;
    }
    return render_cv_frame_internal(
        pres,
        cv_buf,
        drawable_w,
        drawable_h,
        hud_rgba,
        hud_w,
        hud_h,
        hud_dirty,
        err_buf,
        err_buf_len
    );
}

int32_t xb_metal_presenter_present_cached_hud(
    XbMetalPresenter *pres,
    uint32_t drawable_w,
    uint32_t drawable_h,
    const uint8_t *hud_rgba,
    uint32_t hud_w,
    uint32_t hud_h,
    int32_t hud_dirty,
    char *err_buf,
    size_t err_buf_len
) {
    if (!pres || !pres->last_pixel_buf) {
        return 0;
    }
    return render_cv_frame_internal(
        pres,
        pres->last_pixel_buf,
        drawable_w,
        drawable_h,
        hud_rgba,
        hud_w,
        hud_h,
        hud_dirty,
        err_buf,
        err_buf_len
    );
}

int32_t xb_metal_presenter_present_rgba(
    XbMetalPresenter *pres,
    const uint8_t *rgba,
    uint32_t img_w,
    uint32_t img_h,
    uint32_t drawable_w,
    uint32_t drawable_h,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!pres || !rgba || img_w == 0 || img_h == 0 || !pres->layer) {
            return 0;
        }
        if (drawable_w > 0 && drawable_h > 0) {
            CGSize wanted = CGSizeMake((CGFloat)drawable_w, (CGFloat)drawable_h);
            if (pres->layer.drawableSize.width != wanted.width ||
                pres->layer.drawableSize.height != wanted.height) {
                pres->layer.drawableSize = wanted;
            }
        }

        // In Mailbox mode (present_mode == 1) with tear-free displaySyncEnabled = YES and 3 drawables:
        // if 2 drawables are already queued waiting for VSync (e.g. a startup/Wi-Fi frame burst),
        // avoid piling a 3rd drawable that would stall nextDrawable() for 16.6 ms and add VSync lag!
        if (pres->present_mode == 1 && pres->present_counter) {
            int32_t in_flight = atomic_load_explicit(&pres->present_counter->pending, memory_order_acquire);
            uint64_t now_ms = monotonic_ms_now();
            if (in_flight >= 2) {
                if (now_ms - pres->last_present_ms > 100ULL) {
                    // Safety reset if a previous drawable was retired while window was occluded/asleep
                    atomic_store_explicit(&pres->present_counter->pending, 0, memory_order_release);
                } else {
                    return 0;
                }
            }
        }

        id<CAMetalDrawable> drawable = [pres->layer nextDrawable];
        if (!drawable) {
            return 0;
        }

        ensure_rgba_texture(
            pres->device,
            &pres->boot_tex,
            &pres->boot_w,
            &pres->boot_h,
            img_w,
            img_h,
            rgba,
            1
        );

        uint32_t dw = (uint32_t)drawable.texture.width;
        uint32_t dh = (uint32_t)drawable.texture.height;

        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.031, 0.043, 0.055, 1.0);

        id<MTLCommandBuffer> cmd = [pres->cmd_queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
        MTLViewport vp = compute_aspect_viewport(dw, dh, img_w, img_h);
        [enc setViewport:vp];
        [enc setRenderPipelineState:pres->rgba_pipeline];
        [enc setFragmentTexture:pres->boot_tex atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [enc endEncoding];

        if (pres->present_mode == 1 && pres->present_counter) {
            XbPresentCounter *counter = pres->present_counter;
            atomic_fetch_add_explicit(&counter->pending, 1, memory_order_acq_rel);
            pres->last_present_ms = monotonic_ms_now();
            [drawable addPresentedHandler:^(id<MTLDrawable> _Nonnull presented) {
                (void)presented;
                int32_t prev = atomic_fetch_sub_explicit(&counter->pending, 1, memory_order_acq_rel);
                if (prev <= 0) {
                    atomic_store_explicit(&counter->pending, 0, memory_order_release);
                }
            }];
        }

        [cmd presentDrawable:drawable];
        [cmd commit];
        return 0;
    }
}

#endif /* __APPLE__ */
