#ifndef XSTREAM_METAL_PRESENTER_MACOS_H
#define XSTREAM_METAL_PRESENTER_MACOS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbMetalPresenter XbMetalPresenter;

/* Present mode matching Rust `PresentModePref`: 0 = Fifo, 1 = Mailbox, 2 = Immediate */
XbMetalPresenter *xb_metal_presenter_create(
    void *cametal_layer,
    int32_t present_mode,
    char *device_name_buf,
    size_t device_name_buf_len,
    char *err_buf,
    size_t err_buf_len
);

void xb_metal_presenter_destroy(XbMetalPresenter *pres);

/*
 * Presents a zero-copy macOS VideoToolbox `CVPixelBufferRef` directly via `CVMetalTextureCache`
 * (0 bytes copied!) with optional alpha-blended RGBA HUD overlay.
 * Returns 0 on success, <0 on error.
 */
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
);

/*
 * Re-presents the last retained zero-copy video frame with an updated HUD overlay.
 */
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
);

/*
 * Presents the full-frame retro BIOS boot console RGBA bitmap via Metal.
 */
int32_t xb_metal_presenter_present_rgba(
    XbMetalPresenter *pres,
    const uint8_t *rgba,
    uint32_t img_w,
    uint32_t img_h,
    uint32_t drawable_w,
    uint32_t drawable_h,
    char *err_buf,
    size_t err_buf_len
);

/* Releases the boot console texture once the first live video frame arrives. */
void xb_metal_presenter_release_boot_texture(XbMetalPresenter *pres);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_METAL_PRESENTER_MACOS_H */
