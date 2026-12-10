//! Bare-metal Meta Quest 3 OpenXR (`XR_KHR_vulkan_enable2`) Stereoscopic 3D & Theater Renderer.
//!
//! Zero Unity/Unreal: runs directly on `openxr` + `ash` Vulkan inside `XStreamXrActivity`,
//! consuming the exact same zero-copy `AHardwareBuffer` hardware-decoded H.264 frames from
//! `AMediaCodec` and rendering either:
//! - Crisp 2D XR Theater (`XrCompositionLayerQuad` or `XrCompositionLayerCylinderKHR`)
//! - Native Side-by-Side (SBS) 3D (0 ms overhead)
//! - On-device **AI Stereo 3D** (GPU `224x126` downscale -> lazy ONNX Depth Anything V2 Small ->
//!   Vulkan Joint Bilateral + Epipolar Disocclusion DIBR shader into stereo Left/Right swapchains!)

use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::quest_xr::{self, XrEnvironment, XrScreenShape};
use crate::render::spirv;
use crate::video::decoder::DecodedFrame;
use anyhow::{Context, Result, anyhow, bail};
use ash::khr::external_semaphore_fd;
use ash::android::external_memory_android_hardware_buffer as ext_ahb;
use ash::vk::{self, Handle};
use openxr as xr;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

const XR_PANEL_1080_W: u32 = 1920;
const XR_PANEL_1080_H: u32 = 1080;
const XR_PANEL_1440_W: u32 = 2560;
const XR_PANEL_1440_H: u32 = 1440;
const MAX_CACHED_AHB_IMAGES: usize = 24;

// True 3D Displaced Stereo Mesh grid dimensions (must match shaders/stereo_mesh.vert!)
const MESH_COLS: u32 = 240;
const MESH_ROWS: u32 = 135;

// Compiled from shaders/*.vert & *.frag by build.rs via Android NDK glslc
const STEREO_MESH_VERT_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/stereo_mesh.vert.spv"));
const STEREO_MESH_FRAG_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/stereo_mesh.frag.spv"));
const DOWNSCALE_AA_FRAG_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/downscale_aa.frag.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
struct DownscalePushConstants {
    inv_w: f32,
    inv_h: f32,
}

unsafe extern "C" {
    fn xb_android_get_jvm() -> *mut c_void;
    fn xb_android_get_xr_activity() -> *mut c_void;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StereoPushConstants {
    eye_sign: f32,
    strength: f32,
    convergence: f32,
    mode: f32,
    inv_w: f32,
    inv_h: f32,
    srgb_out: f32,
    _pad: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XrFrameStatus {
    Rendered,
    SessionIdle,
    Exited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct YcbcrFormatKey {
    format: vk::Format,
    external_format: u64,
    model: vk::SamplerYcbcrModelConversion,
    range: vk::SamplerYcbcrRange,
    x_chroma: vk::ChromaLocation,
    y_chroma: vk::ChromaLocation,
    linear_filter: bool,
}

struct CachedAhbImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    desc_set: vk::DescriptorSet,
    width: u32,
    height: u32,
}

struct StereoYcbcrState {
    key: YcbcrFormatKey,
    conversion: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    video_set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    fallback_desc_set: vk::DescriptorSet,
    stereo_pipeline_layout: vk::PipelineLayout,
    stereo_pipeline: vk::Pipeline,
    flat_pipeline: vk::Pipeline,
    downscale_pipeline_layout: vk::PipelineLayout,
    downscale_pipeline: vk::Pipeline,
}

struct DepthTexture {
    width: u32,
    height: u32,
    use_16bit: bool,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_ptr: *mut u8,
    set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    initialized: bool,
    last_gen: u64,
}

struct XrDepthBuffer {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

struct MeshIndexBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    index_count: u32,
}

struct DownscaleTarget {
    width: u32,
    height: u32,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    render_pass: vk::RenderPass,
    readback_buf: vk::Buffer,
    readback_mem: vk::DeviceMemory,
    readback_ptr: *const u8,
    readback_coherent: bool,
    pending_readback: bool,
}

struct OverlayQuad {
    width: u32,
    height: u32,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    image_view: vk::ImageView,
    sampler: vk::Sampler,
    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_ptr: *mut u8,
    set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    initialized: bool,
}

struct XrSwapchainTarget {
    swapchain: xr::Swapchain<xr::Vulkan>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
}

struct VkOwner {
    instance: ash::Instance,
    device: ash::Device,
}

impl Drop for VkOwner {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct OpenXrStereoSession {
    // Drop order: OpenXR handles drop BEFORE `vk_owner` destroys VkDevice & VkInstance!
    passthrough_layer: Option<xr::PassthroughLayer>,
    _passthrough: Option<xr::Passthrough>,
    passthrough_active: bool,
    has_cylinder_ext: bool,

    left_sc: XrSwapchainTarget,
    right_sc: Option<XrSwapchainTarget>,
    panel_w: u32,
    panel_h: u32,
    color_format: vk::Format,
    xr_depth: XrDepthBuffer,
    mesh_indices: MeshIndexBuffer,
    local_space: xr::Space,
    frame_stream: xr::FrameStream<xr::Vulkan>,
    frame_waiter: xr::FrameWaiter,
    session: xr::Session<xr::Vulkan>,
    session_running: bool,
    event_buf: xr::EventDataBuffer,
    _xr_instance: xr::Instance,
    _xr_entry: xr::Entry,

    // Vulkan resources created via XR_KHR_vulkan_enable2 (vk_owner drops LAST!)
    _vk_entry: ash::Entry,
    vk_owner: VkOwner,
    vk_phys: vk::PhysicalDevice,
    vk_queue: vk::Queue,
    ahb_loader: ext_ahb::Device,
    ext_sem_fd: Option<external_semaphore_fd::Device>,
    is_srgb_swapchain: bool,
    render_pass: vk::RenderPass,
    command_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    decode_ready_sem: vk::Semaphore,

    ycbcr: Option<StereoYcbcrState>,
    ahb_cache: HashMap<(u64, u32, u32), CachedAhbImage>,
    uncached_video: Option<CachedAhbImage>,
    pinned_frame: Option<Arc<DecodedFrame>>,
    depth_tex: DepthTexture,
    downscale: DownscaleTarget,
    hud_overlay: OverlayQuad,
    ui_overlay: Option<OverlayQuad>,

    frame_counter: u64,
    last_downscale_submit_at: Instant,
    pub last_submit_us: u64,
    pub last_wait_us: u64,
    ndk_context_owned: bool,
}

impl OpenXrStereoSession {
    pub fn new() -> Result<Self> {
        let jvm = unsafe { xb_android_get_jvm() };
        let xr_act = unsafe { xb_android_get_xr_activity() };
        if jvm.is_null() || xr_act.is_null() {
            bail!("XStreamXrActivity not ready for OpenXR initialization");
        }

        // OpenXR 0.19 reads ndk_context inside initialize_android_loader() & create_instance().
        unsafe {
            ndk_context::initialize_android_context(jvm, xr_act);
        }

        match Self::init_inner() {
            Ok(mut sess) => {
                sess.ndk_context_owned = true;
                Ok(sess)
            }
            Err(e) => {
                unsafe {
                    ndk_context::release_android_context();
                }
                Err(e)
            }
        }
    }

    fn init_inner() -> Result<Self> {
        let xr_entry = unsafe { xr::Entry::load().context("Failed to dlopen libopenxr_loader.so")? };
        xr_entry
            .initialize_android_loader()
            .context("xrInitializeLoaderKHR failed")?;

        let avail = xr_entry
            .enumerate_extensions()
            .context("xrEnumerateInstanceExtensionProperties failed")?;
        if !avail.khr_vulkan_enable2 {
            bail!("OpenXR runtime does not support XR_KHR_vulkan_enable2");
        }

        let mut req_exts = xr::ExtensionSet::default();
        req_exts.khr_android_create_instance = true;
        req_exts.khr_vulkan_enable2 = true;
        let has_passthrough = avail.fb_passthrough;
        let has_cylinder_ext = avail.khr_composition_layer_cylinder;
        if has_passthrough {
            req_exts.fb_passthrough = true;
        }
        if has_cylinder_ext {
            req_exts.khr_composition_layer_cylinder = true;
        }

        let xr_instance = xr_entry
            .create_instance(
                &xr::ApplicationInfo {
                    application_name: "xStream",
                    application_version: 1,
                    engine_name: "xStream",
                    engine_version: 1,
                    api_version: xr::Version::new(1, 0, 0),
                },
                &req_exts,
                &[],
            )
            .context("xrCreateInstance failed")?;

        let system = xr_instance
            .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
            .context("xrGetSystem(HMD) failed")?;
        let _reqs = xr_instance
            .graphics_requirements::<xr::Vulkan>(system)
            .context("xrGetVulkanGraphicsRequirements2KHR failed")?;

        let vk_entry = unsafe { ash::Entry::load().context("Failed to load libvulkan.so")? };
        let app_name = CString::new("xStreamXR").unwrap();
        let vk_app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 1, 0))
            .engine_name(&app_name)
            .engine_version(vk::make_api_version(0, 1, 1, 0))
            .api_version(vk::API_VERSION_1_1);
        let vk_inst_ci = vk::InstanceCreateInfo::default().application_info(&vk_app_info);

        let get_proc_addr: openxr::sys::platform::VkGetInstanceProcAddr =
            unsafe { std::mem::transmute(vk_entry.static_fn().get_instance_proc_addr) };

        let raw_vk_inst = unsafe {
            xr_instance
                .create_vulkan_instance(
                    system,
                    get_proc_addr,
                    (&vk_inst_ci as *const vk::InstanceCreateInfo).cast(),
                )
                .context("xrCreateVulkanInstanceKHR failed")?
                .map_err(|r| anyhow!("Vulkan instance creation via OpenXR failed: {r}"))?
        };
        let vk_instance = unsafe {
            ash::Instance::load(
                vk_entry.static_fn(),
                vk::Instance::from_raw(raw_vk_inst as usize as u64),
            )
        };

        let raw_vk_phys = unsafe {
            xr_instance
                .vulkan_graphics_device(system, raw_vk_inst)
                .context("xrGetVulkanGraphicsDevice2KHR failed")?
        };
        let vk_phys = vk::PhysicalDevice::from_raw(raw_vk_phys as usize as u64);

        let qf_props = unsafe { vk_instance.get_physical_device_queue_family_properties(vk_phys) };
        let queue_family = qf_props
            .iter()
            .enumerate()
            .find(|(_, p)| p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("No Vulkan graphics queue family on Quest GPU"))?;

        let dev_exts_avail = unsafe {
            vk_instance
                .enumerate_device_extension_properties(vk_phys)
                .unwrap_or_default()
        };
        let has_ext = |name: &CStr| {
            dev_exts_avail.iter().any(|e| {
                let c = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                c == name
            })
        };
        if !has_ext(ext_ahb::NAME) {
            bail!("Quest Vulkan device missing VK_ANDROID_external_memory_android_hardware_buffer");
        }
        let has_queue_foreign = has_ext(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
        let has_ext_sem_fd = has_ext(external_semaphore_fd::NAME);

        let mut dev_ext_ptrs: Vec<*const std::ffi::c_char> = vec![ext_ahb::NAME.as_ptr()];
        if has_queue_foreign {
            dev_ext_ptrs.push(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME.as_ptr());
        }
        if has_ext_sem_fd {
            dev_ext_ptrs.push(external_semaphore_fd::NAME.as_ptr());
        }

        let mut ycbcr_feat =
            vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);
        let prio = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        let dev_ci = vk::DeviceCreateInfo::default()
            .push_next(&mut ycbcr_feat)
            .queue_create_infos(&q_ci)
            .enabled_extension_names(&dev_ext_ptrs);

        let raw_vk_dev = unsafe {
            xr_instance
                .create_vulkan_device(
                    system,
                    get_proc_addr,
                    raw_vk_phys,
                    (&dev_ci as *const vk::DeviceCreateInfo).cast(),
                )
                .context("xrCreateVulkanDeviceKHR failed")?
                .map_err(|r| anyhow!("Vulkan device creation via OpenXR failed: {r}"))?
        };
        let vk_device = unsafe {
            ash::Device::load(
                vk_instance.fp_v1_0(),
                vk::Device::from_raw(raw_vk_dev as usize as u64),
            )
        };
        let vk_queue = unsafe { vk_device.get_device_queue(queue_family, 0) };
        let ahb_loader = ext_ahb::Device::new(&vk_instance, &vk_device);
        let ext_sem_fd = has_ext_sem_fd
            .then(|| external_semaphore_fd::Device::new(&vk_instance, &vk_device));

        let (session, frame_waiter, frame_stream) = unsafe {
            xr_instance
                .create_session::<xr::Vulkan>(
                    system,
                    &xr::vulkan::SessionCreateInfo {
                        instance: raw_vk_inst,
                        physical_device: raw_vk_phys,
                        device: raw_vk_dev,
                        queue_family_index: queue_family,
                        queue_index: 0,
                    },
                )
                .context("xrCreateSession(Vulkan) failed")?
        };

        let local_space = session
            .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
            .context("xrCreateReferenceSpace(LOCAL) failed")?;

        let mut passthrough = None;
        let mut passthrough_layer = None;
        let mut passthrough_active = false;
        if has_passthrough {
            match session.create_passthrough(xr::PassthroughFlagsFB::IS_RUNNING_AT_CREATION) {
                Ok(pt) => {
                    match session.create_passthrough_layer(
                        &pt,
                        xr::PassthroughFlagsFB::IS_RUNNING_AT_CREATION,
                        xr::PassthroughLayerPurposeFB::RECONSTRUCTION,
                    ) {
                        Ok(layer) => {
                            passthrough = Some(pt);
                            passthrough_layer = Some(layer);
                            passthrough_active = true;
                            info!("[OPENXR] Meta Quest Passthrough layer ACTIVE");
                        }
                        Err(e) => warn!("[OPENXR] Passthrough layer unavailable: {e}"),
                    }
                }
                Err(e) => warn!("[OPENXR] Passthrough feature unavailable: {e}"),
            }
        }

        let supported_fmts = session
            .enumerate_swapchain_formats()
            .context("xrEnumerateSwapchainFormats failed")?;
        let color_format = if supported_fmts.contains(&(vk::Format::R8G8B8A8_SRGB.as_raw() as _)) {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };

        let panel_w = XR_PANEL_1080_W;
        let panel_h = XR_PANEL_1080_H;
        let render_pass = create_xr_render_pass(&vk_device, color_format)?;
        let xr_depth = XrDepthBuffer::new(&vk_instance, vk_phys, &vk_device, panel_w, panel_h)?;
        let left_sc = create_xr_swapchain(
            &session,
            &vk_device,
            render_pass,
            color_format,
            xr_depth.view,
            panel_w,
            panel_h,
        )?;
        let mesh_indices = MeshIndexBuffer::new(&vk_instance, vk_phys, &vk_device)?;

        let command_pool = unsafe {
            vk_device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd_buf = unsafe {
            vk_device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe {
            vk_device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?
        };
        let decode_ready_sem =
            unsafe { vk_device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };

        let (init_dw, init_dh) = quest_xr::get_settings().ai_detail.dims();
        let depth_tex = DepthTexture::new(&vk_instance, vk_phys, &vk_device, init_dw, init_dh)?;
        let downscale = DownscaleTarget::new(&vk_instance, vk_phys, &vk_device, init_dw, init_dh)?;
        let is_srgb_swapchain = color_format == vk::Format::R8G8B8A8_SRGB;
        let hud_overlay = OverlayQuad::new(
            &vk_instance,
            vk_phys,
            &vk_device,
            render_pass,
            HUD_WIDTH,
            HUD_HEIGHT,
            true,
            is_srgb_swapchain,
        )?;

        info!(
            "[OPENXR] 3D Stereo Mesh theater ready ({panel_w}x{panel_h} fmt={color_format:?} passthrough={passthrough_active} cylinder={has_cylinder_ext})"
        );
        // Ensure AI depth engine is started with XStreamXrActivity's result sink if AI 3D is already ON
        quest_xr::sync_ai_depth_engine();

        Ok(Self {
            passthrough_layer,
            _passthrough: passthrough,
            passthrough_active,
            has_cylinder_ext,
            left_sc,
            right_sc: None,
            panel_w,
            panel_h,
            color_format,
            xr_depth,
            mesh_indices,
            local_space,
            frame_stream,
            frame_waiter,
            session,
            session_running: false,
            event_buf: xr::EventDataBuffer::new(),
            _xr_instance: xr_instance,
            _xr_entry: xr_entry,
            _vk_entry: vk_entry,
            vk_owner: VkOwner {
                instance: vk_instance,
                device: vk_device,
            },
            vk_phys,
            vk_queue,
            ahb_loader,
            ext_sem_fd,
            is_srgb_swapchain,
            render_pass,
            command_pool,
            cmd_buf,
            fence,
            decode_ready_sem,
            ycbcr: None,
            ahb_cache: HashMap::with_capacity(MAX_CACHED_AHB_IMAGES),
            uncached_video: None,
            pinned_frame: None,
            depth_tex,
            downscale,
            hud_overlay,
            ui_overlay: None,
            frame_counter: 0,
            last_downscale_submit_at: Instant::now() - Duration::from_secs(1),
            last_submit_us: 0,
            last_wait_us: 0,
            ndk_context_owned: false,
        })
    }

    /// Polls OpenXR lifecycle events (`Ready -> begin`, `Stopping -> end`, `Exiting -> Exited`).
    pub fn poll_xr_events(&mut self) -> Result<XrFrameStatus> {
        while let Some(ev) = self._xr_instance.poll_event(&mut self.event_buf)? {
            if let xr::Event::SessionStateChanged(sc) = ev {
                let st = sc.state();
                debug!("[OPENXR] Session state -> {st:?}");
                match st {
                    xr::SessionState::READY => {
                        if !self.session_running {
                            self.session.begin(xr::ViewConfigurationType::PRIMARY_STEREO)?;
                            self.session_running = true;
                            info!("[OPENXR] Session started (PRIMARY_STEREO)");
                        }
                    }
                    xr::SessionState::STOPPING => {
                        if self.session_running {
                            let _ = self.session.end();
                            self.session_running = false;
                            info!("[OPENXR] Session ended (STOPPING)");
                        }
                    }
                    xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                        if self.session_running {
                            let _ = self.session.end();
                            self.session_running = false;
                        }
                        return Ok(XrFrameStatus::Exited);
                    }
                    _ => {}
                }
            }
        }
        if self.session_running {
            Ok(XrFrameStatus::Rendered)
        } else {
            Ok(XrFrameStatus::SessionIdle)
        }
    }

    fn sync_passthrough_state(&mut self, env: XrEnvironment) {
        let want_pt = env == XrEnvironment::Passthrough;
        if let Some(ref layer) = self.passthrough_layer {
            if want_pt && !self.passthrough_active {
                if layer.resume().is_ok() {
                    self.passthrough_active = true;
                }
            } else if !want_pt && self.passthrough_active {
                if layer.pause().is_ok() {
                    self.passthrough_active = false;
                }
            }
        }
    }

    fn ensure_panel_resolution(&mut self, want_w: u32, want_h: u32, need_right: bool) -> Result<()> {
        if self.panel_w != want_w || self.panel_h != want_h {
            unsafe {
                let _ = self.vk_owner.device.device_wait_idle();
            }
            destroy_xr_swapchain_views(&self.vk_owner.device, &mut self.left_sc);
            if let Some(mut r) = self.right_sc.take() {
                destroy_xr_swapchain_views(&self.vk_owner.device, &mut r);
            }
            self.xr_depth.destroy(&self.vk_owner.device);
            self.xr_depth = XrDepthBuffer::new(
                &self.vk_owner.instance,
                self.vk_phys,
                &self.vk_owner.device,
                want_w,
                want_h,
            )?;
            self.left_sc = create_xr_swapchain(
                &self.session,
                &self.vk_owner.device,
                self.render_pass,
                self.color_format,
                self.xr_depth.view,
                want_w,
                want_h,
            )?;
            self.panel_w = want_w;
            self.panel_h = want_h;
            info!("[OPENXR] Matched stereo swapchain resolution to stream: {want_w}x{want_h}");
        }
        if need_right && self.right_sc.is_none() {
            self.right_sc = Some(create_xr_swapchain(
                &self.session,
                &self.vk_owner.device,
                self.render_pass,
                self.color_format,
                self.xr_depth.view,
                self.panel_w,
                self.panel_h,
            )?);
            info!("[OPENXR] Lazily allocated right-eye stereo swapchain ({}x{})", self.panel_w, self.panel_h);
        }
        Ok(())
    }

    /// Renders a decoded zero-copy `AHardwareBuffer` Xbox video frame into our OpenXR stereo quad/cylinder.
    ///
    /// Waits on the previous GPU fence and dispatches any ready AI downscale readback BEFORE sleeping
    /// in `xrWaitFrame()`, then calls `take_fresher()` immediately after `xrWaitFrame()` wakes so any
    /// newly decoded frame is shown with minimum motion-to-photon latency.
    pub fn present_video_frame<F>(
        &mut self,
        mut frame: Arc<DecodedFrame>,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<(XrFrameStatus, Arc<DecodedFrame>)>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        match self.poll_xr_events()? {
            XrFrameStatus::Exited => return Ok((XrFrameStatus::Exited, frame)),
            XrFrameStatus::SessionIdle => return Ok((XrFrameStatus::SessionIdle, frame)),
            XrFrameStatus::Rendered => {}
        }

        let settings = quest_xr::get_settings();
        self.sync_passthrough_state(settings.environment);

        // Wait on previous GPU submission BEFORE xrWaitFrame() so we can immediately hand off any
        // finished AI downscale readback to DepthEstimator.kt during the 11-14ms xrWaitFrame() sleep!
        unsafe {
            self.vk_owner.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        if self.downscale.pending_readback {
            self.downscale.pending_readback = false;
            if settings.ai_3d.is_enabled() && !settings.native_sbs {
                if !self.downscale.readback_coherent {
                    let range = [vk::MappedMemoryRange::default()
                        .memory(self.downscale.readback_mem)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)];
                    let _ = unsafe { self.vk_owner.device.invalidate_mapped_memory_ranges(&range) };
                }
                let ds_w = self.downscale.width;
                let ds_h = self.downscale.height;
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.downscale.readback_ptr,
                        (ds_w * ds_h * 4) as usize,
                    )
                };
                quest_xr::mark_depth_worker_busy();
                self.last_downscale_submit_at = Instant::now();
                quest_xr::submit_depth_rgba(bytes, ds_w, ds_h);
            }
        }

        let wait_t0 = Instant::now();
        let frame_state = self.frame_waiter.wait().context("xrWaitFrame failed")?;
        self.last_wait_us = wait_t0.elapsed().as_micros() as u64;
        self.frame_stream.begin().context("xrBeginFrame failed")?;

        if !frame_state.should_render {
            self.frame_stream
                .end(frame_state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[])
                .context("xrEndFrame (empty) failed")?;
            return Ok((XrFrameStatus::SessionIdle, frame));
        }

        // Swap in a fresher frame if one finished decoding during the xrWaitFrame() compositor sleep!
        if let Some(newer) = take_fresher() {
            frame = Arc::new(newer);
        }

        let Some(ahb_void) = frame.ahardware_buffer() else {
            self.frame_stream
                .end(frame_state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[])
                .context("xrEndFrame (no-ahb) failed")?;
            return Ok((XrFrameStatus::SessionIdle, frame));
        };
        let ahb_ptr = ahb_void.cast::<vk::AHardwareBuffer>();

        // Resize GPU downscale target cleanly when user cycles AI 3D Detail (224 / 280 / 336 / 448)
        let (want_ds_w, want_ds_h) = settings.ai_detail.dims();
        if self.downscale.width != want_ds_w || self.downscale.height != want_ds_h {
            unsafe {
                let _ = self.vk_owner.device.device_wait_idle();
            }
            self.downscale.resize(
                &self.vk_owner.instance,
                self.vk_phys,
                &self.vk_owner.device,
                want_ds_w,
                want_ds_h,
            )?;
        }

        if let Some(old) = self.uncached_video.take() {
            destroy_cached_ahb(&self.vk_owner.device, old);
        }
        self.pinned_frame = None;

        // Zero-allocation AHB cache lookup / import (with pre-bound per-AHB VkDescriptorSet!)
        let ahb_id = frame.ahardware_buffer_id();
        let cache_key = ahb_id.map(|id| (id, frame.width, frame.height));
        let cache_hit = cache_key
            .is_some_and(|k| self.ycbcr.is_some() && self.ahb_cache.contains_key(&k));

        let (vid_image, vid_desc_set, uncached_to_store) = if cache_hit {
            let entry = self.ahb_cache.get(&cache_key.unwrap()).unwrap();
            (entry.image, entry.desc_set, None)
        } else {
            let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
            let (alloc_size, mem_type_bits) = {
                let mut ahb_props =
                    vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
                unsafe {
                    self.ahb_loader
                        .get_android_hardware_buffer_properties(ahb_ptr, &mut ahb_props)
                        .context("vkGetAndroidHardwareBufferPropertiesANDROID (XR) failed")?;
                }
                (ahb_props.allocation_size, ahb_props.memory_type_bits)
            };

            let linear_filter = fmt_props
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER)
                || fmt_props
                    .format_features
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
            let ycbcr_key = YcbcrFormatKey {
                format: fmt_props.format,
                external_format: fmt_props.external_format,
                model: fmt_props.suggested_ycbcr_model,
                range: fmt_props.suggested_ycbcr_range,
                x_chroma: fmt_props.suggested_x_chroma_offset,
                y_chroma: fmt_props.suggested_y_chroma_offset,
                linear_filter,
            };
            let needs_rebuild = self.ycbcr.as_ref().is_none_or(|y| y.key != ycbcr_key);
            if needs_rebuild {
                unsafe {
                    let _ = self.vk_owner.device.device_wait_idle();
                }
                self.clear_ahb_cache();
                if let Some(mut old_y) = self.ycbcr.take() {
                    destroy_stereo_ycbcr(&self.vk_owner.device, &mut old_y);
                }
                self.ycbcr = Some(create_stereo_ycbcr(
                    &self.vk_owner.device,
                    self.render_pass,
                    self.downscale.render_pass,
                    self.depth_tex.set_layout,
                    ycbcr_key,
                    fmt_props.sampler_ycbcr_conversion_components,
                )?);
            } else if cache_key.is_some() && self.ahb_cache.len() >= MAX_CACHED_AHB_IMAGES {
                unsafe {
                    let _ = self.vk_owner.device.device_wait_idle();
                }
                self.clear_ahb_cache();
            }

            let (conv, desc_pool, video_set_layout, fallback_desc_set) = {
                let y = self.ycbcr.as_ref().expect("ycbcr ready");
                (
                    y.conversion,
                    y.desc_pool,
                    y.video_set_layout,
                    y.fallback_desc_set,
                )
            };
            let mut imported = import_ahb_image(
                &self.vk_owner.instance,
                self.vk_phys,
                &self.vk_owner.device,
                ahb_ptr,
                frame.width,
                frame.height,
                alloc_size,
                mem_type_bits,
                &fmt_props,
                conv,
            )?;
            let desc_set = if cache_key.is_some() {
                let layouts = [video_set_layout];
                unsafe {
                    self.vk_owner
                        .device
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(desc_pool)
                                .set_layouts(&layouts),
                        )
                        .map(|v| v[0])
                        .unwrap_or(fallback_desc_set)
                }
            } else {
                fallback_desc_set
            };
            let img_desc = [vk::DescriptorImageInfo::default()
                .image_view(imported.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_desc)];
            unsafe { self.vk_owner.device.update_descriptor_sets(&writes, &[]) };
            imported.desc_set = desc_set;

            if let Some(key) = cache_key {
                let img = imported.image;
                self.ahb_cache.insert(key, imported);
                (img, desc_set, None)
            } else {
                let img = imported.image;
                (img, desc_set, Some(imported))
            }
        };

        let mut has_decode_wait = false;
        if let Some(fence_fd) = frame.take_ahb_acquire_fence() {
            if let Some(ref sem_loader) = self.ext_sem_fd {
                let info = vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(self.decode_ready_sem)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .fd(fence_fd);
                if unsafe { sem_loader.import_semaphore_fd(&info) }.is_ok() {
                    has_decode_wait = true;
                } else {
                    wait_and_close_sync_fd(fence_fd);
                }
            } else {
                wait_and_close_sync_fd(fence_fd);
            }
        }

        let stereo_active = settings.native_sbs || settings.ai_3d.is_enabled();
        let (want_panel_w, want_panel_h) = if frame.width > XR_PANEL_1080_W || frame.height > XR_PANEL_1080_H {
            (XR_PANEL_1440_W, XR_PANEL_1440_H)
        } else {
            (XR_PANEL_1080_W, XR_PANEL_1080_H)
        };
        self.ensure_panel_resolution(want_panel_w, want_panel_h, stereo_active)?;

        let shader_mode: f32 = if settings.native_sbs {
            1.0
        } else if settings.ai_3d.is_enabled() {
            2.0
        } else {
            0.0
        };
        let strength_uv = if settings.ai_3d.is_enabled() && !settings.native_sbs {
            settings.ai_3d.parallax_uv()
        } else {
            0.0
        };

        // Acquire OpenXR swapchain image(s) BEFORE starting ADPF active-CPU timer
        let left_idx = self.left_sc.swapchain.acquire_image()? as usize;
        self.left_sc.swapchain.wait_image(xr::Duration::INFINITE)?;
        let right_idx = if stereo_active {
            if let Some(ref mut right_sc) = self.right_sc {
                let idx = right_sc.swapchain.acquire_image()? as usize;
                right_sc.swapchain.wait_image(xr::Duration::INFINITE)?;
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };

        // Start active CPU timer AFTER swapchain waits & stop BEFORE xrEndFrame() for clean ADPF clocks!
        let cpu_t0 = Instant::now();

        // Backpressure-driven GPU downscale: only downscale when the AI worker is ready for
        // its next frame (or every 120ms while static so we wake up promptly on movement).
        let want_downscale = settings.ai_3d.is_enabled()
            && !settings.native_sbs
            && !self.downscale.pending_readback
            && (!quest_xr::is_depth_worker_busy()
                || self.last_downscale_submit_at.elapsed() >= Duration::from_millis(120));
        let mut depth_upload_needed = !self.depth_tex.initialized;
        if settings.ai_3d.is_enabled()
            && !settings.native_sbs
            && let Some((dw, dh)) = quest_xr::peek_latest_depth_dims(self.depth_tex.last_gen)
        {
            if self.depth_tex.width != dw || self.depth_tex.height != dh {
                unsafe {
                    let _ = self.vk_owner.device.device_wait_idle();
                }
                self.depth_tex.resize(
                    &self.vk_owner.instance,
                    self.vk_phys,
                    &self.vk_owner.device,
                    dw,
                    dh,
                )?;
            }
            if self.depth_tex.copy_from_quest_state(dw, dh) {
                depth_upload_needed = true;
            }
        }

        let ycbcr = self.ycbcr.as_ref().expect("ycbcr ready");
        let cmd = self.cmd_buf;
        unsafe {
            self.vk_owner.device.reset_fences(&[self.fence])?;
            self.vk_owner.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.vk_owner.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            // Transition imported AHB video frame
            let ahb_barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(vid_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.vk_owner.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[ahb_barrier],
            );

            // Upload latest AI depth map if updated
            if depth_upload_needed {
                self.depth_tex.record_upload(&self.vk_owner.device, cmd);
            }

            // Upload HUD/Quick Menu RGBA if dirty
            if let Some((hud_rgba, dirty)) = hud_overlay
                && dirty
            {
                self.hud_overlay.record_upload(&self.vk_owner.device, cmd, hud_rgba);
            }

            // Pass 0 (optional, ~30 Hz when AI 3D ON): GPU-downscale AHB video to active AI detail res
            if want_downscale {
                let ds_w = self.downscale.width;
                let ds_h = self.downscale.height;
                let clear = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                }];
                let rp_ds = vk::RenderPassBeginInfo::default()
                    .render_pass(self.downscale.render_pass)
                    .framebuffer(self.downscale.framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: ds_w,
                            height: ds_h,
                        },
                    })
                    .clear_values(&clear);
                let vp_ds = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: ds_w as f32,
                    height: ds_h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let sc_ds = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: ds_w,
                        height: ds_h,
                    },
                };
                self.vk_owner.device
                    .cmd_begin_render_pass(cmd, &rp_ds, vk::SubpassContents::INLINE);
                self.vk_owner.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    ycbcr.downscale_pipeline,
                );
                self.vk_owner.device.cmd_set_viewport(cmd, 0, &[vp_ds]);
                self.vk_owner.device.cmd_set_scissor(cmd, 0, &[sc_ds]);
                self.vk_owner.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    ycbcr.downscale_pipeline_layout,
                    0,
                    &[vid_desc_set],
                    &[],
                );
                let ds_push = DownscalePushConstants {
                    inv_w: 1.0 / (ds_w.max(1) as f32),
                    inv_h: 1.0 / (ds_h.max(1) as f32),
                };
                let ds_push_bytes = std::slice::from_raw_parts(
                    (&ds_push as *const DownscalePushConstants).cast::<u8>(),
                    std::mem::size_of::<DownscalePushConstants>(),
                );
                self.vk_owner.device.cmd_push_constants(
                    cmd,
                    ycbcr.downscale_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    ds_push_bytes,
                );
                self.vk_owner.device.cmd_draw(cmd, 3, 1, 0, 0);
                self.vk_owner.device.cmd_end_render_pass(cmd);

                let copy_region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: ds_w,
                        height: ds_h,
                        depth: 1,
                    });
                self.vk_owner.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.downscale.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.downscale.readback_buf,
                    &[copy_region],
                );
                let host_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.downscale.readback_buf)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                self.vk_owner.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[host_barrier],
                    &[],
                );
                self.downscale.pending_readback = true;
            }

            let srgb_out = if self.is_srgb_swapchain { 1.0 } else { 0.0 };
            let inv_dw = 1.0 / (self.depth_tex.width.max(1) as f32);
            let inv_dh = 1.0 / (self.depth_tex.height.max(1) as f32);
            let pw = self.panel_w;
            let ph = self.panel_h;
            // Pass 1: Left Eye (or Mono 2D when stereo_active == false)
            record_eye_pass(
                &self.vk_owner.device,
                cmd,
                self.render_pass,
                self.left_sc.framebuffers[left_idx],
                pw,
                ph,
                ycbcr,
                vid_desc_set,
                self.depth_tex.desc_set,
                &self.mesh_indices,
                &self.hud_overlay,
                hud_overlay.is_some(),
                StereoPushConstants {
                    eye_sign: if stereo_active { -1.0 } else { 0.0 },
                    strength: strength_uv,
                    convergence: 0.62,
                    mode: shader_mode,
                    inv_w: inv_dw,
                    inv_h: inv_dh,
                    srgb_out,
                    _pad: 0.0,
                },
            );

            // Pass 2: Right Eye (only when SBS or AI Stereo 3D is active!)
            if let (Some(r_idx), Some(right_sc)) = (right_idx, &self.right_sc) {
                record_eye_pass(
                    &self.vk_owner.device,
                    cmd,
                    self.render_pass,
                    right_sc.framebuffers[r_idx],
                    pw,
                    ph,
                    ycbcr,
                    vid_desc_set,
                    self.depth_tex.desc_set,
                    &self.mesh_indices,
                    &self.hud_overlay,
                    hud_overlay.is_some(),
                    StereoPushConstants {
                        eye_sign: 1.0,
                        strength: strength_uv,
                        convergence: 0.62,
                        mode: shader_mode,
                        inv_w: inv_dw,
                        inv_h: inv_dh,
                        srgb_out,
                        _pad: 0.0,
                    },
                );
            }

            self.vk_owner.device.end_command_buffer(cmd)?;

            let wait_sems = [self.decode_ready_sem];
            let wait_stages = [vk::PipelineStageFlags::FRAGMENT_SHADER];
            let cmds = [cmd];
            let submit = if has_decode_wait {
                [vk::SubmitInfo::default()
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cmds)]
            } else {
                [vk::SubmitInfo::default().command_buffers(&cmds)]
            };
            self.vk_owner.device
                .queue_submit(self.vk_queue, &submit, self.fence)?;
        }

        let submit_us = cpu_t0.elapsed().as_micros() as u64;

        self.uncached_video = uncached_to_store;
        self.pinned_frame = Some(Arc::clone(&frame));

        self.left_sc.swapchain.release_image()?;
        if right_idx.is_some()
            && let Some(ref mut right_sc) = self.right_sc
        {
            right_sc.swapchain.release_image()?;
        }

        self.submit_xr_layers(
            frame_state.predicted_display_time,
            stereo_active,
            settings.screen_shape,
        )?;

        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.last_submit_us = submit_us;
        Ok((XrFrameStatus::Rendered, frame))
    }

    /// Renders a flat 2D RGBA image (Boot Console or Cloud UI) onto our floating OpenXR screen.
    pub fn present_rgba(&mut self, rgba: &[u8], img_w: u32, img_h: u32) -> Result<XrFrameStatus> {
        match self.poll_xr_events()? {
            XrFrameStatus::Exited => return Ok(XrFrameStatus::Exited),
            XrFrameStatus::SessionIdle => return Ok(XrFrameStatus::SessionIdle),
            XrFrameStatus::Rendered => {}
        }

        let settings = quest_xr::get_settings();
        self.sync_passthrough_state(settings.environment);

        let frame_state = self.frame_waiter.wait().context("xrWaitFrame (RGBA) failed")?;
        self.frame_stream.begin().context("xrBeginFrame (RGBA) failed")?;
        if !frame_state.should_render {
            self.frame_stream
                .end(frame_state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[])?;
            return Ok(XrFrameStatus::SessionIdle);
        }

        let needs_alloc = self
            .ui_overlay
            .as_ref()
            .is_none_or(|o| o.width != img_w || o.height != img_h);
        if needs_alloc {
            unsafe {
                let _ = self.vk_owner.device.device_wait_idle();
            }
            if let Some(mut old) = self.ui_overlay.take() {
                old.destroy(&self.vk_owner.device);
            }
            // Boot/Cloud UI textures are opaque full-panel surfaces — disable alpha blending!
            let _is_boot = img_w == BOOT_WIDTH && img_h == BOOT_HEIGHT;
            self.ui_overlay = Some(OverlayQuad::new(
                &self.vk_owner.instance,
                self.vk_phys,
                &self.vk_owner.device,
                self.render_pass,
                img_w,
                img_h,
                false,
                self.is_srgb_swapchain,
            )?);
        }

        unsafe {
            self.vk_owner.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }

        let left_idx = self.left_sc.swapchain.acquire_image()? as usize;
        self.left_sc.swapchain.wait_image(xr::Duration::INFINITE)?;

        let cmd = self.cmd_buf;
        let overlay = self.ui_overlay.as_mut().expect("ui_overlay ready");
        unsafe {
            self.vk_owner.device.reset_fences(&[self.fence])?;
            self.vk_owner.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.vk_owner.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            overlay.record_upload(&self.vk_owner.device, cmd, rgba);

            let clear = [
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                },
            ];
            let rp = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.left_sc.framebuffers[left_idx])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: self.panel_w,
                        height: self.panel_h,
                    },
                })
                .clear_values(&clear);
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.panel_w as f32,
                height: self.panel_h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: self.panel_w,
                    height: self.panel_h,
                },
            };
            self.vk_owner.device
                .cmd_begin_render_pass(cmd, &rp, vk::SubpassContents::INLINE);
            self.vk_owner.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, overlay.pipeline);
            self.vk_owner.device.cmd_set_viewport(cmd, 0, &[vp]);
            self.vk_owner.device.cmd_set_scissor(cmd, 0, &[sc]);
            self.vk_owner.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                overlay.pipeline_layout,
                0,
                &[overlay.desc_set],
                &[],
            );
            self.vk_owner.device.cmd_draw(cmd, 3, 1, 0, 0);
            self.vk_owner.device.cmd_end_render_pass(cmd);
            self.vk_owner.device.end_command_buffer(cmd)?;

            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.vk_owner.device
                .queue_submit(self.vk_queue, &submit, self.fence)?;
        }

        self.left_sc.swapchain.release_image()?;
        self.submit_xr_layers(frame_state.predicted_display_time, false, settings.screen_shape)?;
        Ok(XrFrameStatus::Rendered)
    }

    fn submit_xr_layers(
        &mut self,
        display_time: xr::Time,
        stereo: bool,
        shape: XrScreenShape,
    ) -> Result<()> {
        let rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di {
                width: self.panel_w as i32,
                height: self.panel_h as i32,
            },
        };
        let left_sub = xr::SwapchainSubImage::new()
            .swapchain(&self.left_sc.swapchain)
            .image_rect(rect)
            .image_array_index(0);
        let stereo_ready = stereo && self.right_sc.is_some();
        let right_sub = self.right_sc.as_ref().map(|r| {
            xr::SwapchainSubImage::new()
                .swapchain(&r.swapchain)
                .image_rect(rect)
                .image_array_index(0)
        });

        let pt_raw = self.passthrough_layer.as_ref().and_then(|layer| {
            self.passthrough_active.then(|| xr::sys::CompositionLayerPassthroughFB {
                ty: xr::sys::CompositionLayerPassthroughFB::TYPE,
                next: std::ptr::null(),
                flags: xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA,
                space: xr::sys::Space::NULL,
                layer_handle: *layer.inner(),
            })
        });

        let use_cylinder = shape == XrScreenShape::Curved && self.has_cylinder_ext;
        if use_cylinder {
            let cyl_pose = xr::Posef {
                orientation: xr::Quaternionf::IDENTITY,
                position: xr::Vector3f {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
            };
            let cyl_left = xr::CompositionLayerCylinderKHR::new()
                .layer_flags(xr::CompositionLayerFlags::CORRECT_CHROMATIC_ABERRATION)
                .space(&self.local_space)
                .eye_visibility(if stereo_ready {
                    xr::EyeVisibility::LEFT
                } else {
                    xr::EyeVisibility::BOTH
                })
                .sub_image(left_sub)
                .pose(cyl_pose)
                .radius(2.2)
                .central_angle(1.22)
                .aspect_ratio(16.0 / 9.0);
            let cyl_right = right_sub.map(|rs| {
                xr::CompositionLayerCylinderKHR::new()
                    .layer_flags(xr::CompositionLayerFlags::CORRECT_CHROMATIC_ABERRATION)
                    .space(&self.local_space)
                    .eye_visibility(xr::EyeVisibility::RIGHT)
                    .sub_image(rs)
                    .pose(cyl_pose)
                    .radius(2.2)
                    .central_angle(1.22)
                    .aspect_ratio(16.0 / 9.0)
            });

            let mut layers: [&xr::CompositionLayerBase<'_, xr::Vulkan>; 3] =
                [&cyl_left, &cyl_left, &cyl_left];
            let mut n_layers = 0usize;
            if let Some(ref pt) = pt_raw {
                let pt_base: &xr::CompositionLayerBase<'_, xr::Vulkan> =
                    unsafe { &*(pt as *const _ as *const xr::CompositionLayerBase<'_, xr::Vulkan>) };
                layers[n_layers] = pt_base;
                n_layers += 1;
            }
            layers[n_layers] = &cyl_left;
            n_layers += 1;
            if stereo_ready
                && let Some(ref cr) = cyl_right
            {
                layers[n_layers] = cr;
                n_layers += 1;
            }
            self.frame_stream
                .end(
                    display_time,
                    xr::EnvironmentBlendMode::OPAQUE,
                    &layers[..n_layers],
                )
                .context("xrEndFrame (cylinder) failed")?;
        } else {
            // Crisp flat cinema screen 2.0m in front of the viewer (~2.6m wide x 1.46m tall)
            let quad_pose = xr::Posef {
                orientation: xr::Quaternionf::IDENTITY,
                position: xr::Vector3f {
                    x: 0.0,
                    y: 0.0,
                    z: -2.0,
                },
            };
            let quad_size = xr::Extent2Df {
                width: 2.6,
                height: 1.4625,
            };
            let quad_left = xr::CompositionLayerQuad::new()
                .layer_flags(xr::CompositionLayerFlags::CORRECT_CHROMATIC_ABERRATION)
                .space(&self.local_space)
                .eye_visibility(if stereo_ready {
                    xr::EyeVisibility::LEFT
                } else {
                    xr::EyeVisibility::BOTH
                })
                .sub_image(left_sub)
                .pose(quad_pose)
                .size(quad_size);
            let quad_right = right_sub.map(|rs| {
                xr::CompositionLayerQuad::new()
                    .layer_flags(xr::CompositionLayerFlags::CORRECT_CHROMATIC_ABERRATION)
                    .space(&self.local_space)
                    .eye_visibility(xr::EyeVisibility::RIGHT)
                    .sub_image(rs)
                    .pose(quad_pose)
                    .size(quad_size)
            });

            let mut layers: [&xr::CompositionLayerBase<'_, xr::Vulkan>; 3] =
                [&quad_left, &quad_left, &quad_left];
            let mut n_layers = 0usize;
            if let Some(ref pt) = pt_raw {
                let pt_base: &xr::CompositionLayerBase<'_, xr::Vulkan> =
                    unsafe { &*(pt as *const _ as *const xr::CompositionLayerBase<'_, xr::Vulkan>) };
                layers[n_layers] = pt_base;
                n_layers += 1;
            }
            layers[n_layers] = &quad_left;
            n_layers += 1;
            if stereo_ready
                && let Some(ref qr) = quad_right
            {
                layers[n_layers] = qr;
                n_layers += 1;
            }
            self.frame_stream
                .end(
                    display_time,
                    xr::EnvironmentBlendMode::OPAQUE,
                    &layers[..n_layers],
                )
                .context("xrEndFrame (quad) failed")?;
        }
        Ok(())
    }

    fn clear_ahb_cache(&mut self) {
        let pool_and_fallback = self
            .ycbcr
            .as_ref()
            .map(|y| (y.desc_pool, y.fallback_desc_set));
        for (_, imp) in self.ahb_cache.drain() {
            if let Some((pool, fallback)) = pool_and_fallback
                && imp.desc_set != vk::DescriptorSet::null()
                && imp.desc_set != fallback
            {
                let _ = unsafe {
                    self.vk_owner
                        .device
                        .free_descriptor_sets(pool, &[imp.desc_set])
                };
            }
            destroy_cached_ahb(&self.vk_owner.device, imp);
        }
        if let Some(old) = self.uncached_video.take() {
            destroy_cached_ahb(&self.vk_owner.device, old);
        }
        self.pinned_frame = None;
    }
}

impl Drop for OpenXrStereoSession {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk_owner.device.device_wait_idle();
        }
        if self.session_running {
            let _ = self.session.end();
            self.session_running = false;
        }
        self.clear_ahb_cache();
        if let Some(mut y) = self.ycbcr.take() {
            destroy_stereo_ycbcr(&self.vk_owner.device, &mut y);
        }
        self.hud_overlay.destroy(&self.vk_owner.device);
        if let Some(mut o) = self.ui_overlay.take() {
            o.destroy(&self.vk_owner.device);
        }
        self.depth_tex.destroy(&self.vk_owner.device);
        self.downscale.destroy(&self.vk_owner.device);
        self.mesh_indices.destroy(&self.vk_owner.device);
        destroy_xr_swapchain_views(&self.vk_owner.device, &mut self.left_sc);
        if let Some(ref mut right_sc) = self.right_sc {
            destroy_xr_swapchain_views(&self.vk_owner.device, right_sc);
        }
        self.xr_depth.destroy(&self.vk_owner.device);
        unsafe {
            self.vk_owner.device.destroy_render_pass(self.render_pass, None);
            self.vk_owner.device.destroy_semaphore(self.decode_ready_sem, None);
            self.vk_owner.device.destroy_fence(self.fence, None);
            self.vk_owner.device.destroy_command_pool(self.command_pool, None);
        }
        // Note: OpenXR handles (swapchains, session, instance) drop right after this body via field order,
        // before vk_device / vk_instance are destroyed below? Wait: Rust drops fields AFTER Drop::drop()!
        // Therefore we MUST NOT destroy vk_device/vk_instance inside Drop::drop() while OpenXR session
        // fields still exist; instead we only release ndk_context after ending session, and let OpenXR
        // clean up its own handles cleanly (Vulkan device destruction happens via a dedicated wrapper!).
        if self.ndk_context_owned {
            unsafe {
                ndk_context::release_android_context();
            }
            self.ndk_context_owned = false;
        }
    }
}

/* ==== Vulkan + OpenXR Helper Functions ==== */

#[allow(clippy::too_many_arguments)]
unsafe fn record_eye_pass(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    panel_w: u32,
    panel_h: u32,
    ycbcr: &StereoYcbcrState,
    vid_desc_set: vk::DescriptorSet,
    depth_desc_set: vk::DescriptorSet,
    mesh: &MeshIndexBuffer,
    hud: &OverlayQuad,
    draw_hud: bool,
    push: StereoPushConstants,
) {
    let clear = [
        vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
        },
        vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
        },
    ];
    let rp_begin = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: panel_w,
                height: panel_h,
            },
        })
        .clear_values(&clear);
    let vp = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: panel_w as f32,
        height: panel_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let sc = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: panel_w,
            height: panel_h,
        },
    };
    unsafe {
        device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        let use_3d_mesh = push.mode >= 1.5;
        device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            if use_3d_mesh {
                ycbcr.stereo_pipeline
            } else {
                ycbcr.flat_pipeline
            },
        );
        device.cmd_set_viewport(cmd, 0, &[vp]);
        device.cmd_set_scissor(cmd, 0, &[sc]);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            ycbcr.stereo_pipeline_layout,
            0,
            &[vid_desc_set, depth_desc_set],
            &[],
        );
        let push_bytes = std::slice::from_raw_parts(
            (&push as *const StereoPushConstants).cast::<u8>(),
            std::mem::size_of::<StereoPushConstants>(),
        );
        device.cmd_push_constants(
            cmd,
            ycbcr.stereo_pipeline_layout,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            0,
            push_bytes,
        );
        if use_3d_mesh {
            device.cmd_bind_index_buffer(cmd, mesh.buffer, 0, vk::IndexType::UINT16);
            device.cmd_draw_indexed(cmd, mesh.index_count, 1, 0, 0, 0);
        } else {
            // 2D XR Theater & Native SBS 3D: 3-vertex fullscreen triangle (0 mesh tris, 0 Z-buffer writes!)
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        if draw_hud && hud.initialized {
            // Draw HUD / Quick Menu at zero disparity (identical physical size on 1080p & 1440p)
            let pad = ((panel_w * 36) / 2560) as i32;
            let hud_w = (panel_w * 1040) / 2560;
            let hud_h = ((hud_w as u64 * u64::from(HUD_HEIGHT)) / u64::from(HUD_WIDTH)) as u32;
            let hud_vp = vk::Viewport {
                x: pad as f32,
                y: pad as f32,
                width: hud_w as f32,
                height: hud_h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let hud_sc = vk::Rect2D {
                offset: vk::Offset2D { x: pad, y: pad },
                extent: vk::Extent2D {
                    width: hud_w,
                    height: hud_h,
                },
            };
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, hud.pipeline);
            device.cmd_set_viewport(cmd, 0, &[hud_vp]);
            device.cmd_set_scissor(cmd, 0, &[hud_sc]);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                hud.pipeline_layout,
                0,
                &[hud.desc_set],
                &[],
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        device.cmd_end_render_pass(cmd);
    }
}

fn create_xr_render_pass(device: &ash::Device, format: vk::Format) -> Result<vk::RenderPass> {
    // Attachment 0: Swapchain color (CLEAR -> STORE)
    // Attachment 1: Transient D16_UNORM Z-buffer (CLEAR -> DONT_CARE: stays 100% in Adreno tile SRAM!)
    let att = [
        vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::D16_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];
    let color_ref = [vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    }];
    let depth_ref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)
        .depth_stencil_attachment(&depth_ref)];
    let dep = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];
    let rp = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&att)
                .subpasses(&subpass)
                .dependencies(&dep),
            None,
        )?
    };
    Ok(rp)
}

fn create_xr_swapchain(
    session: &xr::Session<xr::Vulkan>,
    device: &ash::Device,
    render_pass: vk::RenderPass,
    format: vk::Format,
    depth_view: vk::ImageView,
    width: u32,
    height: u32,
) -> Result<XrSwapchainTarget> {
    let swapchain = session
        .create_swapchain(&xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT
                | xr::SwapchainUsageFlags::SAMPLED,
            format: format.as_raw() as _,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })
        .context("xrCreateSwapchain failed")?;
    let images = swapchain
        .enumerate_images()
        .context("xrEnumerateSwapchainImages failed")?;

    let mut views = Vec::with_capacity(images.len());
    let mut framebuffers = Vec::with_capacity(images.len());
    for raw_img in images {
        let img = vk::Image::from_raw(raw_img);
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        let atts = [view, depth_view];
        let fb = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&atts)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        views.push(view);
        framebuffers.push(fb);
    }

    Ok(XrSwapchainTarget {
        swapchain,
        views,
        framebuffers,
    })
}

impl XrDepthBuffer {
    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D16_UNORM)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let req = unsafe { device.get_image_memory_requirements(image) };
        // Prefer LAZILY_ALLOCATED memory so the D16_UNORM Z-buffer lives 100% in Adreno tile SRAM (0 RAM!).
        let mt = find_memory_type(
            instance,
            phys,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
        )
        .or_else(|_| {
            find_memory_type(
                instance,
                phys,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
            )
        })
        .or_else(|_| {
            find_memory_type(
                instance,
                phys,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        })?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )?
        };
        unsafe { device.bind_image_memory(image, memory, 0)? };
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D16_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        Ok(Self {
            image,
            memory,
            view,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

impl MeshIndexBuffer {
    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Result<Self> {
        let stride = MESH_COLS + 1;
        debug_assert!((MESH_COLS + 1) * (MESH_ROWS + 1) <= u32::from(u16::MAX));
        let index_count = MESH_COLS * MESH_ROWS * 6;
        let mut indices: Vec<u16> = Vec::with_capacity(index_count as usize);
        for y in 0..MESH_ROWS {
            let row0 = y * stride;
            let row1 = (y + 1) * stride;
            for x in 0..MESH_COLS {
                let i00 = (row0 + x) as u16;
                let i10 = (row0 + x + 1) as u16;
                let i01 = (row1 + x) as u16;
                let i11 = (row1 + x + 1) as u16;
                indices.push(i00);
                indices.push(i10);
                indices.push(i11);
                indices.push(i00);
                indices.push(i11);
                indices.push(i01);
            }
        }
        let byte_size = (indices.len() * std::mem::size_of::<u16>()) as u64;
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(byte_size)
                    .usage(vk::BufferUsageFlags::INDEX_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let breq = unsafe { device.get_buffer_memory_requirements(buffer) };
        let bmt = find_memory_type(
            instance,
            phys,
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(breq.size)
                    .memory_type_index(bmt),
                None,
            )?
        };
        unsafe {
            device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = device.map_memory(memory, 0, byte_size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(indices.as_ptr().cast::<u8>(), ptr.cast::<u8>(), byte_size as usize);
            device.unmap_memory(memory);
        }
        Ok(Self {
            buffer,
            memory,
            index_count,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

fn destroy_xr_swapchain_views(device: &ash::Device, target: &mut XrSwapchainTarget) {
    unsafe {
        for fb in target.framebuffers.drain(..) {
            device.destroy_framebuffer(fb, None);
        }
        for v in target.views.drain(..) {
            device.destroy_image_view(v, None);
        }
    }
}

fn find_memory_type(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Ok(i);
        }
    }
    bail!("No matching Vulkan memory type (bits=0x{type_bits:x}, req={required:?})")
}

fn bytes_to_u32_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn create_graphics_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vert_spv: &[u32],
    frag_spv: &[u32],
    alpha_blend: bool,
    depth_test: Option<bool>,
) -> Result<vk::Pipeline> {
    let vert_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vert_spv), None)?
    };
    let frag_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(frag_spv), None)?
    };
    let entry = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(entry),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rast = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test.unwrap_or(false))
        .depth_write_enable(depth_test.unwrap_or(false))
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_att = [vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::Bool32::from(alpha_blend),
        src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
        dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    }];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp_state)
        .rasterization_state(&rast)
        .multisample_state(&ms)
        .color_blend_state(&blend)
        .dynamic_state(&dyn_info)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);
    if depth_test.is_some() {
        gp_ci = gp_ci.depth_stencil_state(&ds);
    }
    let ci = [gp_ci];

    let res = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) };
    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }
    let pipes = res.map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines (XR) failed: {e:?}"))?;
    Ok(pipes[0])
}

fn create_stereo_ycbcr(
    device: &ash::Device,
    xr_render_pass: vk::RenderPass,
    downscale_render_pass: vk::RenderPass,
    depth_set_layout: vk::DescriptorSetLayout,
    key: YcbcrFormatKey,
    components: vk::ComponentMapping,
) -> Result<StereoYcbcrState> {
    let mut ext_fmt = vk::ExternalFormatANDROID::default().external_format(key.external_format);
    let filter = if key.linear_filter {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let mut conv_info = vk::SamplerYcbcrConversionCreateInfo::default()
        .format(key.format)
        .ycbcr_model(key.model)
        .ycbcr_range(key.range)
        .components(components)
        .x_chroma_offset(key.x_chroma)
        .y_chroma_offset(key.y_chroma)
        .chroma_filter(filter)
        .force_explicit_reconstruction(false);
    if key.format == vk::Format::UNDEFINED && key.external_format != 0 {
        conv_info = conv_info.push_next(&mut ext_fmt);
    }
    let conversion = unsafe { device.create_sampler_ycbcr_conversion(&conv_info, None)? };
    let mut conv_bind = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
    let sampler = unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .push_next(&mut conv_bind)
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .unnormalized_coordinates(false),
            None,
        )?
    };

    let imm = [sampler];
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .immutable_samplers(&imm)];
    let video_set_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?
    };

    let max_video_sets = (MAX_CACHED_AHB_IMAGES + 4) as u32;
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        descriptor_count: max_video_sets,
    }];
    let desc_pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                .max_sets(max_video_sets)
                .pool_sizes(&pool_sizes),
            None,
        )?
    };
    let set_layouts = [video_set_layout];
    let fallback_desc_set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&set_layouts),
        )?[0]
    };

    // True 3D Displaced Stereo Mesh pipeline:
    //   set 0 = video YCbCr (fragment), set 1 = depth R16_UNORM (vertex + fragment),
    //   hardware D16_UNORM Z-buffer depth test ON (1 video fetch/pixel!)
    let stereo_sets = [video_set_layout, depth_set_layout];
    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: std::mem::size_of::<StereoPushConstants>() as u32,
    }];
    let stereo_pipeline_layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&stereo_sets)
                .push_constant_ranges(&push_ranges),
            None,
        )?
    };
    let mesh_vert_words = bytes_to_u32_words(STEREO_MESH_VERT_SPV_BYTES);
    let mesh_frag_words = bytes_to_u32_words(STEREO_MESH_FRAG_SPV_BYTES);
    let stereo_pipeline = create_graphics_pipeline(
        device,
        xr_render_pass,
        stereo_pipeline_layout,
        &mesh_vert_words,
        &mesh_frag_words,
        false,
        Some(true),
    )?;
    // Fast 3-vertex fullscreen triangle pipeline for 2D XR Theater & Native SBS 3D (depth test OFF)
    let fs_vert_words = spirv::fullscreen_triangle_vert_spv();
    let flat_pipeline = create_graphics_pipeline(
        device,
        xr_render_pass,
        stereo_pipeline_layout,
        &fs_vert_words,
        &mesh_frag_words,
        false,
        Some(false),
    )?;

    // Downscale pipeline: set 0 = video YCbCr -> 4x4 anti-aliased RGBA8888 target for AI depth
    let ds_sets = [video_set_layout];
    let ds_push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: std::mem::size_of::<DownscalePushConstants>() as u32,
    }];
    let downscale_pipeline_layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&ds_sets)
                .push_constant_ranges(&ds_push_ranges),
            None,
        )?
    };
    let ds_aa_words = bytes_to_u32_words(DOWNSCALE_AA_FRAG_SPV_BYTES);
    let downscale_pipeline = create_graphics_pipeline(
        device,
        downscale_render_pass,
        downscale_pipeline_layout,
        &fs_vert_words,
        &ds_aa_words,
        false,
        None,
    )?;

    Ok(StereoYcbcrState {
        key,
        conversion,
        sampler,
        video_set_layout,
        desc_pool,
        fallback_desc_set,
        stereo_pipeline_layout,
        stereo_pipeline,
        flat_pipeline,
        downscale_pipeline_layout,
        downscale_pipeline,
    })
}

fn destroy_stereo_ycbcr(device: &ash::Device, y: &mut StereoYcbcrState) {
    unsafe {
        device.destroy_pipeline(y.flat_pipeline, None);
        device.destroy_pipeline(y.stereo_pipeline, None);
        device.destroy_pipeline_layout(y.stereo_pipeline_layout, None);
        device.destroy_pipeline(y.downscale_pipeline, None);
        device.destroy_pipeline_layout(y.downscale_pipeline_layout, None);
        device.destroy_descriptor_pool(y.desc_pool, None);
        device.destroy_descriptor_set_layout(y.video_set_layout, None);
        device.destroy_sampler(y.sampler, None);
        device.destroy_sampler_ycbcr_conversion(y.conversion, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn import_ahb_image(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    ahb_ptr: *const vk::AHardwareBuffer,
    width: u32,
    height: u32,
    alloc_size: vk::DeviceSize,
    mem_type_bits: u32,
    fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    conversion: vk::SamplerYcbcrConversion,
) -> Result<CachedAhbImage> {
    let use_ext_fmt = fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
    let mut ext_fmt = vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
    let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
    let mut img_ci = vk::ImageCreateInfo::default()
        .push_next(&mut ext_mem_img)
        .image_type(vk::ImageType::TYPE_2D)
        .format(fmt_props.format)
        .extent(vk::Extent3D {
            width: width.max(1),
            height: height.max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if use_ext_fmt {
        img_ci = img_ci.push_next(&mut ext_fmt);
    }
    let image = unsafe { device.create_image(&img_ci, None)? };
    let mem_type = find_memory_type(instance, phys, mem_type_bits, vk::MemoryPropertyFlags::empty())?;
    let mut import_info =
        vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(ahb_ptr.cast_mut());
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .push_next(&mut import_info)
        .push_next(&mut dedicated)
        .allocation_size(alloc_size)
        .memory_type_index(mem_type);
    let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("vkAllocateMemory(AHB XR) failed: {e:?}"));
        }
    };
    if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
        unsafe {
            device.free_memory(memory, None);
            device.destroy_image(image, None);
        }
        return Err(anyhow!("vkBindImageMemory(AHB XR) failed: {e:?}"));
    }
    let mut conv_info = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
    let view = match unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .push_next(&mut conv_info)
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt_props.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    } {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return Err(anyhow!("vkCreateImageView(AHB XR) failed: {e:?}"));
        }
    };
    Ok(CachedAhbImage {
        image,
        memory,
        view,
        desc_set: vk::DescriptorSet::null(),
        width,
        height,
    })
}

fn destroy_cached_ahb(device: &ash::Device, imp: CachedAhbImage) {
    unsafe {
        device.destroy_image_view(imp.view, None);
        device.destroy_image(imp.image, None);
        device.free_memory(imp.memory, None);
    }
}

fn wait_and_close_sync_fd(fd: i32) {
    if fd < 0 {
        return;
    }
    unsafe {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let _ = libc::poll(&mut pfd, 1, 100);
        libc::close(fd);
    }
}

impl DepthTexture {
    fn supports_r16_linear(instance: &ash::Instance, phys: vk::PhysicalDevice) -> bool {
        let props =
            unsafe { instance.get_physical_device_format_properties(phys, vk::Format::R16_UNORM) };
        let req = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::TRANSFER_DST;
        props.optimal_tiling_features.contains(req)
    }

    fn alloc_backing(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
        use_16bit: bool,
    ) -> Result<(
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        vk::Buffer,
        vk::DeviceMemory,
        *mut u8,
    )> {
        let format = if use_16bit {
            vk::Format::R16_UNORM
        } else {
            vk::Format::R8_UNORM
        };
        let bpp = if use_16bit { 2u64 } else { 1u64 };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mt = find_memory_type(
            instance,
            phys,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )?
        };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };

        let byte_size = u64::from(width) * u64::from(height) * bpp;
        let staging_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(byte_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let breq = unsafe { device.get_buffer_memory_requirements(staging_buf) };
        let bmt = find_memory_type(
            instance,
            phys,
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let staging_mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(breq.size)
                    .memory_type_index(bmt),
                None,
            )?
        };
        unsafe { device.bind_buffer_memory(staging_buf, staging_mem, 0)? };
        let staging_ptr =
            unsafe { device.map_memory(staging_mem, 0, byte_size, vk::MemoryMapFlags::empty())? }
                .cast::<u8>();
        Ok((image, memory, view, staging_buf, staging_mem, staging_ptr))
    }

    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let use_16bit = Self::supports_r16_linear(instance, phys);
        info!(
            "[OPENXR] AI depth texture format: {} ({}x{})",
            if use_16bit { "R16_UNORM (65536 steps)" } else { "R8_UNORM (256 steps)" },
            width,
            height
        );
        let (image, memory, view, staging_buf, staging_mem, staging_ptr) =
            Self::alloc_backing(instance, phys, device, width, height, use_16bit)?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        }];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = [set_layout];
        let desc_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )?[0]
        };
        let info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let pixels = (width * height) as usize;
        if use_16bit {
            let dst = unsafe { std::slice::from_raw_parts_mut(staging_ptr, pixels * 2) };
            let mid = 32768u16.to_le_bytes();
            for c in dst.chunks_exact_mut(2) {
                c[0] = mid[0];
                c[1] = mid[1];
            }
        } else {
            let dst = unsafe { std::slice::from_raw_parts_mut(staging_ptr, pixels) };
            dst.fill(128);
        }
        Ok(Self {
            width,
            height,
            use_16bit,
            image,
            memory,
            view,
            sampler,
            staging_buf,
            staging_mem,
            staging_ptr,
            set_layout,
            desc_pool,
            desc_set,
            initialized: false,
            last_gen: 0,
        })
    }

    fn copy_from_quest_state(&mut self, dw: u32, dh: u32) -> bool {
        let bpp = if self.use_16bit { 2usize } else { 1usize };
        let len = (self.width as usize) * (self.height as usize) * bpp;
        let staging_bytes = unsafe { std::slice::from_raw_parts_mut(self.staging_ptr, len) };
        quest_xr::copy_latest_depth_into_staging(
            &mut self.last_gen,
            staging_bytes,
            self.use_16bit,
            dw,
            dh,
        )
    }

    fn resize(
        &mut self,
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        new_w: u32,
        new_h: u32,
    ) -> Result<()> {
        let (image, memory, view, staging_buf, staging_mem, staging_ptr) =
            Self::alloc_backing(instance, phys, device, new_w, new_h, self.use_16bit)?;
        unsafe {
            device.unmap_memory(self.staging_mem);
            device.destroy_buffer(self.staging_buf, None);
            device.free_memory(self.staging_mem, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
        self.width = new_w;
        self.height = new_h;
        self.image = image;
        self.memory = memory;
        self.view = view;
        self.staging_buf = staging_buf;
        self.staging_mem = staging_mem;
        self.staging_ptr = staging_ptr;
        self.initialized = false;

        let info = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(self.desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    unsafe fn record_upload(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        // Staging buffer was already filled directly in place via quest_xr::copy_latest_depth_into_staging!
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(if self.initialized {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(if self.initialized {
                vk::AccessFlags::SHADER_READ
            } else {
                vk::AccessFlags::empty()
            })
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                if self.initialized {
                    vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });
            device.cmd_copy_buffer_to_image(
                cmd,
                self.staging_buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_read = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
        }
        self.initialized = true;
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.unmap_memory(self.staging_mem);
            device.destroy_buffer(self.staging_buf, None);
            device.free_memory(self.staging_mem, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

impl DownscaleTarget {
    fn alloc_backing(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        width: u32,
        height: u32,
    ) -> Result<(
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        vk::Framebuffer,
        vk::Buffer,
        vk::DeviceMemory,
        *const u8,
        bool,
    )> {
        let format = vk::Format::R8G8B8A8_UNORM;
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mt = find_memory_type(
            instance,
            phys,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )?
        };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        let atts = [view];
        let framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&atts)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };

        let byte_size = u64::from(width) * u64::from(height) * 4;
        let readback_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(byte_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let breq = unsafe { device.get_buffer_memory_requirements(readback_buf) };
        // Prefer HOST_CACHED for 10-30x faster CPU readback on ARM64 (invalidate before read if non-coherent).
        let (bmt, readback_coherent) = if let Ok(mt) = find_memory_type(
            instance,
            phys,
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_CACHED
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            (mt, true)
        } else if let Ok(mt) = find_memory_type(
            instance,
            phys,
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            (mt, false)
        } else {
            let mt = find_memory_type(
                instance,
                phys,
                breq.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            (mt, true)
        };
        let readback_mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(breq.size)
                    .memory_type_index(bmt),
                None,
            )?
        };
        unsafe { device.bind_buffer_memory(readback_buf, readback_mem, 0)? };
        let readback_ptr =
            unsafe { device.map_memory(readback_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }
                .cast::<u8>() as *const u8;
        Ok((
            image,
            memory,
            view,
            framebuffer,
            readback_buf,
            readback_mem,
            readback_ptr,
            readback_coherent,
        ))
    }

    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let format = vk::Format::R8G8B8A8_UNORM;
        let att = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let cref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&cref)];
        let dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        let render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&att)
                    .subpasses(&sub)
                    .dependencies(&dep),
                None,
            )?
        };
        let (
            image,
            memory,
            view,
            framebuffer,
            readback_buf,
            readback_mem,
            readback_ptr,
            readback_coherent,
        ) = Self::alloc_backing(instance, phys, device, render_pass, width, height)?;
        Ok(Self {
            width,
            height,
            image,
            memory,
            view,
            framebuffer,
            render_pass,
            readback_buf,
            readback_mem,
            readback_ptr,
            readback_coherent,
            pending_readback: false,
        })
    }

    fn resize(
        &mut self,
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        new_w: u32,
        new_h: u32,
    ) -> Result<()> {
        let (
            image,
            memory,
            view,
            framebuffer,
            readback_buf,
            readback_mem,
            readback_ptr,
            readback_coherent,
        ) = Self::alloc_backing(instance, phys, device, self.render_pass, new_w, new_h)?;
        unsafe {
            device.unmap_memory(self.readback_mem);
            device.destroy_buffer(self.readback_buf, None);
            device.free_memory(self.readback_mem, None);
            device.destroy_framebuffer(self.framebuffer, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
        self.width = new_w;
        self.height = new_h;
        self.image = image;
        self.memory = memory;
        self.view = view;
        self.framebuffer = framebuffer;
        self.readback_buf = readback_buf;
        self.readback_mem = readback_mem;
        self.readback_ptr = readback_ptr;
        self.readback_coherent = readback_coherent;
        self.pending_readback = false;
        Ok(())
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.unmap_memory(self.readback_mem);
            device.destroy_buffer(self.readback_buf, None);
            device.free_memory(self.readback_mem, None);
            device.destroy_framebuffer(self.framebuffer, None);
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

impl OverlayQuad {
    #[allow(clippy::too_many_arguments)]
    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        width: u32,
        height: u32,
        alpha_blend: bool,
        srgb_source: bool,
    ) -> Result<Self> {
        let format = if srgb_source {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mt = find_memory_type(
            instance,
            phys,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let image_mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )?
        };
        unsafe { device.bind_image_memory(image, image_mem, 0)? };
        let image_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let byte_size = u64::from(width) * u64::from(height) * 4;
        let staging_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(byte_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let breq = unsafe { device.get_buffer_memory_requirements(staging_buf) };
        let bmt = find_memory_type(
            instance,
            phys,
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let staging_mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(breq.size)
                    .memory_type_index(bmt),
                None,
            )?
        };
        unsafe { device.bind_buffer_memory(staging_buf, staging_mem, 0)? };
        let staging_ptr =
            unsafe { device.map_memory(staging_mem, 0, byte_size, vk::MemoryMapFlags::empty())? }
                .cast::<u8>();

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        }];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = [set_layout];
        let desc_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )?[0]
        };
        let info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(image_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )?
        };
        let fs_vert = spirv::fullscreen_triangle_vert_spv();
        let quad_frag = spirv::ycbcr_sample_frag_spv();
        let pipeline = create_graphics_pipeline(
            device,
            render_pass,
            pipeline_layout,
            &fs_vert,
            &quad_frag,
            alpha_blend,
            Some(false),
        )?;

        Ok(Self {
            width,
            height,
            image,
            image_mem,
            image_view,
            sampler,
            staging_buf,
            staging_mem,
            staging_ptr,
            set_layout,
            desc_pool,
            desc_set,
            pipeline_layout,
            pipeline,
            initialized: false,
        })
    }

    unsafe fn record_upload(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, rgba: &[u8]) {
        let byte_len = (self.width * self.height * 4) as usize;
        if rgba.len() >= byte_len {
            unsafe {
                std::ptr::copy_nonoverlapping(rgba.as_ptr(), self.staging_ptr, byte_len);
            }
        }
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(if self.initialized {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(if self.initialized {
                vk::AccessFlags::SHADER_READ
            } else {
                vk::AccessFlags::empty()
            })
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                if self.initialized {
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });
            device.cmd_copy_buffer_to_image(
                cmd,
                self.staging_buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_read = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
        }
        self.initialized = true;
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.unmap_memory(self.staging_mem);
            device.destroy_buffer(self.staging_buf, None);
            device.free_memory(self.staging_mem, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.image_view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.image_mem, None);
        }
    }
}
