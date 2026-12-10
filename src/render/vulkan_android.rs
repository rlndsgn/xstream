//! Bare-metal `ash` Vulkan 1.1 zero-copy `AMediaCodec -> AHardwareBuffer -> VK_KHR_sampler_ycbcr_conversion`
//! presenter for Meta Quest 3 / Horizon OS (Snapdragon XR2 Gen 2 / Adreno 740).
//!
//! Architecture invariants:
//! - Zero SDL2, zero FFmpeg, zero CPU pixel copies for decoded H.264 video frames.
//! - Imports Qualcomm Venus `AHardwareBuffer*` directly via
//!   `VK_ANDROID_external_memory_android_hardware_buffer` + `VkExternalFormatANDROID`.
//! - Keeps each `Arc<DecodedFrame>` (`AImage*` + `AHardwareBuffer*`) pinned in its in-flight
//!   `FrameSync` slot until its `VkFence` signals, guaranteeing zero MediaCodec/Adreno buffer races.
//! - Seamlessly handles Horizon OS 2D flat panel resize & headset sleep/wake `Surface` recreation.

use crate::input::android_input;
use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::openxr_android::{OpenXrStereoSession, XrFrameStatus};
use crate::render::quest_xr;
use crate::render::spirv::{fullscreen_triangle_vert_spv, ycbcr_sample_frag_spv};
use crate::render::{PresentModePref, RenderConfig, compute_aspect_rect};
use crate::video::decoder::DecodedFrame;
use anyhow::{Context, Result, anyhow, bail};
use ash::android::external_memory_android_hardware_buffer as ext_ahb;
use ash::khr::{android_surface, external_semaphore_fd, surface, swapchain};
use ash::vk;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

const MAX_FRAMES_IN_FLIGHT: usize = 2;
const MAX_CACHED_AHB_IMAGES: usize = 16;

/// Native window/input event shared with the macOS zero-SDL2 path in `play.rs` and `gui_prompt.rs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RawAndroidWinEvent {
    pub kind: i32,
    pub key: i32,
    pub mods: u32,
    pub repeat: i32,
    pub width: u32,
    pub height: u32,
    pub char_code: u32,
}

pub const WIN_EVENT_QUIT: i32 = 1;
pub const WIN_EVENT_CLOSE: i32 = 2;
pub const WIN_EVENT_FOCUS_GAINED: i32 = 3;
pub const WIN_EVENT_FOCUS_LOST: i32 = 4;
pub const WIN_EVENT_MINIMIZED: i32 = 5;
pub const WIN_EVENT_RESIZED: i32 = 6;
pub const WIN_EVENT_KEY_DOWN: i32 = 7;
pub const WIN_EVENT_KEY_UP: i32 = 8;
pub const WIN_EVENT_WAKE: i32 = 9;
pub const WIN_EVENT_MOUSE_MOVE: i32 = 10;
pub const WIN_EVENT_MOUSE_DOWN: i32 = 11;
pub const WIN_EVENT_SCROLL: i32 = 12;

pub const KEYMOD_CTRL: u32 = 1 << 0;
pub const KEYMOD_CMD: u32 = 1 << 1;

unsafe extern "C" {
    fn xb_android_acquire_native_window(
        out_w: *mut u32,
        out_h: *mut u32,
        out_gen: *mut u64,
    ) -> *mut c_void;
    fn xb_android_release_native_window(window: *mut c_void);
    fn xb_android_surface_generation() -> u64;
}

/// Thread-safe wakeup for any `wait_events()` call running on the Android main thread.
pub fn wake_android_window() {
    android_input::wake_window_events();
}

struct CachedAhbImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    desc_set: vk::DescriptorSet,
    width: u32,
    height: u32,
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

struct YcbcrPipelineState {
    key: YcbcrFormatKey,
    conversion: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    ds_layout: vk::DescriptorSetLayout,
    ds_pool: vk::DescriptorPool,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

struct FrameSync {
    image_available: vk::Semaphore,
    /// Temporary-imported Android `SYNC_FD` semaphore from `AImageReader_acquireLatestImageAsync`
    /// so Adreno 740 waits directly on Qualcomm Venus decode completion with zero CPU stall.
    decode_ready: vk::Semaphore,
    in_flight: vk::Fence,
    cmd_buf: vk::CommandBuffer,
    pinned_frame: Option<Arc<DecodedFrame>>,
    /// Fallback per-frame import used only if `AHardwareBuffer_getId` is unavailable (< API 31).
    uncached_video: Option<CachedAhbImage>,
}

struct SwapchainResources {
    surface_khr: vk::SurfaceKHR,
    native_window: *mut c_void,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    render_finished: Vec<vk::Semaphore>,
}

struct RgbaOverlay {
    staging_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    staging_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    staging_ptrs: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    ds_layout: vk::DescriptorSetLayout,
    ds_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    initialized: bool,
    width: u32,
    height: u32,
}

impl RgbaOverlay {
    fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        width: u32,
        height: u32,
        nearest_filter: bool,
    ) -> Result<Self> {
        let byte_size = u64::from(width) * u64::from(height) * 4;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let buf_info = vk::BufferCreateInfo::default()
            .size(byte_size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut staging_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut staging_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut staging_ptrs = [std::ptr::null_mut::<u8>(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let buf = unsafe { device.create_buffer(&buf_info, None)? };
            let buf_req = unsafe { device.get_buffer_memory_requirements(buf) };
            let host_mem_type = find_memory_type_with_flags(
                &mem_props,
                buf_req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or_else(|| {
                anyhow!("No HOST_VISIBLE|HOST_COHERENT Vulkan memory for RGBA staging")
            })?;
            let mem = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(buf_req.size)
                        .memory_type_index(host_mem_type),
                    None,
                )?
            };
            unsafe { device.bind_buffer_memory(buf, mem, 0)? };
            let ptr = unsafe {
                device.map_memory(mem, 0, byte_size, vk::MemoryMapFlags::empty())? as *mut u8
            };
            staging_buffers[i] = buf;
            staging_memories[i] = mem;
            staging_ptrs[i] = ptr;
        }

        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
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
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&img_info, None)? };
        let img_req = unsafe { device.get_image_memory_requirements(image) };
        let dev_mem_type = find_memory_type(&mem_props, img_req.memory_type_bits)
            .ok_or_else(|| anyhow!("No Vulkan memory type for RGBA image"))?;
        let image_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(dev_mem_type),
                None,
            )?
        };
        unsafe { device.bind_image_memory(image, image_memory, 0)? };

        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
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

        let filter = if nearest_filter {
            vk::Filter::NEAREST
        } else {
            vk::Filter::LINEAR
        };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter)
                    .min_filter(filter)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let immutable_samplers = [sampler];
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&immutable_samplers)];
        let ds_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )?
        };
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        }];
        let ds_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = [ds_layout];
        let descriptor_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(&layouts),
            )?[0]
        };
        let img_desc = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_desc)];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let (pipeline_layout, pipeline) = create_graphics_pipeline(device, render_pass, ds_layout, true)?;

        Ok(Self {
            staging_buffers,
            staging_memories,
            staging_ptrs,
            image,
            image_memory,
            view,
            sampler,
            ds_layout,
            ds_pool,
            descriptor_set,
            pipeline_layout,
            pipeline,
            initialized: false,
            width,
            height,
        })
    }

    fn record_upload(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        slot_idx: usize,
        rgba: &[u8],
    ) {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if rgba.len() != expected {
            return;
        }
        let s = slot_idx % MAX_FRAMES_IN_FLIGHT;
        unsafe {
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), self.staging_ptrs[s], expected);
        }
        let old_layout = if self.initialized {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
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
                self.staging_buffers[s],
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_sample = vk::ImageMemoryBarrier::default()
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
                &[to_sample],
            );
        }
        self.initialized = true;
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.ds_pool, None);
            device.destroy_descriptor_set_layout(self.ds_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.image_memory, None);
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.unmap_memory(self.staging_memories[i]);
                device.destroy_buffer(self.staging_buffers[i], None);
                device.free_memory(self.staging_memories[i], None);
            }
        }
    }
}

pub struct VulkanAndroidPresenter {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: surface::Instance,
    android_surface_loader: android_surface::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    swapchain_loader: swapchain::Device,
    ahb_loader: ext_ahb::Device,
    ext_sem_fd: Option<external_semaphore_fd::Device>,
    queue: vk::Queue,
    queue_family: u32,
    present_mode_pref: PresentModePref,
    backend_label: String,

    render_pass: Option<vk::RenderPass>,
    render_pass_format: vk::Format,
    swapchain: Option<SwapchainResources>,
    surface_gen: u64,
    last_drawable_size: (u32, u32),

    ycbcr: Option<YcbcrPipelineState>,
    /// Zero-allocation Vulkan image/memory cache keyed by `(AHardwareBuffer_getId, width, height)`.
    ahb_cache: HashMap<(u64, u32, u32), CachedAhbImage>,
    hud_overlay: Option<RgbaOverlay>,
    boot_overlay: Option<RgbaOverlay>,
    ui_overlay: Option<RgbaOverlay>,

    command_pool: vk::CommandPool,
    frames: Vec<FrameSync>,
    frame_idx: usize,
    last_frame: Option<Arc<DecodedFrame>>,

    /// Lazily-created OpenXR stereo theater/AI-3D session when `XStreamXrActivity` is foreground.
    xr_session: Option<OpenXrStereoSession>,
    xr_gen: u64,

    pub presented_frames: u64,
    pub last_video_dims: (u32, u32),
    pub last_present_us: u64,
    pub last_fence_us: u64,
    pub last_acquire_us: u64,
    pub last_submit_us: u64,
}

impl VulkanAndroidPresenter {
    pub fn new(cfg: &RenderConfig) -> Result<Self> {
        // Wait briefly for SurfaceView.surfaceCreated if Activity just launched
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        let mut init_w = 0u32;
        let mut init_h = 0u32;
        let mut init_gen = 0u64;
        let mut init_win = std::ptr::null_mut();
        while Instant::now() < wait_deadline {
            init_win = unsafe {
                xb_android_acquire_native_window(&mut init_w, &mut init_h, &mut init_gen)
            };
            if !init_win.is_null() {
                break;
            }
            let mut scratch = Vec::new();
            android_input::wait_window_events(50, &mut scratch);
        }
        if init_win.is_null() {
            bail!("Timed out waiting for Android SurfaceView ANativeWindow");
        }

        let entry = unsafe { ash::Entry::load().context("Failed to load libvulkan.so")? };
        let app_name = CString::new("xstream")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 1, 0))
            .engine_name(&app_name)
            .engine_version(vk::make_api_version(0, 1, 1, 0))
            .api_version(vk::API_VERSION_1_1);

        let inst_exts = [surface::NAME.as_ptr(), android_surface::NAME.as_ptr()];
        let instance = unsafe {
            entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app_info)
                        .enabled_extension_names(&inst_exts),
                    None,
                )
                .context("vkCreateInstance failed on Android")?
        };
        let surface_loader = surface::Instance::new(&entry, &instance);
        let android_surface_loader = android_surface::Instance::new(&entry, &instance);

        let surface_khr = unsafe {
            android_surface_loader
                .create_android_surface(
                    &vk::AndroidSurfaceCreateInfoKHR::default()
                        .window(init_win.cast::<vk::ANativeWindow>()),
                    None,
                )
                .context("vkCreateAndroidSurfaceKHR failed")?
        };

        let required_dev_exts: [&CStr; 2] = [swapchain::NAME, ext_ahb::NAME];
        let (physical_device, queue_family, gpu_name, has_queue_foreign, has_ext_sem_fd) =
            pick_physical_device(&instance, &surface_loader, surface_khr, &required_dev_exts)?;

        let mut sync_fd_importable = false;
        if has_ext_sem_fd {
            let ext_sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            let mut ext_sem_props = vk::ExternalSemaphoreProperties::default();
            unsafe {
                instance.get_physical_device_external_semaphore_properties(
                    physical_device,
                    &ext_sem_info,
                    &mut ext_sem_props,
                );
            }
            sync_fd_importable = ext_sem_props
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE);
        }

        let queue_priorities = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities)];
        let mut dev_ext_ptrs: Vec<*const std::ffi::c_char> =
            required_dev_exts.iter().map(|s| s.as_ptr()).collect();
        if has_queue_foreign {
            dev_ext_ptrs.push(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME.as_ptr());
        }
        if has_ext_sem_fd && sync_fd_importable {
            dev_ext_ptrs.push(external_semaphore_fd::NAME.as_ptr());
        }
        let mut ycbcr_feat =
            vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);
        let device = unsafe {
            instance
                .create_device(
                    physical_device,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queue_ci)
                        .enabled_extension_names(&dev_ext_ptrs)
                        .push_next(&mut ycbcr_feat),
                    None,
                )
                .context("vkCreateDevice failed on Android")?
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = swapchain::Device::new(&instance, &device);
        let ahb_loader = ext_ahb::Device::new(&instance, &device);
        let ext_sem_fd = if has_ext_sem_fd && sync_fd_importable {
            Some(external_semaphore_fd::Device::new(&instance, &device))
        } else {
            None
        };

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(queue_family),
                None,
            )?
        };
        let cmd_bufs = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32),
            )?
        };
        let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for cmd_buf in cmd_bufs {
            let image_available =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };
            let decode_ready =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };
            let in_flight = unsafe {
                device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?
            };
            frames.push(FrameSync {
                image_available,
                decode_ready,
                in_flight,
                cmd_buf,
                pinned_frame: None,
                uncached_video: None,
            });
        }

        let sync_tag = if ext_sem_fd.is_some() {
            "SYNC_FD"
        } else {
            "Quest"
        };
        let mut presenter = Self {
            _entry: entry,
            instance,
            surface_loader,
            android_surface_loader,
            physical_device,
            device,
            swapchain_loader,
            ahb_loader,
            ext_sem_fd,
            queue,
            queue_family,
            present_mode_pref: cfg.present_mode,
            backend_label: format!("Vulkan 0-COPY ({gpu_name}, {sync_tag})"),
            render_pass: None,
            render_pass_format: vk::Format::UNDEFINED,
            swapchain: None,
            surface_gen: init_gen,
            last_drawable_size: (init_w.max(1), init_h.max(1)),
            ycbcr: None,
            ahb_cache: HashMap::with_capacity(MAX_CACHED_AHB_IMAGES),
            hud_overlay: None,
            boot_overlay: None,
            ui_overlay: None,
            command_pool,
            frames,
            frame_idx: 0,
            last_frame: None,
            xr_session: None,
            xr_gen: quest_xr::xr_generation(),
            presented_frames: 0,
            last_video_dims: (0, 0),
            last_present_us: 0,
            last_fence_us: 0,
            last_acquire_us: 0,
            last_submit_us: 0,
        };

        presenter.build_swapchain_for_surface(surface_khr, init_win, init_w, init_h)?;
        info!(
            "[VULKAN] Android Quest presenter ready: {} ({}x{})",
            presenter.backend_label,
            presenter.last_drawable_size.0,
            presenter.last_drawable_size.1
        );
        Ok(presenter)
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn set_window_title(&mut self, _title: &str) {}

    pub fn toggle_fullscreen(&mut self) -> Result<bool> {
        Ok(true)
    }

    pub fn set_cursor_auto_hide(&mut self, _enabled: bool) {}

    pub fn release_boot_texture(&mut self) {
        if let Some(mut boot) = self.boot_overlay.take() {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            boot.destroy(&self.device);
        }
    }

    pub fn drawable_size(&self) -> (u32, u32) {
        // Fast path: when surface generation is unchanged, return cached dimensions with 0 JNI/lock calls!
        let cur_gen = unsafe { xb_android_surface_generation() };
        if cur_gen == self.surface_gen
            && self.last_drawable_size.0 > 0
            && self.last_drawable_size.1 > 0
        {
            return self.last_drawable_size;
        }
        let mut w = 0u32;
        let mut h = 0u32;
        let mut surf_gen = 0u64;
        let win = unsafe { xb_android_acquire_native_window(&mut w, &mut h, &mut surf_gen) };
        if !win.is_null() {
            unsafe { xb_android_release_native_window(win) };
            if w > 0 && h > 0 {
                return (w, h);
            }
        }
        self.last_drawable_size
    }

    pub fn poll_events(&mut self, out: &mut Vec<RawAndroidWinEvent>) {
        android_input::poll_window_events(out);
    }

    pub fn wait_events(&mut self, timeout_ms: u32, out: &mut Vec<RawAndroidWinEvent>) {
        android_input::wait_window_events(timeout_ms, out);
    }

    pub fn wait_events_with_live_resize<F>(
        &mut self,
        timeout_ms: u32,
        out: &mut Vec<RawAndroidWinEvent>,
        mut on_resize: F,
    ) where
        F: FnMut(u32, u32, &mut dyn FnMut(&[u8], u32, u32)),
    {
        android_input::wait_window_events(timeout_ms, out);
        // If panel was resized, immediately invoke callback directly into present_rgba (0 Vec clone!)
        if let Some(ev) = out.iter().rev().find(|e| e.kind == WIN_EVENT_RESIZED)
            && ev.width > 0
            && ev.height > 0
        {
            let dw = ev.width;
            let dh = ev.height;
            let mut present = |rgba: &[u8], w: u32, h: u32| {
                let _ = self.present_rgba(rgba, w, h);
            };
            on_resize(dw, dh, &mut present);
        }
    }

    fn ensure_swapchain_ready(&mut self) -> Result<bool> {
        let cur_gen = unsafe { xb_android_surface_generation() };
        if self.swapchain.is_some() && cur_gen == self.surface_gen {
            return Ok(true);
        }
        self.recreate_swapchain_from_current_window()
    }

    fn recreate_swapchain_from_current_window(&mut self) -> Result<bool> {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.clear_inflight_video_slots();
        self.destroy_swapchain();

        let mut w = 0u32;
        let mut h = 0u32;
        let mut surf_gen = 0u64;
        let win = unsafe { xb_android_acquire_native_window(&mut w, &mut h, &mut surf_gen) };
        self.surface_gen = surf_gen;
        if win.is_null() {
            return Ok(false);
        }

        let surface_khr = unsafe {
            self.android_surface_loader
                .create_android_surface(
                    &vk::AndroidSurfaceCreateInfoKHR::default()
                        .window(win.cast::<vk::ANativeWindow>()),
                    None,
                )
                .context("vkCreateAndroidSurfaceKHR failed on surface recreate")?
        };
        self.build_swapchain_for_surface(surface_khr, win, w, h)?;
        Ok(true)
    }

    fn build_swapchain_for_surface(
        &mut self,
        surface_khr: vk::SurfaceKHR,
        native_window: *mut c_void,
        hint_w: u32,
        hint_h: u32,
    ) -> Result<()> {
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, surface_khr)?
        };
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(self.physical_device, surface_khr)?
        };
        let modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(self.physical_device, surface_khr)?
        };

        let surf_fmt = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::R8G8B8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            })
            .or_else(|| formats.first().copied())
            .ok_or_else(|| anyhow!("No Vulkan surface formats available on Quest"))?;

        let present_mode = choose_present_mode(&modes, self.present_mode_pref);
        let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.width > 0 {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: hint_w
                    .max(1)
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: hint_h
                    .max(1)
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut desired_images = caps.min_image_count + 1;
        if caps.max_image_count > 0 && desired_images > caps.max_image_count {
            desired_images = caps.max_image_count;
        }
        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface_khr)
            .min_image_count(desired_images)
            .image_format(surf_fmt.format)
            .image_color_space(surf_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true);

        let handle = unsafe { self.swapchain_loader.create_swapchain(&sc_info, None)? };
        let images = unsafe { self.swapchain_loader.get_swapchain_images(handle)? };

        if self.render_pass.is_none() || self.render_pass_format != surf_fmt.format {
            self.destroy_render_pass_dependents();
            let rp = create_render_pass(&self.device, surf_fmt.format)?;
            self.render_pass = Some(rp);
            self.render_pass_format = surf_fmt.format;
            self.hud_overlay = Some(RgbaOverlay::new(
                &self.instance,
                self.physical_device,
                &self.device,
                rp,
                HUD_WIDTH,
                HUD_HEIGHT,
                true,
            )?);
            self.boot_overlay = Some(RgbaOverlay::new(
                &self.instance,
                self.physical_device,
                &self.device,
                rp,
                BOOT_WIDTH,
                BOOT_HEIGHT,
                true,
            )?);
        }
        let rp = self.render_pass.expect("render pass initialized");

        let mut views = Vec::with_capacity(images.len());
        let mut framebuffers = Vec::with_capacity(images.len());
        let mut render_finished = Vec::with_capacity(images.len());
        for &img in &images {
            let view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(surf_fmt.format)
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
            let att = [view];
            let fb = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(rp)
                        .attachments(&att)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )?
            };
            let sem = unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
            views.push(view);
            framebuffers.push(fb);
            render_finished.push(sem);
        }

        self.last_drawable_size = (extent.width.max(1), extent.height.max(1));
        self.swapchain = Some(SwapchainResources {
            surface_khr,
            native_window,
            handle,
            format: surf_fmt.format,
            extent,
            present_mode,
            images,
            views,
            framebuffers,
            render_finished,
        });
        debug!(
            "[VULKAN] Swapchain created: {}x{} fmt={:?} mode={:?}",
            extent.width, extent.height, surf_fmt.format, present_mode
        );
        Ok(())
    }

    fn destroy_swapchain(&mut self) {
        if let Some(sc) = self.swapchain.take() {
            unsafe {
                for sem in sc.render_finished {
                    self.device.destroy_semaphore(sem, None);
                }
                for fb in sc.framebuffers {
                    self.device.destroy_framebuffer(fb, None);
                }
                for view in sc.views {
                    self.device.destroy_image_view(view, None);
                }
                self.swapchain_loader.destroy_swapchain(sc.handle, None);
                self.surface_loader.destroy_surface(sc.surface_khr, None);
                if !sc.native_window.is_null() {
                    xb_android_release_native_window(sc.native_window);
                }
            }
        }
    }

    fn destroy_render_pass_dependents(&mut self) {
        self.clear_inflight_video_slots();
        if let Some(mut y) = self.ycbcr.take() {
            destroy_ycbcr_state(&self.device, &mut y);
        }
        if let Some(mut o) = self.hud_overlay.take() {
            o.destroy(&self.device);
        }
        if let Some(mut o) = self.boot_overlay.take() {
            o.destroy(&self.device);
        }
        if let Some(mut o) = self.ui_overlay.take() {
            o.destroy(&self.device);
        }
        if let Some(rp) = self.render_pass.take() {
            unsafe { self.device.destroy_render_pass(rp, None) };
        }
    }

    fn clear_ahb_cache(&mut self) {
        let pool_and_fallback = self
            .ycbcr
            .as_ref()
            .map(|y| (y.ds_pool, y.descriptor_sets));
        for (_, imp) in self.ahb_cache.drain() {
            if let Some((pool, fallbacks)) = pool_and_fallback
                && imp.desc_set != vk::DescriptorSet::null()
                && !fallbacks.contains(&imp.desc_set)
            {
                let _ = unsafe { self.device.free_descriptor_sets(pool, &[imp.desc_set]) };
            }
            destroy_cached_ahb(&self.device, imp);
        }
    }

    fn clear_inflight_video_slots(&mut self) {
        for slot in &mut self.frames {
            if let Some(imp) = slot.uncached_video.take() {
                destroy_cached_ahb(&self.device, imp);
            }
            slot.pinned_frame = None;
        }
        self.clear_ahb_cache();
        self.last_frame = None;
    }

    /// Ensures Hybrid 2D <-> OpenXR mode matches the foreground Android Activity cleanly.
    /// Returns `true` if OpenXR stereo mode is currently active and ready to render.
    fn sync_hybrid_xr_mode(&mut self) -> bool {
        let in_xr = quest_xr::is_in_xr_mode();
        let cur_gen = quest_xr::xr_generation();

        if !in_xr {
            if self.xr_session.is_some() {
                info!("[HYBRID] Exiting OpenXR session -> resuming 2D multitasking panel");
                self.xr_session = None;
            }
            self.xr_gen = cur_gen;
            return false;
        }

        // If XStreamXrActivity was recreated with a new generation, rebuild OpenXR cleanly
        if self.xr_session.is_some() && cur_gen != self.xr_gen {
            self.xr_session = None;
        }
        self.xr_gen = cur_gen;

        if self.xr_session.is_none() {
            // Release 2D panel swapchain & cached AHB memory before starting OpenXR
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.clear_inflight_video_slots();
            self.destroy_swapchain();
            match OpenXrStereoSession::new() {
                Ok(sess) => {
                    info!("[HYBRID] OpenXR stereo theater ACTIVE");
                    self.xr_session = Some(sess);
                }
                Err(e) => {
                    warn!("[HYBRID] OpenXR startup failed ({e:#}); returning to 2D panel");
                    quest_xr::request_xr_mode(false);
                    return false;
                }
            }
        }
        true
    }

    pub fn present_boot_screen(&mut self, rgba: &[u8]) -> Result<()> {
        self.present_rgba(rgba, BOOT_WIDTH, BOOT_HEIGHT)
    }

    pub fn present_rgba(&mut self, rgba: &[u8], img_w: u32, img_h: u32) -> Result<()> {
        if self.sync_hybrid_xr_mode() {
            if let Some(xr) = self.xr_session.as_mut() {
                match xr.present_rgba(rgba, img_w, img_h) {
                    Ok(XrFrameStatus::Exited) => {
                        self.xr_session = None;
                        quest_xr::request_xr_mode(false);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        warn!("[OPENXR] present_rgba error ({e:#}); returning to 2D panel");
                        self.xr_session = None;
                        quest_xr::request_xr_mode(false);
                    }
                }
            }
            return Ok(());
        }
        if !self.ensure_swapchain_ready()? {
            return Ok(());
        }
        let rp = match self.render_pass {
            Some(rp) => rp,
            None => return Ok(()),
        };

        let use_boot = img_w == BOOT_WIDTH && img_h == BOOT_HEIGHT;
        if use_boot && self.boot_overlay.is_none() {
            self.boot_overlay = Some(RgbaOverlay::new(
                &self.instance,
                self.physical_device,
                &self.device,
                rp,
                BOOT_WIDTH,
                BOOT_HEIGHT,
                true,
            )?);
        } else if !use_boot {
            let needs_alloc = self
                .ui_overlay
                .as_ref()
                .is_none_or(|o| o.width != img_w || o.height != img_h);
            if needs_alloc {
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                if let Some(mut old) = self.ui_overlay.take() {
                    old.destroy(&self.device);
                }
                self.ui_overlay = Some(RgbaOverlay::new(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    rp,
                    img_w,
                    img_h,
                    false,
                )?);
            }
        }

        let slot_idx = self.frame_idx;
        let fence = self.frames[slot_idx].in_flight;
        let img_avail = self.frames[slot_idx].image_available;
        let cmd = self.frames[slot_idx].cmd_buf;

        unsafe {
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        // Release any previous video import pinned in this completed slot
        if let Some(imp) = self.frames[slot_idx].uncached_video.take() {
            destroy_cached_ahb(&self.device, imp);
        }
        self.frames[slot_idx].pinned_frame = None;
        // When returning from active video streaming to Cloud UI / BIOS, release cached AHB memory
        if !self.ahb_cache.is_empty() {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.clear_inflight_video_slots();
        }

        let sc = self.swapchain.as_ref().expect("swapchain ready");
        let acquire_res = unsafe {
            self.swapchain_loader
                .acquire_next_image(sc.handle, u64::MAX, img_avail, vk::Fence::null())
        };
        let (image_index, suboptimal) = match acquire_res {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                let _ = self.recreate_swapchain_from_current_window();
                return Ok(());
            }
            Err(e) => return Err(anyhow!("vkAcquireNextImageKHR failed: {e:?}")),
        };

        let extent = sc.extent;
        let framebuffer = sc.framebuffers[image_index as usize];
        let render_finished = sc.render_finished[image_index as usize];
        let sc_handle = sc.handle;

        unsafe {
            self.device.reset_fences(&[fence])?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        let overlay = if use_boot {
            self.boot_overlay.as_mut().expect("boot overlay")
        } else {
            self.ui_overlay.as_mut().expect("ui overlay")
        };
        overlay.record_upload(&self.device, cmd, slot_idx, rgba);

        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .clear_values(&clear);

        let (dx, dy, dw, dh) = compute_aspect_rect(extent.width, extent.height, img_w, img_h);
        let viewport = vk::Viewport {
            x: dx as f32,
            y: dy as f32,
            width: dw as f32,
            height: dh as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: dx, y: dy },
            extent: vk::Extent2D {
                width: dw,
                height: dh,
            },
        };

        unsafe {
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, overlay.pipeline);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                overlay.pipeline_layout,
                0,
                &[overlay.descriptor_set],
                &[],
            );
            self.device.cmd_draw(cmd, 3, 1, 0, 0);
            self.device.cmd_end_render_pass(cmd);
            self.device.end_command_buffer(cmd)?;

            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let cmds = [cmd];
            let sig_sems = [render_finished];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device.queue_submit(self.queue, &submit, fence)?;

            let swapchains = [sc_handle];
            let indices = [image_index];
            let present_res = self.swapchain_loader.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&sig_sems)
                    .swapchains(&swapchains)
                    .image_indices(&indices),
            );
            if suboptimal || matches!(present_res, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
                let _ = self.recreate_swapchain_from_current_window();
            } else if let Err(e) = present_res {
                warn!("Vulkan Android RGBA present error: {e:?}");
            }
        }

        self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(())
    }

    pub fn present_frame(
        &mut self,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        self.present_frame_with_fresher(frame, hud_overlay, || None)
    }

    pub fn present_frame_with_fresher<F>(
        &mut self,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        let arc_frame = Arc::new(frame);
        self.last_frame = Some(Arc::clone(&arc_frame));
        self.present_arc_frame(arc_frame, hud_overlay, take_fresher)
    }

    pub fn present_cached_hud(&mut self, hud_overlay: Option<(&[u8], bool)>) -> Result<()> {
        self.present_cached_hud_with_fresher(hud_overlay, || None)
    }

    pub fn present_cached_hud_with_fresher<F>(
        &mut self,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        let Some(frame) = self.last_frame.clone() else {
            return Ok(());
        };
        self.present_arc_frame(frame, hud_overlay, take_fresher)
    }

    fn present_arc_frame<F>(
        &mut self,
        frame: Arc<DecodedFrame>,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        let started = Instant::now();
        if self.sync_hybrid_xr_mode() {
            if let Some(xr) = self.xr_session.as_mut() {
                match xr.present_video_frame(Arc::clone(&frame), hud_overlay, take_fresher) {
                    Ok((XrFrameStatus::Rendered, used_frame)) => {
                        self.presented_frames += 1;
                        self.last_video_dims = (used_frame.width, used_frame.height);
                        self.last_frame = Some(used_frame);
                        self.last_present_us = started.elapsed().as_micros() as u64;
                        self.last_fence_us = 0;
                        self.last_acquire_us = xr.last_wait_us;
                        self.last_submit_us = xr.last_submit_us;
                    }
                    Ok((XrFrameStatus::SessionIdle, _)) => {}
                    Ok((XrFrameStatus::Exited, _)) => {
                        self.xr_session = None;
                        quest_xr::request_xr_mode(false);
                    }
                    Err(e) => {
                        warn!("[OPENXR] present_video_frame error ({e:#}); returning to 2D panel");
                        self.xr_session = None;
                        quest_xr::request_xr_mode(false);
                    }
                }
            }
            return Ok(());
        }
        if !self.ensure_swapchain_ready()? {
            return Ok(());
        }
        let rp = match self.render_pass {
            Some(rp) => rp,
            None => return Ok(()),
        };
        let Some(ahb_void) = frame.ahardware_buffer() else {
            bail!("Decoded frame did not carry an Android AHardwareBuffer");
        };
        let ahb_ptr = ahb_void.cast::<vk::AHardwareBuffer>();

        let slot_idx = self.frame_idx;
        let fence = self.frames[slot_idx].in_flight;
        let img_avail = self.frames[slot_idx].image_available;
        let decode_ready = self.frames[slot_idx].decode_ready;
        let cmd = self.frames[slot_idx].cmd_buf;

        let fence_t0 = Instant::now();
        unsafe {
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        let fence_us = fence_t0.elapsed().as_micros() as u64;
        let prep_t0 = Instant::now();
        if let Some(old_imp) = self.frames[slot_idx].uncached_video.take() {
            destroy_cached_ahb(&self.device, old_imp);
        }
        self.frames[slot_idx].pinned_frame = None;

        // Zero-allocation fast path: look up cached VkImage + pre-bound VkDescriptorSet by AHB ID!
        let ahb_id = frame.ahardware_buffer_id();
        let cache_key = ahb_id.map(|id| (id, frame.width, frame.height));
        let cache_hit = cache_key
            .is_some_and(|k| self.ycbcr.is_some() && self.ahb_cache.contains_key(&k));

        let (vid_image, vid_descriptor_set, vid_w, vid_h, uncached_to_store) = if cache_hit {
            let entry = self.ahb_cache.get(&cache_key.unwrap()).unwrap();
            (
                entry.image,
                entry.desc_set,
                entry.width,
                entry.height,
                None,
            )
        } else {
            // Cache miss (first 6 frames or format change): query AHB properties & import once
            let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
            let (ahb_alloc_size, ahb_mem_type_bits) = {
                let mut ahb_props =
                    vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
                unsafe {
                    self.ahb_loader
                        .get_android_hardware_buffer_properties(ahb_ptr, &mut ahb_props)
                        .context("vkGetAndroidHardwareBufferPropertiesANDROID failed")?;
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
            let needs_ycbcr_rebuild = self.ycbcr.as_ref().is_none_or(|y| y.key != ycbcr_key);
            if needs_ycbcr_rebuild {
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                self.clear_inflight_video_slots();
                if let Some(mut old_y) = self.ycbcr.take() {
                    destroy_ycbcr_state(&self.device, &mut old_y);
                }
                self.ycbcr = Some(create_ycbcr_pipeline_state(
                    &self.device,
                    rp,
                    ycbcr_key,
                    fmt_props.sampler_ycbcr_conversion_components,
                )?);
            } else if cache_key.is_some() && self.ahb_cache.len() >= MAX_CACHED_AHB_IMAGES {
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                self.clear_ahb_cache();
            }

            let (ycbcr_conv, ds_pool, ds_layout, fallback_ds) = {
                let y = self.ycbcr.as_ref().expect("ycbcr ready");
                (
                    y.conversion,
                    y.ds_pool,
                    y.ds_layout,
                    y.descriptor_sets[slot_idx % MAX_FRAMES_IN_FLIGHT],
                )
            };
            let mut imported = import_ahb_image(
                &self.instance,
                self.physical_device,
                &self.device,
                ahb_ptr,
                frame.width,
                frame.height,
                ahb_alloc_size,
                ahb_mem_type_bits,
                &fmt_props,
                ycbcr_conv,
            )?;
            let desc_set = if cache_key.is_some() {
                let layouts = [ds_layout];
                unsafe {
                    self.device
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(ds_pool)
                                .set_layouts(&layouts),
                        )
                        .map(|v| v[0])
                        .unwrap_or(fallback_ds)
                }
            } else {
                fallback_ds
            };
            let img_desc = [vk::DescriptorImageInfo::default()
                .image_view(imported.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_desc)];
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            imported.desc_set = desc_set;

            if let Some(key) = cache_key {
                let (img, w, h) = (imported.image, imported.width, imported.height);
                self.ahb_cache.insert(key, imported);
                (img, desc_set, w, h, None)
            } else {
                let (img, w, h) = (imported.image, imported.width, imported.height);
                (img, desc_set, w, h, Some(imported))
            }
        };

        let ycbcr = self.ycbcr.as_ref().expect("ycbcr pipeline ready");

        // Import Qualcomm Venus hardware decode fence as a Vulkan SYNC_FD wait semaphore (0ms CPU wait!)
        let mut has_decode_wait = false;
        if let Some(fence_fd) = frame.take_ahb_acquire_fence() {
            if let Some(ref sem_fd_loader) = self.ext_sem_fd {
                let import_sem = vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(decode_ready)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .fd(fence_fd);
                match unsafe { sem_fd_loader.import_semaphore_fd(&import_sem) } {
                    Ok(()) => {
                        has_decode_wait = true;
                    }
                    Err(e) => {
                        warn!("vkImportSemaphoreFdKHR(SYNC_FD) failed ({e:?}); falling back to poll");
                        wait_and_close_sync_fd(fence_fd);
                    }
                }
            } else {
                wait_and_close_sync_fd(fence_fd);
            }
        }

        let prep_us = prep_t0.elapsed().as_micros() as u64;
        let sc = self.swapchain.as_ref().expect("swapchain ready");
        let acq_t0 = Instant::now();
        let acquire_res = unsafe {
            self.swapchain_loader
                .acquire_next_image(sc.handle, u64::MAX, img_avail, vk::Fence::null())
        };
        let acquire_us = acq_t0.elapsed().as_micros() as u64;
        let rec_t0 = Instant::now();
        let (image_index, suboptimal) = match acquire_res {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                if let Some(imp) = uncached_to_store {
                    destroy_cached_ahb(&self.device, imp);
                }
                let _ = self.recreate_swapchain_from_current_window();
                return Ok(());
            }
            Err(e) => {
                if let Some(imp) = uncached_to_store {
                    destroy_cached_ahb(&self.device, imp);
                }
                return Err(anyhow!("vkAcquireNextImageKHR failed: {e:?}"));
            }
        };

        let extent = sc.extent;
        let framebuffer = sc.framebuffers[image_index as usize];
        let render_finished = sc.render_finished[image_index as usize];
        let sc_handle = sc.handle;

        unsafe {
            self.device.reset_fences(&[fence])?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        // Transition imported AHB image to SHADER_READ_ONLY_OPTIMAL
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
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[ahb_barrier],
            );
        }

        if let Some((hud_rgba, dirty)) = hud_overlay
            && dirty
            && let Some(hud) = self.hud_overlay.as_mut()
        {
            hud.record_upload(&self.device, cmd, slot_idx, hud_rgba);
        }

        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .clear_values(&clear);

        let (vx, vy, vw, vh) = compute_aspect_rect(extent.width, extent.height, vid_w, vid_h);
        let vid_vp = vk::Viewport {
            x: vx as f32,
            y: vy as f32,
            width: vw as f32,
            height: vh as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let vid_sc = vk::Rect2D {
            offset: vk::Offset2D { x: vx, y: vy },
            extent: vk::Extent2D {
                width: vw,
                height: vh,
            },
        };

        unsafe {
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, ycbcr.pipeline);
            self.device.cmd_set_viewport(cmd, 0, &[vid_vp]);
            self.device.cmd_set_scissor(cmd, 0, &[vid_sc]);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                ycbcr.pipeline_layout,
                0,
                &[vid_descriptor_set],
                &[],
            );
            self.device.cmd_draw(cmd, 3, 1, 0, 0);

            if hud_overlay.is_some()
                && let Some(hud) = self.hud_overlay.as_ref()
                && hud.initialized
            {
                let pad = 16i32;
                let hud_w = (HUD_WIDTH as f32 * (extent.width as f32 / 1280.0).clamp(0.75, 1.5))
                    .round() as u32;
                let hud_h = ((hud_w as u64 * u64::from(HUD_HEIGHT)) / u64::from(HUD_WIDTH)) as u32;
                let hud_w = hud_w.min(extent.width.saturating_sub(32)).max(1);
                let hud_h = hud_h.min(extent.height.saturating_sub(32)).max(1);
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
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, hud.pipeline);
                self.device.cmd_set_viewport(cmd, 0, &[hud_vp]);
                self.device.cmd_set_scissor(cmd, 0, &[hud_sc]);
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    hud.pipeline_layout,
                    0,
                    &[hud.descriptor_set],
                    &[],
                );
                self.device.cmd_draw(cmd, 3, 1, 0, 0);
            }

            self.device.cmd_end_render_pass(cmd);
            self.device.end_command_buffer(cmd)?;

            let wait_sems_two = [img_avail, decode_ready];
            let wait_stages_two = [
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            ];
            let wait_sems_one = [img_avail];
            let wait_stages_one = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let (wait_sems, wait_stages): (&[vk::Semaphore], &[vk::PipelineStageFlags]) =
                if has_decode_wait {
                    (&wait_sems_two, &wait_stages_two)
                } else {
                    (&wait_sems_one, &wait_stages_one)
                };

            let cmds = [cmd];
            let sig_sems = [render_finished];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(wait_sems)
                .wait_dst_stage_mask(wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device.queue_submit(self.queue, &submit, fence)?;
            // Capture CPU record+submit duration BEFORE queue_present/swapchain recreate for accurate ADPF!
            let rec_us = rec_t0.elapsed().as_micros() as u64;

            let swapchains = [sc_handle];
            let indices = [image_index];
            let present_res = self.swapchain_loader.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&sig_sems)
                    .swapchains(&swapchains)
                    .image_indices(&indices),
            );

            self.frames[slot_idx].uncached_video = uncached_to_store;
            self.frames[slot_idx].pinned_frame = Some(Arc::clone(&frame));

            if suboptimal || matches!(present_res, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
                let _ = self.recreate_swapchain_from_current_window();
            } else if let Err(e) = present_res {
                warn!("Vulkan Android video present error: {e:?}");
            }

            self.presented_frames += 1;
            self.last_video_dims = (frame.width, frame.height);
            self.last_present_us = started.elapsed().as_micros() as u64;
            self.last_fence_us = fence_us;
            self.last_acquire_us = acquire_us;
            self.last_submit_us = prep_us.saturating_add(rec_us);
            self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES_IN_FLIGHT;
        }

        Ok(())
    }
}

impl Drop for VulkanAndroidPresenter {
    fn drop(&mut self) {
        self.xr_session = None;
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.destroy_render_pass_dependents();
        self.destroy_swapchain();
        for slot in &mut self.frames {
            unsafe {
                self.device.destroy_semaphore(slot.image_available, None);
                self.device.destroy_semaphore(slot.decode_ready, None);
                self.device.destroy_fence(slot.in_flight, None);
            }
        }
        unsafe {
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_ycbcr_pipeline_state(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    key: YcbcrFormatKey,
    components: vk::ComponentMapping,
) -> Result<YcbcrPipelineState> {
    let mut ext_fmt = vk::ExternalFormatANDROID::default().external_format(key.external_format);
    let mut conv_info = vk::SamplerYcbcrConversionCreateInfo::default()
        .format(key.format)
        .ycbcr_model(key.model)
        .ycbcr_range(key.range)
        .components(components)
        .x_chroma_offset(key.x_chroma)
        .y_chroma_offset(key.y_chroma)
        .chroma_filter(if key.linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        })
        .force_explicit_reconstruction(false);
    if key.external_format != 0 {
        conv_info = conv_info.push_next(&mut ext_fmt);
    }
    let conversion = unsafe { device.create_sampler_ycbcr_conversion(&conv_info, None)? };

    let mut conv_bind = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
    let filter = if key.linear_filter {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let sampler = unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .unnormalized_coordinates(false)
                .push_next(&mut conv_bind),
            None,
        )?
    };

    let immutable_samplers = [sampler];
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .immutable_samplers(&immutable_samplers)];
    let ds_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?
    };

    let max_sets = (MAX_CACHED_AHB_IMAGES + MAX_FRAMES_IN_FLIGHT + 4) as u32;
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        descriptor_count: max_sets,
    }];
    let ds_pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                .max_sets(max_sets)
                .pool_sizes(&pool_sizes),
            None,
        )?
    };
    let set_layouts = [ds_layout; MAX_FRAMES_IN_FLIGHT];
    let alloc_sets = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(ds_pool)
                .set_layouts(&set_layouts),
        )?
    };
    let descriptor_sets = [alloc_sets[0], alloc_sets[1]];

    let (pipeline_layout, pipeline) =
        create_graphics_pipeline(device, render_pass, ds_layout, false)?;

    Ok(YcbcrPipelineState {
        key,
        conversion,
        sampler,
        ds_layout,
        ds_pool,
        descriptor_sets,
        pipeline_layout,
        pipeline,
    })
}

fn destroy_ycbcr_state(device: &ash::Device, y: &mut YcbcrPipelineState) {
    unsafe {
        device.destroy_pipeline(y.pipeline, None);
        device.destroy_pipeline_layout(y.pipeline_layout, None);
        device.destroy_descriptor_pool(y.ds_pool, None);
        device.destroy_descriptor_set_layout(y.ds_layout, None);
        device.destroy_sampler(y.sampler, None);
        device.destroy_sampler_ycbcr_conversion(y.conversion, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn import_ahb_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    ahb: *mut vk::AHardwareBuffer,
    width: u32,
    height: u32,
    ahb_alloc_size: vk::DeviceSize,
    ahb_mem_type_bits: u32,
    fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    ycbcr_conversion: vk::SamplerYcbcrConversion,
) -> Result<CachedAhbImage> {
    let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
    let mut ext_fmt =
        vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
    let mut img_ci = vk::ImageCreateInfo::default()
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
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut ext_mem_img);
    if fmt_props.external_format != 0 {
        img_ci = img_ci.push_next(&mut ext_fmt);
    }
    let image = unsafe { device.create_image(&img_ci, None)? };

    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let mem_type = find_memory_type(&mem_props, ahb_mem_type_bits)
        .ok_or_else(|| anyhow!("No compatible Vulkan memory type for AHardwareBuffer"))?;
    let mut import_info = vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(ahb);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(ahb_alloc_size)
        .memory_type_index(mem_type)
        .push_next(&mut import_info)
        .push_next(&mut dedicated);
    let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("vkAllocateMemory(AHardwareBuffer) failed: {e:?}"));
        }
    };
    if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
        unsafe {
            device.free_memory(memory, None);
            device.destroy_image(image, None);
        }
        return Err(anyhow!("vkBindImageMemory(AHardwareBuffer) failed: {e:?}"));
    }

    let mut conv_info = vk::SamplerYcbcrConversionInfo::default().conversion(ycbcr_conversion);
    let view = match unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt_props.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut conv_info),
            None,
        )
    } {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return Err(anyhow!("vkCreateImageView(AHardwareBuffer) failed: {e:?}"));
        }
    };

    Ok(CachedAhbImage {
        image,
        memory,
        view,
        desc_set: vk::DescriptorSet::null(),
        width: width.max(1),
        height: height.max(1),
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
        let _ = libc::poll(&mut pfd, 1, 16);
        libc::close(fd);
    }
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &surface::Instance,
    surface_khr: vk::SurfaceKHR,
    required_exts: &[&CStr],
) -> Result<(vk::PhysicalDevice, u32, String, bool, bool)> {
    let devs = unsafe { instance.enumerate_physical_devices()? };
    for pd in devs {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
        let has_ext = |target: &CStr| {
            exts.iter().any(|e| {
                let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                name == target
            })
        };
        if !required_exts.iter().all(|req| has_ext(req)) {
            continue;
        }
        let has_queue_foreign = has_ext(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
        let has_ext_sem_fd = has_ext(external_semaphore_fd::NAME);
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        for (idx, q) in qfams.iter().enumerate() {
            let idx_u32 = idx as u32;
            let gfx = q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let pres = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pd, idx_u32, surface_khr)
                    .unwrap_or(false)
            };
            if gfx && pres {
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Ok((pd, idx_u32, name, has_queue_foreign, has_ext_sem_fd));
            }
        }
    }
    bail!("No Vulkan GPU on Android supports swapchain + AHardwareBuffer external memory")
}

fn choose_present_mode(modes: &[vk::PresentModeKHR], pref: PresentModePref) -> vk::PresentModeKHR {
    let order: &[vk::PresentModeKHR] = match pref {
        PresentModePref::Mailbox => &[
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::IMMEDIATE,
        ],
        PresentModePref::Immediate => &[
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::FIFO,
        ],
        PresentModePref::Fifo => &[vk::PresentModeKHR::FIFO],
    };
    for &m in order {
        if modes.contains(&m) {
            return m;
        }
    }
    vk::PresentModeKHR::FIFO
}

fn create_render_pass(device: &ash::Device, format: vk::Format) -> Result<vk::RenderPass> {
    let color_att = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)];
    let dep = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let rp = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&color_att)
                .subpasses(&subpass)
                .dependencies(&dep),
            None,
        )?
    };
    Ok(rp)
}

fn create_graphics_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    ds_layout: vk::DescriptorSetLayout,
    alpha_blend: bool,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let vert_spv = fullscreen_triangle_vert_spv();
    let frag_spv = ycbcr_sample_frag_spv();
    let vert_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_spv), None)?
    };
    let frag_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_spv), None)?
    };

    let entry_name = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(entry_name),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(alpha_blend)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let set_layouts = [ds_layout];
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )?
    };
    let pipe_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];
    let pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
            .map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines failed: {e:?}"))?[0]
    };

    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }
    Ok((layout, pipeline))
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0 {
            return Some(i);
        }
    }
    None
}

fn find_memory_type_with_flags(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Some(i);
        }
    }
    None
}
