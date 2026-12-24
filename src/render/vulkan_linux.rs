//! Raw `ash` Vulkan zero-copy `VA-API -> DMA-BUF (DRM_PRIME_2) -> VK_KHR_sampler_ycbcr_conversion`
//! renderer for Linux / SteamOS (Steam Deck OLED RDNA 2 / Mesa RADV).
//!
//! Architecture invariants:
//! - Never copies decoded pixels to CPU RAM.
//! - Caches imported `VkImage` + `VkDeviceMemory` + `VkImageView` + `VkDescriptorSet` keyed by
//!   `(VASurfaceID, width, height)` so steady-state frames perform zero `vaExportSurfaceHandle`
//!   syscalls and zero Vulkan allocations.
//! - Keeps the owning `DecodedFrame` (`AVFrame` ref) pinned per in-flight swapchain slot until its
//!   `VkFence` signals so VCN never overwrites a `VASurfaceID` while RADV is sampling it.
//! - Defaults to `VK_PRESENT_MODE_MAILBOX_KHR` (tear-free, latest-frame swapchain) with optional
//!   `VK_PRESENT_MODE_IMMEDIATE_KHR` (`--present-mode immediate`) and `FIFO` fallback.

use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::spirv::{fullscreen_triangle_vert_spv, ycbcr_sample_frag_spv};
use crate::render::{PresentModePref, RenderConfig, compute_aspect_rect};
use crate::video::decoder::{DecodedFrame, DrmPrimeSurface, export_dmabuf_sync_file};
use anyhow::{Context, Result, anyhow, bail};
use ash::khr::{external_memory_fd, external_semaphore_fd, surface, swapchain};
use ash::vk::{self, Handle};
use sdl2::VideoSubsystem;
use sdl2::video::{FullscreenType, Window};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::unix::io::RawFd;
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, info, warn};

const MAX_FRAMES_IN_FLIGHT: usize = 2;
/// Descriptor pool capacity sized to hold both old and new resolution surfaces simultaneously
/// during stall-free deferred retirement on mid-stream resolution switches (zero vkDeviceWaitIdle!).
const MAX_CACHED_SURFACES: u32 = 64;
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Per-frame microsecond breakdown of Vulkan presentation stages for flight-recorder diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct VulkanPresentTimings {
    pub total_us: u64,
    pub fence_us: u64,
    pub acquire_us: u64,
    pub submit_us: u64,
    pub present_call_us: u64,
    pub image_index: u32,
    pub vcn_gpu_sync_ok: bool,
    pub swapped_fresher: bool,
}

struct CachedVaapiImage {
    image: vk::Image,
    memories: Vec<vk::DeviceMemory>,
    /// Duplicated DMA-BUF fds kept solely for `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (closed on eviction).
    dmabuf_fds: Vec<RawFd>,
    view: vk::ImageView,
    descriptor_set: vk::DescriptorSet,
    width: u32,
    height: u32,
    acquired_once: bool,
}

struct FrameSync {
    image_available: vk::Semaphore,
    /// Temporary-imported DMA-BUF `SYNC_FD` semaphores (up to 2 objects for disjoint NV12) so
    /// RDNA2 fragment shading waits directly on AMD VCN completion with zero CPU `vaSyncSurface`.
    vcn_ready: [vk::Semaphore; 2],
    in_flight: vk::Fence,
    cmd_buf: vk::CommandBuffer,
    pinned_frame: Option<Arc<DecodedFrame>>,
}

struct SwapchainResources {
    handle: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    /// One render-finished semaphore per swapchain image (per Vulkan WSI spec; avoids reuse races).
    render_finished: Vec<vk::Semaphore>,
}

struct HudVulkanOverlay {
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

impl HudVulkanOverlay {
    #[allow(clippy::type_complexity)]
    fn alloc_backing(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<(
        [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
        [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
        [*mut u8; MAX_FRAMES_IN_FLIGHT],
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
    )> {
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
            .ok_or_else(|| anyhow!("No HOST_VISIBLE|HOST_COHERENT Vulkan memory for HUD staging"))?;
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

        // Device-local optimal RGBA8 texture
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
            .ok_or_else(|| anyhow!("No device memory type for HUD image"))?;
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

        Ok((
            staging_buffers,
            staging_memories,
            staging_ptrs,
            image,
            image_memory,
            view,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        width: u32,
        height: u32,
        nearest_filter: bool,
        alpha_blend: bool,
    ) -> Result<Self> {
        let (staging_buffers, staging_memories, staging_ptrs, image, image_memory, view) =
            Self::alloc_backing(instance, physical_device, device, width, height)?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(if nearest_filter {
                        vk::Filter::NEAREST
                    } else {
                        vk::Filter::LINEAR
                    })
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let ds_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&binding)),
                None,
            )?
        };

        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1);
        let ds_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            )?
        };

        let descriptor_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(std::slice::from_ref(&ds_layout)),
            )?[0]
        };

        let img_desc = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_desc));
        unsafe { device.update_descriptor_sets(&[write], &[]) };

        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&ds_layout)),
                None,
            )?
        };
        let pipeline = create_fullscreen_pipeline(device, render_pass, pipeline_layout, alpha_blend)?;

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

    /// Reallocates only the image + double-buffered staging backing on resize, preserving the
    /// compiled `VkPipeline`, `VkDescriptorPool`, and `VkSampler` (zero SPIR-V recompile!).
    fn resize(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        new_w: u32,
        new_h: u32,
    ) -> Result<()> {
        let (staging_buffers, staging_memories, staging_ptrs, image, image_memory, view) =
            Self::alloc_backing(instance, physical_device, device, new_w, new_h)?;
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.image_memory, None);
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.unmap_memory(self.staging_memories[i]);
                device.destroy_buffer(self.staging_buffers[i], None);
                device.free_memory(self.staging_memories[i], None);
            }
        }
        self.staging_buffers = staging_buffers;
        self.staging_memories = staging_memories;
        self.staging_ptrs = staging_ptrs;
        self.image = image;
        self.image_memory = image_memory;
        self.view = view;
        self.width = new_w;
        self.height = new_h;
        self.initialized = false;

        let img_desc = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_desc));
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    unsafe fn destroy(&self, device: &ash::Device) {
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

pub struct VulkanLinuxPresenter {
    window: Window,
    fullscreen: bool,
    present_pref: PresentModePref,
    backend_label: String,

    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    graphics_queue_family: u32,
    device: ash::Device,
    graphics_queue: vk::Queue,
    swapchain_loader: swapchain::Device,
    ext_mem_fd_loader: external_memory_fd::Device,
    ext_sem_fd_loader: Option<external_semaphore_fd::Device>,
    gpu_sync_enabled: bool,
    gpu_sync_exports: u64,
    gpu_sync_fallbacks: u64,
    observed_color_range_full: Option<bool>,
    observed_color_space_bt709: Option<bool>,

    render_pass: vk::RenderPass,
    swapchain_res: SwapchainResources,

    ycbcr_conversion: vk::SamplerYcbcrConversion,
    ycbcr_sampler: vk::Sampler,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    hud_overlay: HudVulkanOverlay,
    /// Full-screen retro BIOS boot console texture (640x400, nearest-filtered 2x on Deck OLED).
    boot_overlay: HudVulkanOverlay,
    /// Lazy-allocated full-screen UI texture (e.g. 1280x720 Xbox Cloud Gaming UI, linear-filtered).
    ui_overlay: Option<HudVulkanOverlay>,

    command_pool: vk::CommandPool,
    frames: Vec<FrameSync>,
    frame_idx: usize,

    /// Zero-copy DMA-BUF image cache keyed by `(VASurfaceID, width, height)`.
    surface_cache: HashMap<(u32, u32, u32), CachedVaapiImage>,
    /// Surfaces retired on mid-stream resolution change (`(retire_after_present, image)`), destroyed
    /// lazily after `MAX_FRAMES_IN_FLIGHT` subsequent fence completions (zero `vkDeviceWaitIdle` stall!).
    retired_surfaces: Vec<(u64, CachedVaapiImage)>,
    /// Shared handle to the most recently presented VA-API frame (holds zero extra VASurfaceIDs
    /// since it shares the same `Arc` pinned in the active `FrameSync` slot), allowing instant
    /// HUD toggles/redraws even when incoming video frames pause during a Wi-Fi stall.
    last_frame: Option<Arc<DecodedFrame>>,
    cached_dims: (u32, u32),
    needs_swapchain_recreate: bool,

    pub presented_frames: u64,
    pub last_video_dims: (u32, u32),
    pub last_present_us: u64,
    pub last_timings: VulkanPresentTimings,
}

impl VulkanLinuxPresenter {
    pub fn new(video: &VideoSubsystem, cfg: &RenderConfig, allow_gpu_vcn_sync: bool) -> Result<Self> {
        let mut builder = video.window(&cfg.title, cfg.initial_width, cfg.initial_height);
        builder.position_centered().resizable().vulkan();
        if cfg.fullscreen {
            builder.fullscreen_desktop();
        }
        let window = builder
            .build()
            .map_err(|e| anyhow!("Failed to create SDL2 Vulkan window: {e}"))?;

        let entry = unsafe { ash::Entry::load().context("Failed to load libvulkan.so.1")? };

        // Query exact Wayland/X11 instance extensions required by SDL2
        let sdl_exts = window
            .vulkan_instance_extensions()
            .map_err(|e| anyhow!("SDL2 vulkan_instance_extensions failed: {e}"))?;
        let ext_cstrings: Vec<CString> = sdl_exts
            .iter()
            .map(|s| CString::new(*s))
            .collect::<std::result::Result<_, _>>()?;
        let ext_ptrs: Vec<*const i8> = ext_cstrings.iter().map(|s| s.as_ptr()).collect();

        let app_name = CString::new("xstream")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .engine_name(&app_name)
            .engine_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(vk::API_VERSION_1_1);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs);

        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .context("vkCreateInstance failed")?
        };
        let surface_loader = surface::Instance::new(&entry, &instance);

        let raw_surface = window
            .vulkan_create_surface(instance.handle().as_raw() as usize)
            .map_err(|e| anyhow!("SDL2 vulkan_create_surface failed: {e}"))?;
        let surface_khr = vk::SurfaceKHR::from_raw(raw_surface);

        let required_dev_exts: [&CStr; 4] = [
            swapchain::NAME,
            external_memory_fd::NAME,
            vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
            vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME,
        ];

        let (
            physical_device,
            graphics_queue_family,
            gpu_name,
            has_ext_sem_fd,
            has_image_format_list,
        ) = pick_physical_device(&instance, &surface_loader, surface_khr, &required_dev_exts)?;

        let mut sync_fd_importable = false;
        if allow_gpu_vcn_sync && has_ext_sem_fd {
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
        let gpu_sync_enabled = allow_gpu_vcn_sync && has_ext_sem_fd && sync_fd_importable;

        let queue_priorities = [1.0f32];
        let queue_create_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&queue_priorities);

        let mut ycbcr_features =
            vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);

        let mut dev_ext_ptrs: Vec<*const i8> = required_dev_exts.iter().map(|c| c.as_ptr()).collect();
        if has_image_format_list {
            dev_ext_ptrs.push(vk::KHR_IMAGE_FORMAT_LIST_NAME.as_ptr());
        }
        if gpu_sync_enabled {
            dev_ext_ptrs.push(external_semaphore_fd::NAME.as_ptr());
        }
        let dev_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&dev_ext_ptrs)
            .push_next(&mut ycbcr_features);

        let device = unsafe {
            instance
                .create_device(physical_device, &dev_create_info, None)
                .context("vkCreateDevice (with DMA-BUF + DRM modifier + YCbCr) failed")?
        };
        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };
        let swapchain_loader = swapchain::Device::new(&instance, &device);
        let ext_mem_fd_loader = external_memory_fd::Device::new(&instance, &device);
        let ext_sem_fd_loader = if gpu_sync_enabled {
            Some(external_semaphore_fd::Device::new(&instance, &device))
        } else {
            None
        };

        // Choose swapchain format + render pass
        let surface_format = choose_surface_format(&surface_loader, physical_device, surface_khr)?;
        let render_pass = create_render_pass(&device, surface_format.format)?;

        let (win_w, win_h) = window.vulkan_drawable_size();
        let swapchain_res = create_swapchain_resources(
            &surface_loader,
            &swapchain_loader,
            &device,
            physical_device,
            surface_khr,
            render_pass,
            surface_format,
            vk::Extent2D {
                width: win_w.max(1),
                height: win_h.max(1),
            },
            cfg.present_mode,
            vk::SwapchainKHR::null(),
        )?;

        // Hardware BT.709 NV12 YCbCr conversion + immutable combined sampler
        let ycbcr_info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .ycbcr_model(vk::SamplerYcbcrModelConversion::YCBCR_709)
            .ycbcr_range(vk::SamplerYcbcrRange::ITU_NARROW)
            .components(vk::ComponentMapping::default())
            .x_chroma_offset(vk::ChromaLocation::COSITED_EVEN)
            .y_chroma_offset(vk::ChromaLocation::COSITED_EVEN)
            .chroma_filter(vk::Filter::LINEAR)
            .force_explicit_reconstruction(false);

        let ycbcr_conversion = unsafe {
            device
                .create_sampler_ycbcr_conversion(&ycbcr_info, None)
                .context("vkCreateSamplerYcbcrConversion(NV12 BT.709) failed")?
        };

        let mut sampler_ycbcr_chain =
            vk::SamplerYcbcrConversionInfo::default().conversion(ycbcr_conversion);
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .unnormalized_coordinates(false)
            .push_next(&mut sampler_ycbcr_chain);
        let ycbcr_sampler = unsafe {
            device
                .create_sampler(&sampler_info, None)
                .context("vkCreateSampler(YCbCr) failed")?
        };

        let immutable_samplers = [ycbcr_sampler];
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&immutable_samplers);
        let ds_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        let descriptor_set_layout = unsafe {
            device
                .create_descriptor_set_layout(&ds_layout_info, None)
                .context("vkCreateDescriptorSetLayout failed")?
        };

        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(MAX_CACHED_SURFACES);
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(MAX_CACHED_SURFACES)
            .pool_sizes(std::slice::from_ref(&pool_size));
        let descriptor_pool = unsafe {
            device
                .create_descriptor_pool(&pool_info, None)
                .context("vkCreateDescriptorPool failed")?
        };

        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout));
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&pipeline_layout_info, None)
                .context("vkCreatePipelineLayout failed")?
        };

        let pipeline = create_fullscreen_pipeline(&device, render_pass, pipeline_layout, false)?;
        let hud_overlay = HudVulkanOverlay::new(
            &instance,
            physical_device,
            &device,
            render_pass,
            HUD_WIDTH,
            HUD_HEIGHT,
            false,
            true,
        )?;
        let boot_overlay = HudVulkanOverlay::new(
            &instance,
            physical_device,
            &device,
            render_pass,
            BOOT_WIDTH,
            BOOT_HEIGHT,
            true,
            false,
        )?;

        let cmd_pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(graphics_queue_family);
        let command_pool = unsafe {
            device
                .create_command_pool(&cmd_pool_info, None)
                .context("vkCreateCommandPool failed")?
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let cmd_bufs = unsafe {
            device
                .allocate_command_buffers(&alloc_info)
                .context("vkAllocateCommandBuffers failed")?
        };

        let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for cmd_buf in cmd_bufs {
            let sem_info = vk::SemaphoreCreateInfo::default();
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let image_available = unsafe { device.create_semaphore(&sem_info, None)? };
            let vcn_ready_0 = unsafe { device.create_semaphore(&sem_info, None)? };
            let vcn_ready_1 = unsafe { device.create_semaphore(&sem_info, None)? };
            let in_flight = unsafe { device.create_fence(&fence_info, None)? };
            frames.push(FrameSync {
                image_available,
                vcn_ready: [vcn_ready_0, vcn_ready_1],
                in_flight,
                cmd_buf,
                pinned_frame: None,
            });
        }

        let mode_str = match swapchain_res.present_mode {
            vk::PresentModeKHR::IMMEDIATE => "IMMEDIATE",
            vk::PresentModeKHR::MAILBOX => "MAILBOX",
            _ => "FIFO",
        };
        let sync_str = if gpu_sync_enabled {
            "GPU-FENCE"
        } else {
            "CPU-VASYNC"
        };
        let wsi_driver = video.current_video_driver().to_ascii_uppercase();
        let backend_label = format!("VK DMA-BUF [{wsi_driver}/{mode_str}/{sync_str}] ({gpu_name})");
        info!("Initialized {backend_label}");

        Ok(Self {
            window,
            fullscreen: cfg.fullscreen,
            present_pref: cfg.present_mode,
            backend_label,
            _entry: entry,
            instance,
            surface_loader,
            surface: surface_khr,
            physical_device,
            graphics_queue_family,
            device,
            graphics_queue,
            swapchain_loader,
            ext_mem_fd_loader,
            ext_sem_fd_loader,
            gpu_sync_enabled,
            gpu_sync_exports: 0,
            gpu_sync_fallbacks: 0,
            observed_color_range_full: None,
            observed_color_space_bt709: None,
            render_pass,
            swapchain_res,
            ycbcr_conversion,
            ycbcr_sampler,
            descriptor_set_layout,
            descriptor_pool,
            pipeline_layout,
            pipeline,
            hud_overlay,
            boot_overlay,
            ui_overlay: None,
            command_pool,
            frames,
            frame_idx: 0,
            surface_cache: HashMap::new(),
            retired_surfaces: Vec::new(),
            last_frame: None,
            cached_dims: (0, 0),
            needs_swapchain_recreate: false,
            presented_frames: 0,
            last_video_dims: (0, 0),
            last_present_us: 0,
            last_timings: VulkanPresentTimings::default(),
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn supports_gpu_vcn_sync(&self) -> bool {
        self.gpu_sync_enabled
    }

    pub fn sync_stats(&self) -> (u64, u64, bool, Option<bool>, Option<bool>) {
        (
            self.gpu_sync_exports,
            self.gpu_sync_fallbacks,
            self.gpu_sync_enabled,
            self.observed_color_range_full,
            self.observed_color_space_bt709,
        )
    }

    pub fn swapchain_debug_info(&self) -> String {
        format!(
            "images={} mode={:?} extent={}x{} in_flight={} vcn_sync={}",
            self.swapchain_res.images.len(),
            self.swapchain_res.present_mode,
            self.swapchain_res.extent.width,
            self.swapchain_res.extent.height,
            MAX_FRAMES_IN_FLIGHT,
            if self.gpu_sync_enabled {
                "GPU-FENCE(DMA_BUF_SYNC_FILE)"
            } else {
                "CPU-VASYNC"
            }
        )
    }

    pub fn display_mode_summary(&self) -> String {
        let idx = self.window.display_index().unwrap_or(0);
        if let Ok(m) = self.window.subsystem().current_display_mode(idx) {
            format!("{}x{}@{}Hz", m.w, m.h, m.refresh_rate)
        } else if let Ok(m) = self.window.display_mode() {
            format!("{}x{}@{}Hz", m.w, m.h, m.refresh_rate)
        } else {
            let (w, h) = self.window.size();
            format!("{w}x{h}@?Hz")
        }
    }

    pub fn set_window_title(&mut self, title: &str) {
        let _ = self.window.set_title(title);
    }

    pub fn on_resize(&mut self) {
        self.needs_swapchain_recreate = true;
    }

    pub fn drawable_size(&self) -> (u32, u32) {
        self.window.size()
    }

    /// Flushes all cached VA-API DMA-BUF imports and in-flight frame references without touching
    /// the swapchain (safe to call before `s2idle` sleep or reconnect so ~150-250 MB of VA-API
    /// VRAM and the old `VADisplay` are freed immediately).
    pub fn release_video_resources(&mut self) {
        let all_fences = [self.frames[0].in_flight, self.frames[1].in_flight];
        unsafe {
            let _ = self.device.wait_for_fences(&all_fences, true, u64::MAX);
        }
        self.last_frame = None;
        for f in &mut self.frames {
            f.pinned_frame = None;
        }
        self.clear_surface_cache();
        self.reap_retired_surfaces(true);
        self.cached_dims = (0, 0);
    }

    /// Releases the Cloud UI full-screen texture + staging buffers (~8-16 MB) when gameplay starts;
    /// recreated lazily on demand when returning to the Cloud UI.
    pub fn release_ui_overlay(&mut self) {
        if let Some(old) = self.ui_overlay.take() {
            let all_fences = [self.frames[0].in_flight, self.frames[1].in_flight];
            unsafe {
                let _ = self.device.wait_for_fences(&all_fences, true, u64::MAX);
                old.destroy(&self.device);
            }
        }
    }

    /// Flushes all cached VA-API DMA-BUF imports and in-flight frame references before a new
    /// `VideoDecoder` starts (e.g. after Steam Deck sleep/wake reconnect). Without this, the new
    /// decoder's freshly allocated `VASurfaceID`s (`0, 1, 2...`) collide with stale pre-sleep
    /// `VkImage`s in `surface_cache` and flicker old frozen frames back and forth.
    pub fn reset_for_new_stream(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.last_frame = None;
        for f in &mut self.frames {
            f.pinned_frame = None;
        }
        self.clear_surface_cache();
        self.reap_retired_surfaces(true);
        self.cached_dims = (0, 0);
        self.needs_swapchain_recreate = true;
    }

    /// Presents the full-screen retro BIOS boot console (no video frame required). Used while
    /// signing in / waking the Xbox / negotiating WebRTC so the user never stares at a black
    /// screen. Nearest-filtered, aspect-fit, letterboxed on pure black.
    pub fn present_boot_screen(&mut self, rgba: &[u8]) -> Result<()> {
        if rgba.len() != (BOOT_WIDTH * BOOT_HEIGHT * 4) as usize {
            bail!("boot console RGBA buffer has wrong size");
        }
        self.present_overlay_rgba(rgba, true)
    }

    /// Presents an arbitrary RGBA8888 UI frame (e.g. 1280x720 Xbox Cloud UI), linear-filtered.
    pub fn present_rgba(&mut self, rgba: &[u8], img_w: u32, img_h: u32) -> Result<()> {
        if rgba.len() != (img_w * img_h * 4) as usize {
            bail!("UI RGBA buffer has wrong size");
        }
        let need_resize = self
            .ui_overlay
            .as_ref()
            .is_some_and(|ov| ov.width != img_w || ov.height != img_h);
        if self.ui_overlay.is_none() {
            let created = HudVulkanOverlay::new(
                &self.instance,
                self.physical_device,
                &self.device,
                self.render_pass,
                img_w,
                img_h,
                false,
                false,
            )?;
            self.ui_overlay = Some(created);
        } else if need_resize {
            let all_fences = [self.frames[0].in_flight, self.frames[1].in_flight];
            unsafe {
                let _ = self.device.wait_for_fences(&all_fences, true, u64::MAX);
            }
            if let Some(ov) = self.ui_overlay.as_mut() {
                ov.resize(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    img_w,
                    img_h,
                )?;
            }
        }
        self.present_overlay_rgba(rgba, false)
    }

    fn present_overlay_rgba(&mut self, rgba: &[u8], use_boot: bool) -> Result<()> {
        if self.needs_swapchain_recreate {
            self.recreate_swapchain()?;
        }
        let slot = self.frame_idx;
        let fence = self.frames[slot].in_flight;
        unsafe {
            // Double-buffered staging buffers let CPU/GPU pipeline across MAX_FRAMES_IN_FLIGHT = 2!
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .context("vkWaitForFences(boot) failed")?;
        }
        self.frames[slot].pinned_frame = None;

        let image_available = self.frames[slot].image_available;
        let cmd_buf = self.frames[slot].cmd_buf;
        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain_res.handle,
                200_000_000,
                image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquire {
            Ok((idx, suboptimal)) => {
                if suboptimal {
                    self.needs_swapchain_recreate = true;
                }
                idx
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain()?;
                return Ok(());
            }
            Err(e) => bail!("vkAcquireNextImageKHR(boot) failed: {e:?}"),
        };
        let render_finished = self.swapchain_res.render_finished[image_index as usize];
        let ov = if use_boot {
            &mut self.boot_overlay
        } else {
            self.ui_overlay
                .as_mut()
                .expect("ui_overlay initialized before present_overlay_rgba")
        };
        let ov_w = ov.width;
        let ov_h = ov.height;

        unsafe {
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), ov.staging_ptrs[slot], rgba.len());

            self.device.reset_fences(&[fence])?;
            self.device
                .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let old_layout = if ov.initialized {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            let to_dst = vk::ImageMemoryBarrier::default()
                .src_access_mask(if ov.initialized {
                    vk::AccessFlags::SHADER_READ
                } else {
                    vk::AccessFlags::empty()
                })
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(ov.image)
                .subresource_range(range);
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                if ov.initialized {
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
                    width: ov_w,
                    height: ov_h,
                    depth: 1,
                });
            self.device.cmd_copy_buffer_to_image(
                cmd_buf,
                ov.staging_buffers[slot],
                ov.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_read = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(ov.image)
                .subresource_range(range);
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
            ov.initialized = true;
            let ov_pipeline = ov.pipeline;
            let ov_pipeline_layout = ov.pipeline_layout;
            let ov_descriptor_set = ov.descriptor_set;

            let clear_val = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            };
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.swapchain_res.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_res.extent,
                })
                .clear_values(std::slice::from_ref(&clear_val));
            self.device
                .cmd_begin_render_pass(cmd_buf, &rp_begin, vk::SubpassContents::INLINE);

            let (vx, vy, vw, vh) = compute_aspect_rect(
                self.swapchain_res.extent.width,
                self.swapchain_res.extent.height,
                ov_w,
                ov_h,
            );
            self.device.cmd_set_viewport(
                cmd_buf,
                0,
                &[vk::Viewport {
                    x: vx as f32,
                    y: vy as f32,
                    width: vw as f32,
                    height: vh as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd_buf,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: vx, y: vy },
                    extent: vk::Extent2D {
                        width: vw,
                        height: vh,
                    },
                }],
            );
            self.device.cmd_bind_pipeline(
                cmd_buf,
                vk::PipelineBindPoint::GRAPHICS,
                ov_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                cmd_buf,
                vk::PipelineBindPoint::GRAPHICS,
                ov_pipeline_layout,
                0,
                &[ov_descriptor_set],
                &[],
            );
            self.device.cmd_draw(cmd_buf, 3, 1, 0, 0);
            self.device.cmd_end_render_pass(cmd_buf);
            self.device.end_command_buffer(cmd_buf)?;

            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let submit_info = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&image_available))
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&cmd_buf))
                .signal_semaphores(std::slice::from_ref(&render_finished));
            self.device
                .queue_submit(self.graphics_queue, &[submit_info], fence)
                .context("vkQueueSubmit(boot) failed")?;

            let swapchains = [self.swapchain_res.handle];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(std::slice::from_ref(&render_finished))
                .swapchains(&swapchains)
                .image_indices(&indices);
            match self
                .swapchain_loader
                .queue_present(self.graphics_queue, &present_info)
            {
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.needs_swapchain_recreate = true;
                }
                Ok(false) => {}
                Err(e) => bail!("vkQueuePresentKHR(boot) failed: {e:?}"),
            }
        }
        self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(())
    }

    pub fn toggle_fullscreen(&mut self) -> Result<bool> {
        let next = !self.fullscreen;
        let mode = if next {
            FullscreenType::Desktop
        } else {
            FullscreenType::Off
        };
        self.window
            .set_fullscreen(mode)
            .map_err(|e| anyhow!("Failed to toggle Vulkan fullscreen: {e}"))?;
        self.fullscreen = next;
        self.needs_swapchain_recreate = true;
        Ok(next)
    }

    pub fn present_frame(
        &mut self,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<bool> {
        self.present_frame_with_fresher(frame, hud_overlay, || None)
    }

    /// Presents a VA-API zero-copy frame, waiting on the GPU fence and acquiring the next swapchain
    /// image BEFORE invoking `take_fresher()`. If a newer frame finished decoding while we waited
    /// on fence/acquire (e.g. under FIFO or Gamescope backpressure), it is swapped in immediately.
    /// Returns `Ok(true)` if a frame was actually submitted and presented, or `Ok(false)` on a
    /// transient `TIMEOUT`/`OUT_OF_DATE` acquire skip so callers don't drop dirty HUD state or
    /// count phantom frames.
    pub fn present_frame_with_fresher<F>(
        &mut self,
        mut frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        let started = Instant::now();
        if self.needs_swapchain_recreate {
            self.recreate_swapchain()?;
        }

        // Wait for this in-flight slot's previous GPU work BEFORE acquiring & checking take_fresher.
        let t_fence = Instant::now();
        let slot = self.frame_idx;
        let fence = self.frames[slot].in_flight;
        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .context("vkWaitForFences failed")?;
        }
        let fence_us = t_fence.elapsed().as_micros() as u64;
        self.frames[slot].pinned_frame = None;
        self.reap_retired_surfaces(false);

        let image_available = self.frames[slot].image_available;
        let t_acq = Instant::now();
        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain_res.handle,
                200_000_000, // 200 ms cap so hidden Gamescope surfaces (sleep/overlay) never deadlock
                image_available,
                vk::Fence::null(),
            )
        };
        let acquire_us = t_acq.elapsed().as_micros() as u64;
        let image_index = match acquire {
            Ok((idx, suboptimal)) => {
                if suboptimal {
                    self.needs_swapchain_recreate = true;
                }
                idx
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(false),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain()?;
                return Ok(false);
            }
            Err(e) => bail!("vkAcquireNextImageKHR failed: {e:?}"),
        };

        // Swap in a fresher frame if one finished decoding while waiting on fence/acquire!
        let mut swapped_fresher = false;
        if let Some(newer) = take_fresher() {
            frame = newer;
            swapped_fresher = true;
        }

        let surface_id = frame
            .va_surface_id()
            .ok_or_else(|| anyhow!("Vulkan zero-copy renderer requires VA-API hardware frames"))?;
        let vid_w = frame.width;
        let vid_h = frame.height;
        if vid_w == 0 || vid_h == 0 {
            return Ok(false);
        }

        // Resolution changed mid-stream (e.g. 1080p <-> 1440p) -> defer-retire old cached
        // VASurfaceIDs without calling `vkDeviceWaitIdle()` so the render thread has 0.0 ms stall!
        if self.cached_dims != (0, 0) && self.cached_dims != (vid_w, vid_h) {
            self.last_frame = None;
            self.retire_surface_cache_deferred();
        }
        self.cached_dims = (vid_w, vid_h);

        let cache_key = (surface_id, vid_w, vid_h);
        if !self.surface_cache.contains_key(&cache_key) {
            if self.surface_cache.len() + self.retired_surfaces.len()
                >= MAX_CACHED_SURFACES as usize
            {
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                self.last_frame = None;
                for f in &mut self.frames {
                    f.pinned_frame = None;
                }
                self.clear_surface_cache();
                self.reap_retired_surfaces(true);
            }
            let prime = frame
                .export_drm_prime()
                .context("Zero-copy VA-API DRM_PRIME_2 export failed")?;
            if self.observed_color_range_full.is_none() {
                self.observed_color_range_full = Some(prime.info.color_range_full != 0);
                self.observed_color_space_bt709 = Some(prime.info.color_space_bt709 != 0);
            }
            let imported = self.import_drm_prime_image(prime)?;
            debug!(
                "Cached zero-copy Vulkan DMA-BUF image for VASurfaceID={surface_id} ({vid_w}x{vid_h})"
            );
            self.surface_cache.insert(cache_key, imported);
        }

        let shared_frame = Arc::new(frame);
        let (submit_us, present_call_us, vcn_gpu_sync_ok) = self.record_and_submit_surface(
            slot,
            image_index,
            cache_key,
            vid_w,
            vid_h,
            Arc::clone(&shared_frame),
            hud_overlay,
            true,
        )?;
        self.last_frame = Some(shared_frame);
        self.presented_frames += 1;
        self.last_video_dims = (vid_w, vid_h);
        let total_us = started.elapsed().as_micros() as u64;
        self.last_present_us = total_us;
        self.last_timings = VulkanPresentTimings {
            total_us,
            fence_us,
            acquire_us,
            submit_us,
            present_call_us,
            image_index,
            vcn_gpu_sync_ok,
            swapped_fresher,
        };
        Ok(true)
    }

    /// Re-presents the most recent zero-copy DMA-BUF video frame with an updated HUD overlay so
    /// toggling or updating the HUD remains instant even while incoming video frames are stalled.
    pub fn present_cached_hud(&mut self, hud_overlay: Option<(&[u8], bool)>) -> Result<bool> {
        let Some(shared_frame) = self.last_frame.as_ref().map(Arc::clone) else {
            return Ok(false);
        };
        let Some(surface_id) = shared_frame.va_surface_id() else {
            return Ok(false);
        };
        let vid_w = shared_frame.width;
        let vid_h = shared_frame.height;
        let cache_key = (surface_id, vid_w, vid_h);
        if vid_w == 0 || vid_h == 0 || !self.surface_cache.contains_key(&cache_key) {
            return Ok(false);
        }
        if self.needs_swapchain_recreate {
            self.recreate_swapchain()?;
        }
        // Wait for all in-flight slots before reusing the exact same cached DMA-BUF image so
        // its EXTERNAL queue ownership transitions are strictly serialized on the GPU.
        let slot = self.frame_idx;
        let all_fences = [self.frames[0].in_flight, self.frames[1].in_flight];
        unsafe {
            self.device
                .wait_for_fences(&all_fences, true, u64::MAX)
                .context("vkWaitForFences(all) failed")?;
        }
        self.frames[slot].pinned_frame = None;

        let image_available = self.frames[slot].image_available;
        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain_res.handle,
                200_000_000,
                image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquire {
            Ok((idx, suboptimal)) => {
                if suboptimal {
                    self.needs_swapchain_recreate = true;
                }
                idx
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(false),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain()?;
                return Ok(false);
            }
            Err(e) => bail!("vkAcquireNextImageKHR(cached_hud) failed: {e:?}"),
        };

        let _ = self.record_and_submit_surface(
            slot,
            image_index,
            cache_key,
            vid_w,
            vid_h,
            shared_frame,
            hud_overlay,
            false,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_and_submit_surface(
        &mut self,
        slot: usize,
        image_index: u32,
        cache_key: (u32, u32, u32),
        vid_w: u32,
        vid_h: u32,
        frame: Arc<DecodedFrame>,
        hud_overlay: Option<(&[u8], bool)>,
        wait_vcn_sync: bool,
    ) -> Result<(u64, u64, bool)> {
        let cached_entry = &self.surface_cache[&cache_key];
        let cached_image = cached_entry.image;
        let descriptor_set = cached_entry.descriptor_set;
        let acquired_once = cached_entry.acquired_once;
        let mut cached_dmabuf_fds = [-1 as RawFd; 2];
        let mut cached_dmabuf_count = 0usize;
        for &fd in cached_entry.dmabuf_fds.iter().take(2) {
            cached_dmabuf_fds[cached_dmabuf_count] = fd;
            cached_dmabuf_count += 1;
        }

        let fence = self.frames[slot].in_flight;
        let image_available = self.frames[slot].image_available;
        let cmd_buf = self.frames[slot].cmd_buf;
        let render_finished = self.swapchain_res.render_finished[image_index as usize];
        let t_sub = Instant::now();

        unsafe {
            self.device.reset_fences(&[fence])?;
            self.device
                .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cmd_buf, &begin_info)?;

            // Acquire external DMA-BUF from VA-API / VCN and invalidate GPU texture caches.
            // `srcStageMask = FRAGMENT_SHADER` chains properly with `waitDstStageMask = FRAGMENT_SHADER`
            // on our imported VCN `SYNC_FD` semaphore per the Vulkan Execution Dependency Chain spec!
            let acquire_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(if acquired_once {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::PREINITIALIZED
                })
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(self.graphics_queue_family)
                .image(cached_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[acquire_barrier],
            );

            // If telemetry HUD is visible and dirty, upload RGBA bitmap into this slot's staging buffer
            if let Some((rgba, dirty)) = hud_overlay
                && (dirty || !self.hud_overlay.initialized)
                && rgba.len() == (HUD_WIDTH * HUD_HEIGHT * 4) as usize
            {
                std::ptr::copy_nonoverlapping(
                    rgba.as_ptr(),
                    self.hud_overlay.staging_ptrs[slot],
                    rgba.len(),
                );
                let old_layout = if self.hud_overlay.initialized {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                };
                let to_dst = vk::ImageMemoryBarrier::default()
                    .src_access_mask(if self.hud_overlay.initialized {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::empty()
                    })
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.hud_overlay.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                self.device.cmd_pipeline_barrier(
                    cmd_buf,
                    if self.hud_overlay.initialized {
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
                        width: HUD_WIDTH,
                        height: HUD_HEIGHT,
                        depth: 1,
                    });
                self.device.cmd_copy_buffer_to_image(
                    cmd_buf,
                    self.hud_overlay.staging_buffers[slot],
                    self.hud_overlay.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let to_read = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.hud_overlay.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                self.device.cmd_pipeline_barrier(
                    cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_read],
                );
                self.hud_overlay.initialized = true;
            }

            let clear_val = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            };
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.swapchain_res.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_res.extent,
                })
                .clear_values(std::slice::from_ref(&clear_val));

            self.device
                .cmd_begin_render_pass(cmd_buf, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::GRAPHICS, self.pipeline);

            let (vx, vy, vw, vh) = compute_aspect_rect(
                self.swapchain_res.extent.width,
                self.swapchain_res.extent.height,
                vid_w,
                vid_h,
            );
            let viewport = vk::Viewport {
                x: vx as f32,
                y: vy as f32,
                width: vw as f32,
                height: vh as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: vx, y: vy },
                extent: vk::Extent2D {
                    width: vw,
                    height: vh,
                },
            };
            self.device.cmd_set_viewport(cmd_buf, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd_buf, 0, &[scissor]);

            self.device.cmd_bind_descriptor_sets(
                cmd_buf,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
            self.device.cmd_draw(cmd_buf, 3, 1, 0, 0);

            // Optional alpha-blended telemetry HUD pass inside the same render pass (0 cost when OFF)
            if hud_overlay.is_some() && self.hud_overlay.initialized {
                let max_w = self.swapchain_res.extent.width.saturating_sub(32).max(1);
                let scale = (f64::from(max_w) / f64::from(HUD_WIDTH)).min(1.0);
                let draw_w = ((f64::from(HUD_WIDTH) * scale).round() as u32).max(1);
                let draw_h = ((f64::from(HUD_HEIGHT) * scale).round() as u32).max(1);
                let hud_vp = vk::Viewport {
                    x: 16.0,
                    y: 16.0,
                    width: draw_w as f32,
                    height: draw_h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let hud_scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 16, y: 16 },
                    extent: vk::Extent2D {
                        width: draw_w,
                        height: draw_h,
                    },
                };
                self.device.cmd_bind_pipeline(
                    cmd_buf,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.hud_overlay.pipeline,
                );
                self.device.cmd_set_viewport(cmd_buf, 0, &[hud_vp]);
                self.device.cmd_set_scissor(cmd_buf, 0, &[hud_scissor]);
                self.device.cmd_bind_descriptor_sets(
                    cmd_buf,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.hud_overlay.pipeline_layout,
                    0,
                    &[self.hud_overlay.descriptor_set],
                    &[],
                );
                self.device.cmd_draw(cmd_buf, 3, 1, 0, 0);
            }

            self.device.cmd_end_render_pass(cmd_buf);

            // Release DMA-BUF back to external queue so VCN can safely reuse the surface after fence
            let release_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.graphics_queue_family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .image(cached_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release_barrier],
            );

            self.device.end_command_buffer(cmd_buf)?;

            // Build wait semaphore list: swapchain `image_available` + optional GPU-to-GPU VCN
            // DMA-BUF `sync_file` fence(s) so RDNA2 fragment shading waits directly on AMD VCN
            // completion without blocking the CPU in `vaSyncSurface()`.
            let mut wait_sems = [vk::Semaphore::null(); 3];
            let mut wait_stages = [vk::PipelineStageFlags::empty(); 3];
            wait_sems[0] = image_available;
            wait_stages[0] = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
            let mut wait_count = 1usize;
            let mut vcn_gpu_sync_ok = false;

            if wait_vcn_sync && self.gpu_sync_enabled {
                let mut sync_fds = [-1i32; 2];
                let mut fd_count = 0usize;
                let mut export_ok = cached_dmabuf_count > 0;
                for &dmabuf_fd in &cached_dmabuf_fds[..cached_dmabuf_count] {
                    if let Some(sfd) = export_dmabuf_sync_file(dmabuf_fd) {
                        sync_fds[fd_count] = sfd;
                        fd_count += 1;
                    } else {
                        export_ok = false;
                        break;
                    }
                }
                if export_ok && fd_count > 0 {
                    if let Some(ref ext_sem_fd) = self.ext_sem_fd_loader {
                        let mut import_ok = true;
                        for (i, sfd_slot) in sync_fds.iter_mut().take(fd_count).enumerate() {
                            let vcn_sem = self.frames[slot].vcn_ready[i];
                            let import_info = vk::ImportSemaphoreFdInfoKHR::default()
                                .semaphore(vcn_sem)
                                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                                .fd(*sfd_slot);
                            match ext_sem_fd.import_semaphore_fd(&import_info) {
                                Ok(()) => {
                                    // Per Vulkan spec, successful import transfers fd ownership to driver.
                                    *sfd_slot = -1;
                                    wait_sems[wait_count] = vcn_sem;
                                    wait_stages[wait_count] = vk::PipelineStageFlags::FRAGMENT_SHADER;
                                    wait_count += 1;
                                }
                                Err(e) => {
                                    if self.gpu_sync_fallbacks == 0 {
                                        warn!(
                                            "vkImportSemaphoreFdKHR(SYNC_FD) failed ({e:?}); falling back to CPU vaSyncSurface"
                                        );
                                    }
                                    import_ok = false;
                                    break;
                                }
                            }
                        }
                        for &sfd in &sync_fds[..fd_count] {
                            if sfd >= 0 {
                                libc::close(sfd);
                            }
                        }
                        if import_ok {
                            self.gpu_sync_exports += 1;
                            vcn_gpu_sync_ok = true;
                        } else {
                            wait_count = 1;
                            frame.va_sync_surface();
                            self.gpu_sync_fallbacks += 1;
                        }
                    } else {
                        for &sfd in &sync_fds[..fd_count] {
                            if sfd >= 0 {
                                libc::close(sfd);
                            }
                        }
                        frame.va_sync_surface();
                        self.gpu_sync_fallbacks += 1;
                    }
                } else {
                    for &sfd in &sync_fds[..fd_count] {
                        if sfd >= 0 {
                            libc::close(sfd);
                        }
                    }
                    if self.gpu_sync_fallbacks == 0 {
                        warn!(
                            "DMA_BUF_IOCTL_EXPORT_SYNC_FILE unavailable or failed; falling back to CPU vaSyncSurface"
                        );
                    }
                    frame.va_sync_surface();
                    self.gpu_sync_fallbacks += 1;
                }
            }

            let submit_info = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems[..wait_count])
                .wait_dst_stage_mask(&wait_stages[..wait_count])
                .command_buffers(std::slice::from_ref(&cmd_buf))
                .signal_semaphores(std::slice::from_ref(&render_finished));

            self.device
                .queue_submit(self.graphics_queue, &[submit_info], fence)
                .context("vkQueueSubmit failed")?;

            // Keep DecodedFrame alive until this fence completes!
            self.frames[slot].pinned_frame = Some(frame);
            let submit_us = t_sub.elapsed().as_micros() as u64;

            let swapchains = [self.swapchain_res.handle];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(std::slice::from_ref(&render_finished))
                .swapchains(&swapchains)
                .image_indices(&indices);

            let t_pres_call = Instant::now();
            match self
                .swapchain_loader
                .queue_present(self.graphics_queue, &present_info)
            {
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.needs_swapchain_recreate = true;
                }
                Ok(false) => {}
                Err(e) => bail!("vkQueuePresentKHR failed: {e:?}"),
            }
            let present_call_us = t_pres_call.elapsed().as_micros() as u64;
            if let Some(entry) = self.surface_cache.get_mut(&cache_key) {
                entry.acquired_once = true;
            }
            self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES_IN_FLIGHT;
            return Ok((submit_us, present_call_us, vcn_gpu_sync_ok));
        }
    }

    fn import_drm_prime_image(&self, mut prime: DrmPrimeSurface) -> Result<CachedVaapiImage> {
        let info = prime.info;
        if info.num_objects == 0 || info.num_layers == 0 {
            bail!("DRM_PRIME_2 export returned 0 objects or 0 layers");
        }

        // Extract plane 0 (Y) and plane 1 (UV) layout from either composed (1 layer, 2 planes)
        // or separate (2 layers, 1 plane each) VA-API DRM_PRIME_2 export.
        let (p0, p1) = if info.num_layers == 1 && info.layers[0].num_planes >= 2 {
            (info.layers[0].planes[0], info.layers[0].planes[1])
        } else if info.num_layers >= 2 {
            (info.layers[0].planes[0], info.layers[1].planes[0])
        } else {
            bail!(
                "Unsupported DRM_PRIME_2 NV12 layer topology: layers={}, planes[0]={}",
                info.num_layers,
                info.layers[0].num_planes
            );
        };

        let obj0_idx = p0.object_index as usize;
        let obj1_idx = p1.object_index as usize;
        if obj0_idx >= info.num_objects as usize || obj1_idx >= info.num_objects as usize {
            bail!("Invalid DRM_PRIME_2 object index");
        }

        let disjoint = obj0_idx != obj1_idx;
        let modifier = info.objects[obj0_idx].modifier;
        if modifier == DRM_FORMAT_MOD_INVALID {
            bail!("VA-API DRM_PRIME_2 returned DRM_FORMAT_MOD_INVALID");
        }
        let plane_layouts = [
            vk::SubresourceLayout {
                offset: u64::from(p0.offset),
                size: 0,
                row_pitch: u64::from(p0.pitch),
                array_pitch: 0,
                depth_pitch: 0,
            },
            vk::SubresourceLayout {
                offset: u64::from(p1.offset),
                size: 0,
                row_pitch: u64::from(p1.pitch),
                array_pitch: 0,
                depth_pitch: 0,
            },
        ];

        let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut drm_mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&plane_layouts);

        let flags = if disjoint {
            vk::ImageCreateFlags::DISJOINT
        } else {
            vk::ImageCreateFlags::empty()
        };

        let image_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(vk::Extent3D {
                width: info.width,
                height: info.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::PREINITIALIZED)
            .push_next(&mut ext_mem_img)
            .push_next(&mut drm_mod_info);

        struct ImportCleanup<'a> {
            device: &'a ash::Device,
            image: vk::Image,
            view: vk::ImageView,
            memories: Vec<vk::DeviceMemory>,
            dmabuf_fds: Vec<RawFd>,
            pending_fd: RawFd,
            armed: bool,
        }
        impl Drop for ImportCleanup<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                unsafe {
                    if self.pending_fd >= 0 {
                        libc::close(self.pending_fd);
                    }
                    for &fd in &self.dmabuf_fds {
                        if fd >= 0 {
                            libc::close(fd);
                        }
                    }
                    if self.view != vk::ImageView::null() {
                        self.device.destroy_image_view(self.view, None);
                    }
                    if self.image != vk::Image::null() {
                        self.device.destroy_image(self.image, None);
                    }
                    for &mem in &self.memories {
                        if mem != vk::DeviceMemory::null() {
                            self.device.free_memory(mem, None);
                        }
                    }
                }
            }
        }

        let image = unsafe {
            self.device
                .create_image(&image_info, None)
                .context("vkCreateImage(DRM_FORMAT_MODIFIER_EXT NV12) failed")?
        };
        let mut guard = ImportCleanup {
            device: &self.device,
            image,
            view: vk::ImageView::null(),
            memories: Vec::new(),
            dmabuf_fds: Vec::new(),
            pending_fd: -1,
            armed: true,
        };

        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };

        let intersect_fd_mem_bits = |img_bits: u32, fd: RawFd| -> u32 {
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            let res = unsafe {
                self.ext_mem_fd_loader.get_memory_fd_properties(
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                    fd,
                    &mut fd_props,
                )
            };
            match res {
                Ok(()) => {
                    let combined = img_bits & fd_props.memory_type_bits;
                    if combined != 0 {
                        combined
                    } else {
                        debug!(
                            "vkGetMemoryFdPropertiesKHR returned empty intersection (img=0x{img_bits:x} fd=0x{:x}); falling back to img bits",
                            fd_props.memory_type_bits
                        );
                        img_bits
                    }
                }
                Err(_) => img_bits,
            }
        };

        if !disjoint {
            let mem_req = unsafe { self.device.get_image_memory_requirements(image) };
            let fd = prime
                .take_fd(obj0_idx)
                .ok_or_else(|| anyhow!("Missing DMA-BUF fd for object {obj0_idx}"))?;
            guard.pending_fd = fd;
            if self.gpu_sync_enabled {
                let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                if dup_fd >= 0 {
                    guard.dmabuf_fds.push(dup_fd);
                }
            }
            let type_bits = intersect_fd_mem_bits(mem_req.memory_type_bits, fd);
            let mem_type = find_memory_type(&mem_props, type_bits)
                .ok_or_else(|| anyhow!("No compatible Vulkan memory type for DMA-BUF"))?;
            let alloc_size = mem_req.size.max(u64::from(info.objects[obj0_idx].size));

            let mut import_fd = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                .fd(fd);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(mem_type)
                .push_next(&mut import_fd)
                .push_next(&mut dedicated);

            let mem = unsafe {
                self.device
                    .allocate_memory(&alloc_info, None)
                    .context("vkAllocateMemory(DMA-BUF single object) failed")?
            };
            // On success, Vulkan takes ownership of `fd`.
            guard.pending_fd = -1;
            guard.memories.push(mem);
            unsafe { self.device.bind_image_memory(image, mem, 0)? };
        } else {
            // Disjoint 2-object NV12 import (Y plane in obj0, UV plane in obj1)
            let plane_aspects = [
                (vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, obj0_idx),
                (vk::ImageAspectFlags::MEMORY_PLANE_1_EXT, obj1_idx),
            ];
            let mut bind_plane_infos = [
                vk::BindImagePlaneMemoryInfo::default()
                    .plane_aspect(vk::ImageAspectFlags::MEMORY_PLANE_0_EXT),
                vk::BindImagePlaneMemoryInfo::default()
                    .plane_aspect(vk::ImageAspectFlags::MEMORY_PLANE_1_EXT),
            ];
            let mut plane_mems = [vk::DeviceMemory::null(); 2];

            for (i, (aspect, obj_idx)) in plane_aspects.iter().enumerate() {
                let mut plane_req_info =
                    vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(*aspect);
                let img_req_info = vk::ImageMemoryRequirementsInfo2::default()
                    .image(image)
                    .push_next(&mut plane_req_info);
                let mut mem_req2 = vk::MemoryRequirements2::default();
                unsafe {
                    self.device
                        .get_image_memory_requirements2(&img_req_info, &mut mem_req2);
                }

                let fd = prime
                    .take_fd(*obj_idx)
                    .ok_or_else(|| anyhow!("Missing DMA-BUF fd for disjoint object {obj_idx}"))?;
                guard.pending_fd = fd;
                if self.gpu_sync_enabled {
                    let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                    if dup_fd >= 0 {
                        guard.dmabuf_fds.push(dup_fd);
                    }
                }
                let type_bits =
                    intersect_fd_mem_bits(mem_req2.memory_requirements.memory_type_bits, fd);
                let mem_type = find_memory_type(&mem_props, type_bits)
                    .ok_or_else(|| anyhow!("No compatible Vulkan memory type for plane {i}"))?;
                let alloc_size = mem_req2
                    .memory_requirements
                    .size
                    .max(u64::from(info.objects[*obj_idx].size));

                let mut import_fd = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                    .fd(fd);
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(alloc_size)
                    .memory_type_index(mem_type)
                    .push_next(&mut import_fd);
                let mem = unsafe {
                    self.device
                        .allocate_memory(&alloc_info, None)
                        .context("vkAllocateMemory(DMA-BUF disjoint plane) failed")?
                };
                guard.pending_fd = -1;
                plane_mems[i] = mem;
                guard.memories.push(mem);
            }

            let (b0, b1) = bind_plane_infos.split_at_mut(1);
            let binds = [
                vk::BindImageMemoryInfo::default()
                    .image(image)
                    .memory(plane_mems[0])
                    .memory_offset(0)
                    .push_next(&mut b0[0]),
                vk::BindImageMemoryInfo::default()
                    .image(image)
                    .memory(plane_mems[1])
                    .memory_offset(0)
                    .push_next(&mut b1[0]),
            ];
            unsafe { self.device.bind_image_memory2(&binds)? };
        }

        let mut view_ycbcr =
            vk::SamplerYcbcrConversionInfo::default().conversion(self.ycbcr_conversion);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut view_ycbcr);
        let view = unsafe {
            self.device
                .create_image_view(&view_info, None)
                .context("vkCreateImageView(YCbCr NV12) failed")?
        };
        guard.view = view;

        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(std::slice::from_ref(&self.descriptor_set_layout));
        let descriptor_set = unsafe {
            self.device
                .allocate_descriptor_sets(&ds_alloc)
                .context("vkAllocateDescriptorSets failed")?[0]
        };

        let img_desc = vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_desc));
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };

        guard.armed = false;
        let memories = std::mem::take(&mut guard.memories);
        let dmabuf_fds = std::mem::take(&mut guard.dmabuf_fds);
        Ok(CachedVaapiImage {
            image,
            memories,
            dmabuf_fds,
            view,
            descriptor_set,
            width: info.width,
            height: info.height,
            acquired_once: false,
        })
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let (win_w, win_h) = self.window.vulkan_drawable_size();
        if win_w == 0 || win_h == 0 {
            return Ok(());
        }

        let old_handle = self.swapchain_res.handle;
        let surface_format =
            choose_surface_format(&self.surface_loader, self.physical_device, self.surface)?;
        let new_res = create_swapchain_resources(
            &self.surface_loader,
            &self.swapchain_loader,
            &self.device,
            self.physical_device,
            self.surface,
            self.render_pass,
            surface_format,
            vk::Extent2D {
                width: win_w,
                height: win_h,
            },
            self.present_pref,
            old_handle,
        )?;

        let old_res = std::mem::replace(&mut self.swapchain_res, new_res);
        destroy_swapchain_resources(&self.device, &self.swapchain_loader, old_res);
        self.needs_swapchain_recreate = false;
        Ok(())
    }

    fn destroy_cached_image(&self, cached: CachedVaapiImage) {
        unsafe {
            let _ = self
                .device
                .free_descriptor_sets(self.descriptor_pool, &[cached.descriptor_set]);
            self.device.destroy_image_view(cached.view, None);
            self.device.destroy_image(cached.image, None);
            for mem in cached.memories {
                self.device.free_memory(mem, None);
            }
            for fd in cached.dmabuf_fds {
                if fd >= 0 {
                    libc::close(fd);
                }
            }
        }
    }

    fn retire_surface_cache_deferred(&mut self) {
        let retire_after = self
            .presented_frames
            .saturating_add(MAX_FRAMES_IN_FLIGHT as u64);
        for (_, cached) in self.surface_cache.drain() {
            self.retired_surfaces.push((retire_after, cached));
        }
    }

    fn reap_retired_surfaces(&mut self, force_all: bool) {
        if self.retired_surfaces.is_empty() {
            return;
        }
        let now_gen = self.presented_frames;
        let retired = std::mem::take(&mut self.retired_surfaces);
        let mut keep = Vec::new();
        for (retire_after, cached) in retired {
            if force_all || now_gen >= retire_after {
                self.destroy_cached_image(cached);
            } else {
                keep.push((retire_after, cached));
            }
        }
        self.retired_surfaces = keep;
    }

    fn clear_surface_cache(&mut self) {
        let drained: Vec<_> = self.surface_cache.drain().map(|(_, c)| c).collect();
        for cached in drained {
            self.destroy_cached_image(cached);
        }
    }
}

impl Drop for VulkanLinuxPresenter {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.last_frame = None;
            for f in &mut self.frames {
                f.pinned_frame = None;
                self.device.destroy_semaphore(f.image_available, None);
                for sem in f.vcn_ready {
                    self.device.destroy_semaphore(sem, None);
                }
                self.device.destroy_fence(f.in_flight, None);
            }
            self.clear_surface_cache();
            self.reap_retired_surfaces(true);
            self.hud_overlay.destroy(&self.device);
            self.boot_overlay.destroy(&self.device);
            if let Some(ui) = self.ui_overlay.take() {
                ui.destroy(&self.device);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_sampler(self.ycbcr_sampler, None);
            self.device
                .destroy_sampler_ycbcr_conversion(self.ycbcr_conversion, None);
            let old = std::mem::replace(
                &mut self.swapchain_res,
                SwapchainResources {
                    handle: vk::SwapchainKHR::null(),
                    format: vk::Format::UNDEFINED,
                    extent: vk::Extent2D::default(),
                    present_mode: vk::PresentModeKHR::FIFO,
                    images: Vec::new(),
                    views: Vec::new(),
                    framebuffers: Vec::new(),
                    render_finished: Vec::new(),
                },
            );
            if old.handle != vk::SwapchainKHR::null() {
                destroy_swapchain_resources(&self.device, &self.swapchain_loader, old);
            }
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &surface::Instance,
    surface_khr: vk::SurfaceKHR,
    required_exts: &[&CStr],
) -> Result<(vk::PhysicalDevice, u32, String, bool, bool)> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    for pdev in devices {
        let exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        let has_all_exts = required_exts.iter().all(|req| {
            exts.iter().any(|prop| {
                let name = unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) };
                name == *req
            })
        });
        if !has_all_exts {
            continue;
        }
        let has_ext_sem_fd = exts.iter().any(|prop| {
            let name = unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) };
            name == external_semaphore_fd::NAME
        });
        let has_image_format_list = exts.iter().any(|prop| {
            let name = unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) };
            name == vk::KHR_IMAGE_FORMAT_LIST_NAME
        });

        let mut ycbcr_feat = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ycbcr_feat);
        unsafe { instance.get_physical_device_features2(pdev, &mut features2) };
        if ycbcr_feat.sampler_ycbcr_conversion == 0 {
            continue;
        }

        let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        for (idx, qf) in qfamilies.iter().enumerate() {
            let graphics = qf.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pdev, idx as u32, surface_khr)
                    .unwrap_or(false)
            };
            if graphics && present {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Ok((
                    pdev,
                    idx as u32,
                    name,
                    has_ext_sem_fd,
                    has_image_format_list,
                ));
            }
        }
    }
    bail!("No Vulkan GPU found supporting DMA-BUF + DRM format modifiers + YCbCr conversion");
}

fn choose_surface_format(
    surface_loader: &surface::Instance,
    pdev: vk::PhysicalDevice,
    surface_khr: vk::SurfaceKHR,
) -> Result<vk::SurfaceFormatKHR> {
    let formats = unsafe { surface_loader.get_physical_device_surface_formats(pdev, surface_khr)? };
    formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_UNORM
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats.iter().copied().find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
        })
        .or_else(|| formats.first().copied())
        .ok_or_else(|| anyhow!("Vulkan surface reported zero formats"))
}

fn create_render_pass(device: &ash::Device, format: vk::Format) -> Result<vk::RenderPass> {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
    let color_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(std::slice::from_ref(&color_ref));
    let dep = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
    let info = vk::RenderPassCreateInfo::default()
        .attachments(std::slice::from_ref(&attachment))
        .subpasses(std::slice::from_ref(&subpass))
        .dependencies(std::slice::from_ref(&dep));
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

#[allow(clippy::too_many_arguments)]
fn create_swapchain_resources(
    surface_loader: &surface::Instance,
    swapchain_loader: &swapchain::Device,
    device: &ash::Device,
    pdev: vk::PhysicalDevice,
    surface_khr: vk::SurfaceKHR,
    render_pass: vk::RenderPass,
    surface_format: vk::SurfaceFormatKHR,
    desired_extent: vk::Extent2D,
    pref: PresentModePref,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainResources> {
    let caps =
        unsafe { surface_loader.get_physical_device_surface_capabilities(pdev, surface_khr)? };
    let modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(pdev, surface_khr)? };

    let present_mode = match pref {
        PresentModePref::Fifo => vk::PresentModeKHR::FIFO,
        PresentModePref::Immediate => {
            if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
                vk::PresentModeKHR::IMMEDIATE
            } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                warn!("VK_PRESENT_MODE_IMMEDIATE_KHR unavailable; using MAILBOX");
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            }
        }
        PresentModePref::Mailbox => {
            if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            }
        }
    };

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: desired_extent
                .width
                .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: desired_extent
                .height
                .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let mut image_count = (caps.min_image_count + 1).max(2);
    if caps.max_image_count > 0 {
        image_count = image_count.min(caps.max_image_count);
    }

    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface_khr)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let handle = unsafe { swapchain_loader.create_swapchain(&create_info, None)? };
    let images = unsafe { swapchain_loader.get_swapchain_images(handle)? };

    let mut views = Vec::with_capacity(images.len());
    let mut framebuffers = Vec::with_capacity(images.len());
    let mut render_finished = Vec::with_capacity(images.len());
    let sem_info = vk::SemaphoreCreateInfo::default();
    for &img in &images {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(surface_format.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        views.push(view);

        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(std::slice::from_ref(&view))
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let fb = unsafe { device.create_framebuffer(&fb_info, None)? };
        framebuffers.push(fb);
        render_finished.push(unsafe { device.create_semaphore(&sem_info, None)? });
    }

    Ok(SwapchainResources {
        handle,
        format: surface_format.format,
        extent,
        present_mode,
        images,
        views,
        framebuffers,
        render_finished,
    })
}

fn destroy_swapchain_resources(
    device: &ash::Device,
    swapchain_loader: &swapchain::Device,
    res: SwapchainResources,
) {
    unsafe {
        for sem in res.render_finished {
            device.destroy_semaphore(sem, None);
        }
        for fb in res.framebuffers {
            device.destroy_framebuffer(fb, None);
        }
        for view in res.views {
            device.destroy_image_view(view, None);
        }
        swapchain_loader.destroy_swapchain(res.handle, None);
    }
}

fn create_fullscreen_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    alpha_blend: bool,
) -> Result<vk::Pipeline> {
    let vert_code = fullscreen_triangle_vert_spv();
    let frag_code = ycbcr_sample_frag_spv();
    let vert_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_code), None)?
    };
    let frag_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_code), None)?
    };

    let entry = CString::new("main")?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry),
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
    let color_blend_att = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(alpha_blend)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_att));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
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
        .subpass(0);

    let res = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    };
    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }

    let pipelines = res.map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines failed: {e:?}"))?;
    Ok(pipelines[0])
}

fn find_memory_type_with_flags(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Some(i);
        }
    }
    None
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
) -> Option<u32> {
    // Prefer DEVICE_LOCAL for zero-copy VRAM DMA-BUF
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(i);
        }
    }
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0 {
            return Some(i);
        }
    }
    None
}
