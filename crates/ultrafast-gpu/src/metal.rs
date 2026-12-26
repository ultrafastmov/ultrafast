//! Metal backend (macOS, Apple silicon first).
//!
//! Kernels come from MSL produced by the Slang compiler. The binding layout is
//! fixed for every kernel ultrafast generates:
//!
//! | binding      | contents                                        |
//! |--------------|-------------------------------------------------|
//! | texture(0)   | output                                          |
//! | texture(1..) | inputs                                          |
//! | sampler(0)   | bilinear, clamp-to-zero (transparent outside)   |
//! | buffer(0)    | params (float array), from the per-frame arena  |
//! | buffer(1..)  | extra storage buffers (geometry, accumulators)  |
//!
//! Command lists know what each command reads and writes, and give each a step
//! ([`Steps`]): after all that wrote what it reads, and all that used what it
//! writes. The GPU gets them step by step, and works on those of a step at the
//! same time.

use crate::stats::Counters;
use crate::steps::{Steps, Use};
use crate::{GpuError, GpuTiming, MemoryShortage, MemoryState, Order, PixelFormat, TextureDesc, TransferStats};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBuffer, MTLClearColor,
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLCullMode,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLDispatchType, MTLIndexType, MTLLibrary,
    MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLResourceOptions,
    MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLSize, MTLStorageMode,
    MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage, MTLViewport,
};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Metal objects that Apple documents as thread-safe (device, queue,
/// libraries, pipeline states, sampler states, resources) are shared across
/// the render and compile threads through this wrapper.
struct Shared<T>(T);
// SAFETY: only used for Metal objects documented as safe to use from any
// thread; mutation of resource contents is ordered by command buffers.
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

type P<T> = Retained<ProtocolObject<T>>;

/// Frames that may be encoded while earlier ones still execute.
pub const FRAMES_IN_FLIGHT: usize = 3;
/// Param arena per in-flight frame.
const ARENA_BYTES: usize = 32 << 20;
const ARENA_ALIGN: usize = 256;

struct RingSlot {
    arena: Shared<P<dyn MTLBuffer>>,
    /// The arena counts against the device, as Vulkan's do.
    _held: Arc<Held>,
    pending: Option<Shared<P<dyn MTLCommandBuffer>>>,
    /// A frame is being recorded into it (from `begin` until it is
    /// submitted or dropped): another thread must not take it.
    recording: bool,
}

struct Inner {
    device: Shared<P<dyn MTLDevice>>,
    queue: Shared<P<dyn MTLCommandQueue>>,
    sampler: Shared<P<dyn MTLSamplerState>>,
    ring: Mutex<(usize, Vec<RingSlot>)>,
    counters: Counters,
    /// The most memory this process may allocate (0: whatever there is),
    /// and the most it has held since [`Device::reset_peak`].
    limit: AtomicU64,
    /// Memory to count as other programs' ([`Device::pretend_others`]).
    others: AtomicU64,
    /// What the textures and buffers this device made hold now (see
    /// [`Held`]).
    live: Arc<AtomicU64>,
    peak_bytes: AtomicU64,
    frame_peak: AtomicU64,
    /// See [`Device::set_order`].
    order: Mutex<Order>,
}

/// What one texture or buffer a device made holds, counted against the device
/// (a fork is the same device) until its last handle goes. Metal's own count,
/// `currentAllocatedSize`, is the whole process's: every device in a process
/// is the one system device, so two films in a server, or two tests, counted
/// each other's memory, and a limit set for one stopped the other.
struct Held {
    live: Arc<AtomicU64>,
    bytes: u64,
}

impl Held {
    fn new(live: &Arc<AtomicU64>, bytes: u64) -> Arc<Held> {
        live.fetch_add(bytes, Ordering::Relaxed);
        Arc::new(Held {
            live: live.clone(),
            bytes,
        })
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Handle to the GPU. Cheap to clone and safe to share across threads.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

/// A compiled module holding one or more kernels.
#[derive(Clone)]
pub struct Library {
    raw: Arc<Shared<P<dyn MTLLibrary>>>,
    device: Device,
}

/// A compiled compute pipeline. Cheap to clone.
#[derive(Clone)]
pub struct Kernel {
    name: Arc<str>,
    pipeline: Arc<Shared<P<dyn MTLComputePipelineState>>>,
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How many threads a group of it can have at most: fewer than the device
    /// says, for a large one.
    pub fn most_threads(&self) -> u32 {
        self.pipeline.maxTotalThreadsPerThreadgroup() as u32
    }
}

/// A picture, and whether it only stands in ([`Texture::stand_in`]).
struct Picture {
    raw: Shared<P<dyn MTLTexture>>,
    stands_in: AtomicBool,
}

impl Picture {
    fn new(raw: P<dyn MTLTexture>) -> Arc<Picture> {
        Arc::new(Picture {
            raw: Shared(raw),
            stands_in: AtomicBool::new(false),
        })
    }
}

impl std::ops::Deref for Picture {
    type Target = P<dyn MTLTexture>;
    fn deref(&self) -> &P<dyn MTLTexture> {
        &self.raw
    }
}

/// A GPU texture. Cheap to clone (reference counted).
#[derive(Clone)]
pub struct Texture {
    raw: Arc<Picture>,
    desc: TextureDesc,
    /// (None: memory the device doesn't count, an attachment that keeps
    /// nothing or a texture made elsewhere.)
    _held: Option<Arc<Held>>,
}

impl Texture {
    pub fn desc(&self) -> TextureDesc {
        self.desc
    }

    /// Identity for caching: two handles to the same GPU texture compare equal.
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.raw) as usize
    }

    /// From here on it only stands in where a kernel has no picture to read or
    /// to draw in: nothing is written to it any more, and commands that name
    /// it don't wait for each other.
    pub fn stand_in(&self) {
        self.raw.stands_in.store(true, Ordering::Relaxed);
    }

    /// What commands know it by. (Two of these may be made of one that comes
    /// from elsewhere.)
    fn handle(&self) -> u64 {
        Retained::as_ptr(&self.raw.raw).cast::<()>() as u64
    }

    /// All of it, if commands wait for each other's use of it.
    fn whole(&self) -> Option<Use> {
        let free = self.raw.stands_in.load(Ordering::Relaxed);
        (!free).then(|| Use::All(self.handle()))
    }

    pub fn raw(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.raw
    }
}

/// A GPU storage buffer.
#[derive(Clone)]
pub struct Buffer {
    raw: Arc<Shared<P<dyn MTLBuffer>>>,
    len: usize,
    _held: Arc<Held>,
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this handle is the buffer's only one (nothing else, a frame
    /// in flight included, still holds it).
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.raw) == 1
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// What commands know it by.
    fn handle(&self) -> u64 {
        Retained::as_ptr(&self.raw.0).cast::<()>() as u64
    }

    /// The buffer's memory, for filling it from the CPU in place. Writers
    /// report the bytes with [`Device::note_upload`].
    ///
    /// # Safety
    /// No GPU work may access the buffer, and no other slice of it may be
    /// alive, while the returned slice is.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn mapped(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.raw.0.contents().as_ptr().cast::<u8>(), self.len) }
    }
}

fn mtl_format(f: PixelFormat) -> MTLPixelFormat {
    match f {
        PixelFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
        PixelFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        PixelFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        PixelFormat::R32Float => MTLPixelFormat::R32Float,
        PixelFormat::R16Float => MTLPixelFormat::R16Float,
        PixelFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
        PixelFormat::Depth32Float => MTLPixelFormat::Depth32Float,
    }
}

/// Whether a GPU of this name is one of Apple's own.
fn apples(name: &str) -> bool {
    name.starts_with("Apple M") || name.starts_with("Apple A")
}

impl Device {
    pub fn new() -> Result<Self, GpuError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(GpuError::NoDevice)?;
        let queue = device.newCommandQueue().ok_or(GpuError::NoDevice)?;
        let sd = MTLSamplerDescriptor::new();
        sd.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sd.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sd.setSAddressMode(MTLSamplerAddressMode::ClampToZero);
        sd.setTAddressMode(MTLSamplerAddressMode::ClampToZero);
        let sampler = device.newSamplerStateWithDescriptor(&sd).ok_or(GpuError::NoDevice)?;
        let live = Arc::new(AtomicU64::new(0));
        let mut slots = Vec::new();
        for _ in 0..FRAMES_IN_FLIGHT {
            let arena = device
                .newBufferWithLength_options(ARENA_BYTES, MTLResourceOptions::StorageModeShared)
                .ok_or(GpuError::NoDevice)?;
            slots.push(RingSlot {
                _held: Held::new(&live, arena.allocatedSize() as u64),
                arena: Shared(arena),
                pending: None,
                recording: false,
            });
        }
        // (What a virtual machine makes of a GPU, and those of others, are not
        // known to do more than one thing at a time right.)
        let order = match apples(&device.name().to_string()) {
            true => Order::asked(),
            false => Order::InTurn,
        };
        Ok(Self {
            inner: Arc::new(Inner {
                order: Mutex::new(order),
                device: Shared(device),
                queue: Shared(queue),
                sampler: Shared(sampler),
                ring: Mutex::new((0, slots)),
                counters: Counters::default(),
                limit: AtomicU64::new(
                    std::env::var("ULTRAFAST_GPU_MEMORY_MB")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .map_or(0, |mb| mb << 20),
                ),
                peak_bytes: AtomicU64::new(live.load(Ordering::Relaxed)),
                frame_peak: AtomicU64::new(live.load(Ordering::Relaxed)),
                others: AtomicU64::new(0),
                live,
            }),
        })
    }

    /// The same as [`Device::new`]: one Metal queue serves every renderer
    /// forked from it.
    pub fn with_lanes(_lanes: usize) -> Result<Self, GpuError> {
        Self::new()
    }

    pub fn name(&self) -> String {
        self.inner.device.name().to_string()
    }

    /// Whether it is a GPU of Apple's own, not what a virtual machine makes of
    /// one.
    fn own(&self) -> bool {
        apples(&self.name())
    }

    /// How the lists of this handle and its clones go from here on: for tests,
    /// since nothing they draw may show it.
    pub fn set_order(&self, order: Order) {
        *self.inner.order.lock().unwrap() = order;
    }

    /// Whether it works on commands that don't need each other at the same
    /// time.
    pub fn overlaps(&self) -> bool {
        *self.inner.order.lock().unwrap() != Order::InTurn
    }

    /// Metal always runs on the GPU.
    pub fn is_cpu(&self) -> bool {
        false
    }

    /// What large kernels can count on. (How many threads a kernel can have
    /// in a group depends on the kernel: see [`CommandList::dispatch_ex`].)
    pub fn traits(&self) -> crate::Traits {
        let device = &self.inner.device;
        let (name, own) = (self.name(), self.own());
        let most = device.maxThreadsPerThreadgroup();
        let system = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersionString();
        crate::Traits {
            class: if own { crate::Class::Large } else { crate::Class::Small },
            group_threads: (most.width * most.height).min(u32::MAX as usize) as u32,
            shared_bytes: device.maxThreadgroupMemoryLength().min(u32::MAX as usize) as u32,
            id: format!("{name}-{system}"),
        }
    }

    pub fn backend(&self) -> &'static str {
        "metal"
    }

    /// A handle for a renderer on another thread (Metal queues are shared
    /// safely; same handle).
    pub fn fork(&self) -> Result<Device, GpuError> {
        Ok(self.clone())
    }

    /// The same (what frames set aside is shared too).
    pub fn fork_small(&self) -> Result<Device, GpuError> {
        self.fork()
    }

    /// The most bytes of one buffer a kernel can read: all that Metal makes in
    /// one piece (gigabytes, on Apple's own), as far as 32 bits count.
    pub fn max_buffer(&self) -> u64 {
        (self.inner.device.maxBufferLength() as u64).min(u32::MAX as u64)
    }

    /// GPU memory this device has allocated.
    pub fn memory_in_use(&self) -> u64 {
        self.inner.device.currentAllocatedSize() as u64
    }

    /// Metal command buffers release what they used when they complete.
    pub fn reclaim(&self) {}

    /// Pipelines loaded / compiled (Metal keeps compiled pipelines in the
    /// system's own shader cache; not counted).
    pub fn pipeline_stats(&self) -> (u64, u64, f64) {
        (0, 0, 0.0)
    }

    /// The largest groups of live allocations (not tracked on Metal).
    pub fn memory_breakdown(&self, _top: usize) -> String {
        String::new()
    }

    /// (bytes in live allocations, bytes reserved for them).
    pub fn memory_allocated(&self) -> (u64, u64) {
        let n = self.memory_in_use();
        (n, n)
    }

    /// GPU memory the process can use without hurting performance, or the
    /// memory limit.
    pub fn memory_bytes(&self) -> u64 {
        match self.inner.limit.load(Ordering::Relaxed) {
            0 => self.inner.device.recommendedMaxWorkingSetSize(),
            limit => limit,
        }
    }

    /// The GPU's memory as this process sees it (Metal doesn't say what
    /// other programs hold); under a limit, what this device holds of it.
    pub fn memory_state(&self) -> MemoryState {
        let total = self.memory_bytes();
        let used = match self.inner.limit.load(Ordering::Relaxed) {
            0 => self.memory_in_use(),
            _ => self.memory_live(),
        };
        MemoryState {
            total,
            used,
            budget: total.saturating_sub(self.inner.others.load(Ordering::Relaxed)),
        }
    }

    /// Limits the memory this device allocates to `bytes` (0: no limit of
    /// its own); past it textures and private buffers fail as they do on a
    /// full GPU.
    /// ULTRAFAST_GPU_MEMORY_MB sets it from the start.
    pub fn set_memory_limit(&self, bytes: u64) {
        self.inner.limit.store(bytes, Ordering::Relaxed);
    }

    /// Counts `bytes` of the memory limit as held by other programs: what a
    /// shared GPU looks like, for tests.
    pub fn pretend_others(&self, bytes: u64) {
        self.inner.others.store(bytes, Ordering::Relaxed);
    }

    /// The most memory this device's textures and buffers held at once
    /// since [`Device::reset_peak`].
    pub fn memory_peak(&self) -> u64 {
        self.inner.peak_bytes.load(Ordering::Relaxed).max(self.memory_live())
    }

    /// What this device's textures and buffers hold now, counted as
    /// [`Device::memory_peak`] counts it.
    pub fn memory_live(&self) -> u64 {
        self.inner.live.load(Ordering::Relaxed)
    }

    pub fn reset_peak(&self) {
        self.inner.peak_bytes.store(self.memory_live(), Ordering::Relaxed);
    }

    /// The most memory allocated at once since the last call.
    pub fn take_frame_peak(&self) -> u64 {
        let held = self.memory_live();
        self.inner.frame_peak.swap(held, Ordering::Relaxed).max(held)
    }

    pub fn stats(&self) -> TransferStats {
        self.inner.counters.snapshot()
    }

    /// Counts bytes the CPU wrote into GPU-visible memory directly
    /// ([`Buffer::mapped`]) as an upload.
    pub fn note_upload(&self, bytes: usize) {
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, bytes as u64);
    }

    /// Compiles MSL source (as produced by Slang) into a library. Safe to
    /// call from any thread.
    pub fn library(&self, msl: &[u8]) -> Result<Library, GpuError> {
        let msl = std::str::from_utf8(msl).map_err(|e| GpuError::ShaderCompile(e.to_string()))?;
        let raw = self
            .inner
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(msl), None)
            .map_err(|e| GpuError::ShaderCompile(e.localizedDescription().to_string()))?;
        Ok(Library {
            raw: Arc::new(Shared(raw)),
            device: self.clone(),
        })
    }

    /// The error for `what` (of `bytes`) not fitting.
    fn shortage(&self, what: &str, bytes: u64) -> GpuError {
        GpuError::OutOfMemory(MemoryShortage {
            what: what.to_string(),
            bytes,
            memory: self.memory_state(),
        })
    }

    /// Whether `bytes` more are past the limit there is for this device.
    fn past_limit(&self, bytes: u64) -> bool {
        let limit = self.inner.limit.load(Ordering::Relaxed);
        limit > 0 && self.memory_live() + bytes + self.inner.others.load(Ordering::Relaxed) > limit
    }

    pub fn create_texture(&self, desc: TextureDesc) -> Result<Texture, GpuError> {
        let bytes = desc.width as u64 * desc.height as u64 * desc.format.bytes_per_pixel() as u64;
        crate::host::taking(bytes);
        crate::host::may_go_on()?;
        let shortage = || {
            let what = format!("texture {}x{} {:?}", desc.width, desc.height, desc.format);
            self.shortage(&what, bytes)
        };
        if self.past_limit(bytes) {
            return Err(shortage());
        }
        let raw = unsafe {
            let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                mtl_format(desc.format),
                desc.width.max(1) as usize,
                desc.height.max(1) as usize,
                false,
            );
            // Render target too, so 3D passes can resolve into any texture.
            d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget);
            let (storage, options) = if desc.cpu_readable {
                (MTLStorageMode::Shared, MTLResourceOptions::StorageModeShared)
            } else {
                (MTLStorageMode::Private, MTLResourceOptions::StorageModePrivate)
            };
            d.setStorageMode(storage);
            d.setResourceOptions(options);
            self.inner.device.newTextureWithDescriptor(&d)
        };
        let raw = raw.ok_or_else(shortage)?;
        let _held = Some(Held::new(&self.inner.live, raw.allocatedSize() as u64));
        let held = self.memory_live();
        self.inner.peak_bytes.fetch_max(held, Ordering::Relaxed);
        self.inner.frame_peak.fetch_max(held, Ordering::Relaxed);
        Counters::add(&self.inner.counters.textures_created, 1);
        Ok(Texture {
            raw: Picture::new(raw),
            desc,
            _held,
        })
    }

    /// Creates a GPU-private texture filled with `bytes` (tightly packed rows).
    /// Counted as an upload.
    /// Like [`upload_texture`](Self::upload_texture) from bytes already in
    /// a buffer (rows tightly packed).
    pub fn upload_texture_from(&self, desc: TextureDesc, buffer: &Buffer) -> Result<Texture, GpuError> {
        let len = desc.width as usize * desc.height as usize * desc.format.bytes_per_pixel();
        // SAFETY: the buffer was filled before this call and is only read.
        let bytes = unsafe { &buffer.mapped()[..len] };
        self.upload_texture(desc, bytes)
    }

    pub fn upload_texture(&self, desc: TextureDesc, bytes: &[u8]) -> Result<Texture, GpuError> {
        let row = desc.width as usize * desc.format.bytes_per_pixel();
        assert_eq!(bytes.len(), row * desc.height as usize, "upload size mismatch");
        let staging = self.create_texture(TextureDesc {
            cpu_readable: true,
            ..desc
        })?;
        unsafe {
            staging.raw.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region(desc.width, desc.height),
                0,
                NonNull::new(bytes.as_ptr() as *mut _).unwrap(),
                row,
            );
        }
        let tex = self.create_texture(TextureDesc {
            cpu_readable: false,
            ..desc
        })?;
        let cb = self.inner.queue.commandBuffer().expect("command buffer");
        let blit = cb.blitCommandEncoder().expect("blit encoder");
        unsafe { blit.copyFromTexture_toTexture(&staging.raw, &tex.raw) };
        blit.endEncoding();
        cb.commit();
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, bytes.len() as u64);
        Ok(tex)
    }

    /// Creates a shared storage buffer. With `init`, contents are copied in
    /// and the copy is counted as an upload.
    pub fn create_buffer(&self, len: usize, init: Option<&[u8]>) -> Result<Buffer, GpuError> {
        crate::host::taking(len as u64);
        crate::host::may_go_on()?;
        let len = len.max(16);
        let raw = self
            .inner
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| self.shortage("buffer", len as u64))?;
        let _held = self.holds(raw.allocatedSize() as u64);
        if let Some(data) = init {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), raw.contents().as_ptr().cast(), data.len().min(len));
            }
            Counters::add(&self.inner.counters.uploads, 1);
            Counters::add(&self.inner.counters.upload_bytes, data.len() as u64);
        }
        Ok(Buffer {
            raw: Arc::new(Shared(raw)),
            len,
            _held,
        })
    }

    /// Counts `bytes` a new buffer holds against this device.
    fn holds(&self, bytes: u64) -> Arc<Held> {
        let held = Held::new(&self.inner.live, bytes);
        let live = self.memory_live();
        self.inner.peak_bytes.fetch_max(live, Ordering::Relaxed);
        self.inner.frame_peak.fetch_max(live, Ordering::Relaxed);
        held
    }

    /// A buffer only the GPU reads and writes (accumulators, simulation
    /// state). `read_buffer` / `write_buffer` must not be used on it.
    pub fn create_private_buffer(&self, len: usize) -> Result<Buffer, GpuError> {
        crate::host::taking(len as u64);
        crate::host::may_go_on()?;
        let len = len.max(16);
        if self.past_limit(len as u64) {
            return Err(self.shortage("private buffer", len as u64));
        }
        let raw = self
            .inner
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| self.shortage("private buffer", len as u64))?;
        let _held = self.holds(raw.allocatedSize() as u64);
        Ok(Buffer {
            raw: Arc::new(Shared(raw)),
            len,
            _held,
        })
    }

    /// Overwrites the start of a shared buffer. The caller must ensure the GPU
    /// is not reading it. Counted as an upload.
    /// Copies the first `len` bytes of a buffer to the CPU (the GPU must be
    /// done writing it). Counted as a readback.
    pub fn read_buffer(&self, buf: &Buffer, len: usize) -> Vec<u8> {
        let len = len.min(buf.len);
        let mut out = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(buf.raw.contents().as_ptr().cast::<u8>(), out.as_mut_ptr(), len) };
        Counters::add(&self.inner.counters.readbacks, 1);
        Counters::add(&self.inner.counters.readback_bytes, len as u64);
        out
    }

    pub fn write_buffer(&self, buf: &Buffer, data: &[u8]) {
        assert!(data.len() <= buf.len, "write past end of buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.raw.contents().as_ptr().cast(), data.len());
        }
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, data.len() as u64);
    }

    /// Starts recording a frame. Blocks only if the frame that last used this
    /// ring slot (FRAMES_IN_FLIGHT frames ago) is still executing. Threads
    /// recording at once each get a slot of their own (the ring grows when
    /// more record than it has slots).
    pub fn begin(&self) -> Result<CommandList, GpuError> {
        let (slot, arena) = {
            let mut ring = self.inner.ring.lock().unwrap();
            let n = ring.1.len();
            let free = (0..n).map(|k| (ring.0 + k) % n).find(|&i| !ring.1[i].recording);
            let idx = match free {
                Some(i) => i,
                None => {
                    let arena = self
                        .inner
                        .device
                        .newBufferWithLength_options(ARENA_BYTES, MTLResourceOptions::StorageModeShared)
                        .ok_or_else(|| self.shortage("param arena", ARENA_BYTES as u64))?;
                    ring.1.push(RingSlot {
                        _held: self.holds(arena.allocatedSize() as u64),
                        arena: Shared(arena),
                        pending: None,
                        recording: false,
                    });
                    n
                }
            };
            ring.0 = (idx + 1) % ring.1.len();
            let s = &mut ring.1[idx];
            s.recording = true;
            if let Some(cb) = s.pending.take() {
                cb.waitUntilCompleted();
            }
            (idx, s.arena.0.clone())
        };
        let cb = self.inner.queue.commandBuffer().expect("command buffer");
        Ok(CommandList {
            device: self.clone(),
            cb,
            enc: None,
            slot,
            arena,
            arena_used: 0,
            submitted: false,
            failed: None,
            steps: Steps::default(),
            queued: Vec::new(),
            pictures: Vec::new(),
            buffers: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
            order: *self.inner.order.lock().unwrap(),
        })
    }

    /// Copies a CPU-readable texture to CPU memory, tightly packed. Counted
    /// as a readback.
    pub fn readback(&self, tex: &Texture) -> Result<Vec<u8>, GpuError> {
        assert!(tex.desc.cpu_readable, "readback of a GPU-private texture");
        if !self.own() {
            return self.read_by_copy(tex);
        }
        let (w, h) = (tex.desc.width as usize, tex.desc.height as usize);
        let row = w * tex.desc.format.bytes_per_pixel();
        let mut out = vec![0u8; row * h];
        unsafe {
            tex.raw.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                row,
                region(tex.desc.width, tex.desc.height),
                0,
            );
        }
        Counters::add(&self.inner.counters.readbacks, 1);
        Counters::add(&self.inner.counters.readback_bytes, out.len() as u64);
        Ok(out)
    }

    /// What is in a texture, from a buffer the GPU copies it into. On a virtual
    /// Mac what the texture itself gives is now and then what was in it before
    /// the GPU last wrote it, though the GPU is done.
    fn read_by_copy(&self, tex: &Texture) -> Result<Vec<u8>, GpuError> {
        let all = region(tex.desc.width, tex.desc.height);
        let row = all.size.width * tex.desc.format.bytes_per_pixel();
        let bytes = row * all.size.height;
        let buf = self.create_buffer(bytes, None)?;
        let cb = self.inner.queue.commandBuffer().expect("command buffer");
        let blit = cb.blitCommandEncoder().expect("blit encoder");
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &tex.raw, 0, 0, all.origin, all.size, &buf.raw, 0, row, bytes,
            );
        }
        blit.endEncoding();
        cb.commit();
        Submitted { cb, failed: None }.wait()?;
        Ok(self.read_buffer(&buf, bytes))
    }

    /// Raw Metal device, for platform interop (IOSurface, CoreVideo).
    pub fn raw_device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.inner.device
    }

    /// Wraps an externally created Metal texture (for example one backed by
    /// an IOSurface from VideoToolbox). No copy.
    pub fn wrap_texture(&self, raw: P<dyn MTLTexture>, format: PixelFormat) -> Texture {
        let desc = TextureDesc {
            width: raw.width() as u32,
            height: raw.height() as u32,
            format,
            cpu_readable: false,
        };
        Texture {
            raw: Picture::new(raw),
            desc,
            _held: None,
        }
    }
}

impl Library {
    pub fn kernel(&self, name: &str) -> Result<Kernel, GpuError> {
        crate::host::may_go_on()?;
        let func = self
            .raw
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| GpuError::NoSuchKernel(name.to_string()))?;
        let pipeline = self
            .device
            .inner
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| GpuError::Pipeline(name.to_string(), e.localizedDescription().to_string()))?;
        Ok(Kernel {
            name: name.into(),
            pipeline: Arc::new(Shared(pipeline)),
        })
    }
}

/// A graphics pipeline for 3D passes: vertex pulling from a storage buffer,
/// RGBA16F color, 32-bit depth, optional MSAA. Draw ABI (both stages): params
/// buffer(0), vertices buffer(1), texture(0), sampler(0).
#[derive(Clone)]
pub struct DrawPipeline {
    state: Arc<Shared<P<dyn MTLRenderPipelineState>>>,
    depth: Option<Arc<Shared<P<dyn MTLDepthStencilState>>>>,
    pub samples: u32,
}

/// Attachments of a 3D pass. `color` is the multisampled target (None for
/// single-sample passes, which then render straight into `resolve`).
pub struct DrawTarget<'a> {
    pub resolve: &'a Texture,
    pub color: Option<&'a Texture>,
    pub depth: Option<&'a Texture>,
    pub clear: [f32; 4],
}

/// One indexed draw.
pub struct Draw<'a> {
    pub pipeline: &'a DrawPipeline,
    pub params: &'a [f32],
    pub vertices: BufferBinding<'a>,
    pub indices: &'a Buffer,
    pub index_count: u32,
    pub texture: &'a Texture,
    /// Bound at texture(1) (shadow maps); pass any texture when unused.
    pub texture2: &'a Texture,
    /// Bound at texture(2) (environment maps); pass any texture when unused.
    pub texture3: &'a Texture,
    /// Bound at texture(3) (prefiltered environment); any texture when unused.
    pub texture4: &'a Texture,
}

impl Device {
    pub fn draw_pipeline(
        &self,
        library: &Library,
        vertex: &str,
        fragment: &str,
        samples: u32,
        depth: bool,
        blend: crate::Blend,
        color: PixelFormat,
    ) -> Result<DrawPipeline, GpuError> {
        let vf = library
            .raw
            .newFunctionWithName(&NSString::from_str(vertex))
            .ok_or_else(|| GpuError::NoSuchKernel(vertex.to_string()))?;
        let ff = library
            .raw
            .newFunctionWithName(&NSString::from_str(fragment))
            .ok_or_else(|| GpuError::NoSuchKernel(fragment.to_string()))?;
        let d = MTLRenderPipelineDescriptor::new();
        d.setVertexFunction(Some(&vf));
        d.setFragmentFunction(Some(&ff));
        unsafe {
            let c = d.colorAttachments().objectAtIndexedSubscript(0);
            c.setPixelFormat(mtl_format(color));
            // Premultiplied blending: src + dst * (1 - src.a), or additive.
            if blend != crate::Blend::Opaque {
                c.setBlendingEnabled(true);
                c.setRgbBlendOperation(MTLBlendOperation::Add);
                c.setAlphaBlendOperation(MTLBlendOperation::Add);
                c.setSourceRGBBlendFactor(MTLBlendFactor::One);
                c.setSourceAlphaBlendFactor(MTLBlendFactor::One);
                // Additive light adds color but composites alpha as over, so
                // coverage never exceeds 1.
                let dst = if blend == crate::Blend::Add {
                    MTLBlendFactor::One
                } else {
                    MTLBlendFactor::OneMinusSourceAlpha
                };
                c.setDestinationRGBBlendFactor(dst);
                c.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            }
            d.setRasterSampleCount(samples as usize);
        }
        if depth {
            d.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
        }
        let state = self
            .inner
            .device
            .newRenderPipelineStateWithDescriptor_error(&d)
            .map_err(|e| GpuError::Pipeline(vertex.to_string(), e.localizedDescription().to_string()))?;
        let depth = if depth {
            let dd = MTLDepthStencilDescriptor::new();
            dd.setDepthCompareFunction(MTLCompareFunction::Less);
            dd.setDepthWriteEnabled(true);
            Some(Arc::new(Shared(
                self.inner
                    .device
                    .newDepthStencilStateWithDescriptor(&dd)
                    .ok_or(GpuError::NoDevice)?,
            )))
        } else {
            None
        };
        Ok(DrawPipeline {
            state: Arc::new(Shared(state)),
            depth,
            samples,
        })
    }

    /// A render attachment: multisampled color, or depth. GPU-only memory
    /// (memoryless on Apple silicon: it never leaves tile memory).
    pub fn create_attachment(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
        samples: u32,
    ) -> Result<Texture, GpuError> {
        let raw = unsafe {
            let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                mtl_format(format),
                width.max(1) as usize,
                height.max(1) as usize,
                false,
            );
            if samples > 1 {
                d.setTextureType(MTLTextureType::Type2DMultisample);
                d.setSampleCount(samples as usize);
            }
            d.setUsage(MTLTextureUsage::RenderTarget);
            d.setStorageMode(MTLStorageMode::Memoryless);
            self.inner
                .device
                .newTextureWithDescriptor(&d)
                .ok_or_else(|| self.shortage(&format!("attachment {width}x{height} {format:?} x{samples}"), 0))?
        };
        Counters::add(&self.inner.counters.textures_created, 1);
        Ok(Texture {
            raw: Picture::new(raw),
            _held: None,
            desc: TextureDesc {
                width,
                height,
                format,
                cpu_readable: false,
            },
        })
    }
}

fn region(w: u32, h: u32) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w as usize,
            height: h as usize,
            depth: 1,
        },
    }
}

/// One frame's commands, for one command buffer.
pub struct CommandList {
    device: Device,
    cb: P<dyn MTLCommandBuffer>,
    /// What kernels are recorded with, once there was one.
    enc: Option<P<dyn MTLComputeCommandEncoder>>,
    slot: usize,
    arena: P<dyn MTLBuffer>,
    arena_used: usize,
    submitted: bool,
    /// What recording ran into (no room for a frame's data): the list is
    /// not executed, and waiting for it gives this.
    failed: Option<GpuError>,
    /// Which commands wait for which, and all of them: they are recorded when
    /// the list is handed over.
    steps: Steps,
    queued: Vec<Queued>,
    /// Their pictures, and their buffers with the bytes they start at.
    pictures: Vec<Arc<Picture>>,
    buffers: Vec<(P<dyn MTLBuffer>, usize)>,
    /// What the next one reads and writes.
    reads: Vec<Use>,
    writes: Vec<Use>,
    order: Order,
}

impl Drop for CommandList {
    /// A list abandoned mid-frame (an error while encoding) is ended and
    /// discarded instead of tripping Metal's encoder assertions.
    fn drop(&mut self) {
        if !self.submitted {
            self.end();
            self.device.inner.ring.lock().unwrap().1[self.slot].recording = false;
        }
    }
}

/// A command that isn't recorded yet: others may run before it.
struct Queued {
    step: u32,
    what: What,
}

/// (Where its pictures and buffers are in the list's: `pictures` and `buffers`
/// from there on.)
enum What {
    Dispatch {
        pipeline: Arc<Shared<P<dyn MTLComputePipelineState>>>,
        pictures: usize,
        /// How many pictures it reads: its inputs, and the others.
        inputs: usize,
        more: usize,
        /// Its params, and so many buffers.
        buffers: usize,
        extra: usize,
        threads: Threads,
        group: MTLSize,
    },
    Clear {
        buffer: Buffer,
        at: usize,
        len: usize,
    },
    Copy {
        from: Texture,
        to: Texture,
    },
    Pass {
        resolve: Texture,
        color: Option<Texture>,
        depth: Option<Texture>,
        clear: [f32; 4],
        draws: Vec<Drawn>,
    },
}

/// How many threads run: so many, or as many groups as a buffer says from a
/// byte on.
enum Threads {
    Of(MTLSize),
    Counted(Buffer, usize),
}

/// A draw of a pass: its four pictures, and its params and vertices.
struct Drawn {
    pipeline: DrawPipeline,
    pictures: usize,
    buffers: usize,
    indices: Buffer,
    count: u32,
}

/// Which of `all` it is, added if it is a new one.
fn number_of(one: usize, all: &mut Vec<usize>) -> usize {
    all.iter().position(|p| *p == one).unwrap_or_else(|| {
        all.push(one);
        all.len() - 1
    })
}

/// A storage buffer binding: a persistent buffer, or bytes copied into the
/// frame's arena (per-frame data such as dynamic geometry).
#[derive(Clone, Copy)]
pub enum BufferBinding<'a> {
    /// All of a buffer, to read and to write.
    Buffer(&'a Buffer),
    /// The same from a byte on (a multiple of 256).
    From(&'a Buffer, usize),
    /// The same, and nothing is written there.
    Read(&'a Buffer, usize),
    /// Only so many bytes from a byte on (a multiple of 256), to read and to
    /// write. Two parts of a buffer that commands use are one and the same,
    /// or have nothing in common.
    Part(&'a Buffer, usize, usize),
    /// All of a buffer, to write only where nothing was read or written since
    /// its places were given out ([`CommandList::again`]).
    New(&'a Buffer),
    Data(&'a [u8]),
}

impl BufferBinding<'_> {
    /// The buffer, and where it starts there.
    fn of(&self) -> Option<(&Buffer, usize)> {
        match self {
            BufferBinding::Buffer(b) | BufferBinding::New(b) => Some((b, 0)),
            BufferBinding::From(b, at) | BufferBinding::Read(b, at) | BufferBinding::Part(b, at, _) => Some((b, *at)),
            BufferBinding::Data(_) => None,
        }
    }
}

/// Extra bindings for kernels that need more than textures and params.
#[derive(Default)]
pub struct Bindings<'a> {
    /// Bound at buffer(1..).
    pub buffers: &'a [BufferBinding<'a>],
    /// Overrides the dispatch grid in threads (default: output texture size).
    pub grid: Option<(u32, u32)>,
    /// Overrides the threadgroup size (needed by kernels using groupshared
    /// memory).
    pub threadgroup: Option<(u32, u32)>,
    /// Textures it reads besides its inputs (two at most), after room for all
    /// of those.
    pub more: &'a [&'a Texture],
    /// How many threadgroups run (across, down, deep) is read from a private
    /// buffer, from this byte on, where kernels before it may have put it.
    pub counted: Option<(&'a Buffer, usize)>,
    /// It uses nothing that the dispatch before it, or those before that which
    /// were beside one another, write (all they share is only read, or written
    /// in other places): it need not wait for them.
    pub beside: bool,
    /// It draws in `out` only where nothing was read or written since its
    /// places were given out ([`CommandList::again_in`]).
    pub new: bool,
}

impl CommandList {
    /// Runs `kernel` over every pixel of `out`.
    pub fn dispatch(&mut self, kernel: &Kernel, out: &Texture, inputs: &[&Texture], params: &[f32]) {
        self.dispatch_ex(kernel, out, inputs, params, Bindings::default());
    }

    pub fn dispatch_ex(&mut self, kernel: &Kernel, out: &Texture, inputs: &[&Texture], params: &[f32], b: Bindings) {
        let most = kernel.pipeline.maxTotalThreadsPerThreadgroup();
        let (tw, th) = match b.threadgroup {
            // (Metal would end the program.)
            Some((x, y)) if x as usize * y as usize > most => {
                let e = format!(
                    "it needs {} threads in a group, and this GPU has room for {most}",
                    x * y
                );
                self.failed
                    .get_or_insert(GpuError::Pipeline(kernel.name.to_string(), e));
                return;
            }
            Some((x, y)) => (x as usize, y as usize),
            None => {
                let w = kernel.pipeline.threadExecutionWidth();
                (w, (most / w).clamp(1, 16))
            }
        };
        let (pictures, buffers) = (self.pictures.len(), self.buffers.len());
        self.writes.extend(out.whole().map(|all| match b.new {
            true => Use::New(out.handle()),
            false => all,
        }));
        self.pictures.push(out.raw.clone());
        for t in inputs.iter().chain(b.more) {
            self.reads.extend(t.whole());
            self.pictures.push(t.raw.clone());
        }
        self.params(params);
        for binding in b.buffers {
            self.buffer(binding);
        }
        let size = |width: usize, height: usize| MTLSize {
            width,
            height,
            depth: 1,
        };
        let threads = match b.counted {
            Some((buf, at)) => {
                // (It says itself where in a part it is.)
                let known = b.buffers.iter().any(|b| match b {
                    BufferBinding::Part(b, from, len) => b.handle() == buf.handle() && at >= *from && at - from < *len,
                    _ => b.of().is_some_and(|(b, from)| b.handle() == buf.handle() && at >= from),
                });
                if !known {
                    self.reads.push(Use::All(buf.handle()));
                }
                Threads::Counted(buf.clone(), at)
            }
            None => {
                let (w, h) = b.grid.unwrap_or((out.desc.width, out.desc.height));
                Threads::Of(size(w.max(1) as usize, h.max(1) as usize))
            }
        };
        let what = What::Dispatch {
            pipeline: kernel.pipeline.clone(),
            pictures,
            inputs: inputs.len(),
            more: b.more.len(),
            buffers,
            extra: b.buffers.len(),
            threads,
            group: size(tw, th),
        };
        self.queue(b.beside, what);
        Counters::add(&self.device.inner.counters.dispatches, 1);
    }

    /// Binds params to the next command: they go into the frame's arena, so no
    /// allocation, one write into shared memory.
    fn params(&mut self, params: &[f32]) {
        let bytes = unsafe { std::slice::from_raw_parts(params.as_ptr().cast::<u8>(), std::mem::size_of_val(params)) };
        let at = self.arena_write(bytes);
        self.buffers.push((self.arena.clone(), at));
        Counters::add(&self.device.inner.counters.uniform_bytes, bytes.len() as u64);
    }

    /// Binds a buffer to it.
    fn buffer(&mut self, binding: &BufferBinding) {
        let Some((buf, at)) = binding.of() else {
            if let BufferBinding::Data(data) = binding {
                let at = self.arena_write(data);
                self.buffers.push((self.arena.clone(), at));
                Counters::add(&self.device.inner.counters.upload_bytes, data.len() as u64);
                Counters::add(&self.device.inner.counters.uploads, 1);
            }
            return;
        };
        self.buffers.push(((*buf.raw).clone(), at));
        let of = buf.handle();
        match binding {
            BufferBinding::Read(..) => self.reads.push(Use::All(of)),
            BufferBinding::Part(..) => self.writes.push(Use::Part(of, at as u64)),
            BufferBinding::New(_) => self.writes.push(Use::New(of)),
            // Storage buffers may be read and written (accumulators).
            _ => self.writes.push(Use::All(of)),
        }
    }

    /// Puts a command after those before it, which reads and writes what
    /// `self.reads` and `self.writes` say. `beside`: see [`Bindings::beside`].
    fn queue(&mut self, beside: bool, what: What) {
        let step = match self.order {
            Order::InTurn => self.queued.len() as u32 + 1,
            _ => self.steps.next(&self.reads, &self.writes, beside),
        };
        self.reads.clear();
        self.writes.clear();
        self.queued.push(Queued { step, what });
    }

    /// Copies bytes into the frame arena; returns the offset into
    /// `self.arena`. A frame that outgrows the arena (dense geometry under a
    /// deep zoom, many motion-blur samples) continues in a fresh overflow
    /// buffer, kept alive by the command buffer that binds it; read
    /// `self.arena` after each write.
    fn arena_write(&mut self, data: &[u8]) -> usize {
        let bytes = data.len().max(16);
        if self.arena_used + bytes > self.arena.length() {
            let len = ARENA_BYTES.max(bytes.next_multiple_of(ARENA_ALIGN));
            let grown = self
                .device
                .inner
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared);
            let Some(grown) = grown else {
                // Recording goes on with stand-in data; the list is not
                // executed (see `failed`).
                let e = self.device.shortage("param arena", len as u64);
                self.failed.get_or_insert(e);
                return 0;
            };
            self.arena = grown;
            self.arena_used = 0;
        }
        let offset = self.arena_used;
        unsafe {
            let dst = self.arena.contents().as_ptr().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
        self.arena_used = (offset + bytes).next_multiple_of(ARENA_ALIGN);
        offset
    }

    /// The places of a buffer are given out anew: what is written or read
    /// there from here on waits for all that used any of it so far.
    pub fn again(&mut self, buf: &Buffer) {
        self.steps.again(buf.handle());
    }

    /// The same for the places of a picture.
    pub fn again_in(&mut self, tex: &Texture) {
        self.steps.again(tex.handle());
    }

    /// Zeroes `len` bytes of a buffer starting at `offset` (GPU side).
    pub fn clear_buffer_range(&mut self, buf: &Buffer, offset: usize, len: usize) {
        self.clear_as(Use::All(buf.handle()), buf, offset, len);
    }

    /// The same where a part of it starts that commands use as one
    /// ([`BufferBinding::Part`]).
    pub fn clear_part(&mut self, buf: &Buffer, offset: usize, len: usize) {
        self.clear_as(Use::Part(buf.handle(), offset as u64), buf, offset, len);
    }

    fn clear_as(&mut self, used: Use, buf: &Buffer, offset: usize, len: usize) {
        let len = len.min(buf.len.saturating_sub(offset));
        if len == 0 {
            return;
        }
        self.writes.push(used);
        let what = What::Clear {
            buffer: buf.clone(),
            at: offset,
            len,
        };
        self.queue(false, what);
    }

    /// Fills a buffer with zeros (GPU side, no transfer).
    pub fn clear_buffer(&mut self, buf: &Buffer) {
        self.clear_buffer_range(buf, 0, buf.len);
    }

    /// Copies one texture to another of identical size and format (GPU side).
    pub fn copy_texture(&mut self, src: &Texture, dst: &Texture) {
        self.reads.extend(src.whole());
        self.writes.extend(dst.whole());
        let what = What::Copy {
            from: src.clone(),
            to: dst.clone(),
        };
        self.queue(false, what);
    }

    /// Runs a 3D pass: clears, draws, and resolves into `target.resolve`.
    pub fn draw_pass(&mut self, target: DrawTarget, draws: &[Draw]) {
        for t in [Some(target.resolve), target.color, target.depth].into_iter().flatten() {
            self.writes.extend(t.whole());
        }
        let mut all = Vec::with_capacity(draws.len());
        for draw in draws {
            let (pictures, buffers) = (self.pictures.len(), self.buffers.len());
            for t in [draw.texture, draw.texture2, draw.texture3, draw.texture4] {
                self.reads.extend(t.whole());
                self.pictures.push(t.raw.clone());
            }
            self.params(draw.params);
            // Vertices: a persistent buffer, or per-frame data in the arena.
            match draw.vertices.of() {
                Some((b, at)) => self.buffer(&BufferBinding::Read(b, at)),
                None => self.buffer(&draw.vertices),
            }
            self.reads.push(Use::All(draw.indices.handle()));
            all.push(Drawn {
                pipeline: draw.pipeline.clone(),
                pictures,
                buffers,
                indices: draw.indices.clone(),
                count: draw.index_count,
            });
        }
        let what = What::Pass {
            resolve: target.resolve.clone(),
            color: target.color.cloned(),
            depth: target.depth.cloned(),
            clear: target.clear,
            draws: all,
        };
        self.queue(false, what);
        Counters::add(&self.device.inner.counters.dispatches, draws.len() as u64);
    }

    /// Ends what kernels are recorded with: something else comes next.
    fn end(&mut self) {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
    }

    /// Records the commands: those of a step together, and each step after the
    /// one before it. (What needs another encoder waits by itself for all that
    /// Metal knows it to need.)
    fn record(&mut self) {
        self.steps.forget();
        let queued = std::mem::take(&mut self.queued);
        let mut order: Vec<&Queued> = queued.iter().collect();
        if self.order == Order::Backwards {
            order.reverse();
        }
        // (What isn't a kernel first, then those of a kernel together, and what
        // draws last.)
        let mut kernels: Vec<usize> = Vec::new();
        order.sort_by_cached_key(|q| {
            let what = match &q.what {
                What::Clear { .. } | What::Copy { .. } => 0,
                What::Dispatch { pipeline, .. } => 1 + number_of(Arc::as_ptr(pipeline) as usize, &mut kernels),
                What::Pass { .. } => usize::MAX,
            };
            (q.step, what)
        });
        for step in order.chunk_by(|a, b| a.step == b.step) {
            let other = step.partition_point(|q| matches!(q.what, What::Clear { .. } | What::Copy { .. }));
            let (other, step) = step.split_at(other);
            let passes = step.partition_point(|q| matches!(q.what, What::Dispatch { .. }));
            let (kernels, passes) = step.split_at(passes);
            if !other.is_empty() {
                self.end();
                self.fill_and_copy(other);
            }
            if !kernels.is_empty() {
                self.run(kernels);
            }
            for q in passes {
                self.end();
                self.pass(&q.what);
            }
        }
        self.end();
    }

    fn fill_and_copy(&self, all: &[&Queued]) {
        let blit = self.cb.blitCommandEncoder().expect("blit encoder");
        for q in all {
            match &q.what {
                What::Clear { buffer, at, len } => {
                    blit.fillBuffer_range_value(&buffer.raw, objc2_foundation::NSRange::new(*at, *len), 0)
                }
                What::Copy { from, to } => unsafe { blit.copyFromTexture_toTexture(&from.raw, &to.raw) },
                _ => {}
            }
        }
        blit.endEncoding();
    }

    /// Records the kernels of a step.
    fn run(&mut self, all: &[&Queued]) {
        let in_turn = self.order == Order::InTurn;
        let enc = match &self.enc {
            Some(enc) => {
                if !in_turn {
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
                    Counters::add(&self.device.inner.counters.barriers, 1);
                }
                enc.clone()
            }
            None => {
                let kind = match in_turn {
                    true => MTLDispatchType::Serial,
                    false => MTLDispatchType::Concurrent,
                };
                let enc = self
                    .cb
                    .computeCommandEncoderWithDispatchType(kind)
                    .expect("compute encoder");
                unsafe { enc.setSamplerState_atIndex(Some(&self.device.inner.sampler), 0) };
                self.enc.insert(enc).clone()
            }
        };
        for q in all {
            let What::Dispatch {
                pipeline,
                pictures,
                inputs,
                more,
                buffers,
                extra,
                threads,
                group,
            } = &q.what
            else {
                continue;
            };
            enc.setComputePipelineState(pipeline);
            unsafe {
                let read = &self.pictures[*pictures..];
                for (i, t) in read[..=*inputs].iter().enumerate() {
                    enc.setTexture_atIndex(Some(t), i);
                }
                for (i, t) in read[1 + inputs..][..*more].iter().enumerate() {
                    enc.setTexture_atIndex(Some(t), 17 + i);
                }
                for (i, (b, at)) in self.buffers[*buffers..][..=*extra].iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b), *at, i);
                }
            }
            match threads {
                Threads::Of(size) => enc.dispatchThreads_threadsPerThreadgroup(*size, *group),
                Threads::Counted(b, at) => unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &b.raw, *at, *group,
                    )
                },
            }
        }
    }

    fn pass(&self, what: &What) {
        let What::Pass {
            resolve,
            color,
            depth,
            clear,
            draws,
        } = what
        else {
            return;
        };
        let pass = MTLRenderPassDescriptor::new();
        unsafe {
            let c = pass.colorAttachments().objectAtIndexedSubscript(0);
            let [r, g, b, a] = clear.map(f64::from);
            c.setClearColor(MTLClearColor {
                red: r,
                green: g,
                blue: b,
                alpha: a,
            });
            c.setLoadAction(MTLLoadAction::Clear);
            match color {
                Some(msaa) => {
                    c.setTexture(Some(&msaa.raw));
                    c.setResolveTexture(Some(&resolve.raw));
                    c.setStoreAction(MTLStoreAction::MultisampleResolve);
                }
                None => {
                    c.setTexture(Some(&resolve.raw));
                    c.setStoreAction(MTLStoreAction::Store);
                }
            }
            if let Some(depth) = depth {
                let d = pass.depthAttachment();
                d.setTexture(Some(&depth.raw));
                d.setClearDepth(1.0);
                d.setLoadAction(MTLLoadAction::Clear);
                d.setStoreAction(MTLStoreAction::DontCare);
            }
        }
        let enc = self
            .cb
            .renderCommandEncoderWithDescriptor(&pass)
            .expect("render encoder");
        enc.setViewport(MTLViewport {
            originX: 0.0,
            originY: 0.0,
            width: resolve.desc.width as f64,
            height: resolve.desc.height as f64,
            znear: 0.0,
            zfar: 1.0,
        });
        enc.setCullMode(MTLCullMode::None);
        for d in draws {
            enc.setRenderPipelineState(&d.pipeline.state);
            if let Some(ds) = &d.pipeline.depth {
                enc.setDepthStencilState(Some(ds));
            }
            unsafe {
                for (i, (b, at)) in self.buffers[d.buffers..][..2].iter().enumerate() {
                    enc.setVertexBuffer_offset_atIndex(Some(b), *at, i);
                    enc.setFragmentBuffer_offset_atIndex(Some(b), *at, i);
                }
                for (i, t) in self.pictures[d.pictures..][..4].iter().enumerate() {
                    enc.setFragmentTexture_atIndex(Some(t), i);
                }
                enc.setFragmentSamplerState_atIndex(Some(&self.device.inner.sampler), 0);
                enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                    MTLPrimitiveType::Triangle,
                    d.count as usize,
                    MTLIndexType::UInt32,
                    &d.indices.raw,
                    0,
                );
            }
        }
        enc.endEncoding();
    }

    /// Schedules `drawable` to be shown when this frame completes.
    pub fn present(&mut self, drawable: &crate::surface::Drawable) {
        self.cb.presentDrawable(drawable.as_mtl());
    }

    /// What recording ran into, if it did.
    pub fn failed(&self) -> Option<&GpuError> {
        self.failed.as_ref()
    }

    /// How long handing the GPU pieces of the list took (a list is handed
    /// over whole here: none).
    pub fn handing(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// Hands the list to the GPU. What keeps it from executing (recording
    /// ran out of memory) is the error of waiting for it.
    pub fn submit(mut self) -> Submitted {
        if let Some(e) = self.failed.take() {
            return Submitted {
                cb: self.cb.clone(),
                failed: Some(e),
            };
        }
        self.record();
        self.submitted = true;
        self.cb.commit();
        let mut ring = self.device.inner.ring.lock().unwrap();
        ring.1[self.slot].pending = Some(Shared(self.cb.clone()));
        ring.1[self.slot].recording = false;
        Submitted {
            cb: self.cb.clone(),
            failed: None,
        }
    }
}

pub struct Submitted {
    cb: P<dyn MTLCommandBuffer>,
    /// It never executed, and why.
    failed: Option<GpuError>,
}

impl Submitted {
    /// GPU timing if the frame has finished, without blocking.
    pub fn try_timing(&self) -> Option<Result<GpuTiming, GpuError>> {
        if let Some(e) = &self.failed {
            return Some(Err(e.clone()));
        }
        match self.cb.status() {
            MTLCommandBufferStatus::Completed => Some(Ok(GpuTiming {
                gpu_ms: (self.cb.GPUEndTime() - self.cb.GPUStartTime()) * 1000.0,
            })),
            MTLCommandBufferStatus::Error => Some(Err(self.error())),
            _ => None,
        }
    }

    /// What the GPU gave up on it for.
    fn error(&self) -> GpuError {
        crate::has_given_up();
        let said = self.cb.error().map(|e| e.localizedDescription().to_string());
        GpuError::Execution(said.unwrap_or_default())
    }

    pub fn wait(self) -> Result<GpuTiming, GpuError> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        self.cb.waitUntilCompleted();
        if self.cb.status() == MTLCommandBufferStatus::Error {
            return Err(self.error());
        }
        let gpu_ms = (self.cb.GPUEndTime() - self.cb.GPUStartTime()) * 1000.0;
        Ok(GpuTiming { gpu_ms })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a virtual Mac reads, a buffer the GPU copies a picture into, is the
    /// picture, whatever its size and format, and what a real one reads.
    #[test]
    fn a_picture_read_by_copy_is_the_same() {
        let dev = Device::new().unwrap();
        for format in [PixelFormat::Rgba8Unorm, PixelFormat::Rgba16Float, PixelFormat::R16Float] {
            for (width, height) in [(1, 1), (7, 3), (320, 180), (1921, 5)] {
                let desc = TextureDesc {
                    width,
                    height,
                    format,
                    cpu_readable: false,
                };
                let bytes = (width * height) as usize * format.bytes_per_pixel();
                let px: Vec<u8> = (0..bytes).map(|i| (i % 59) as u8).collect();
                let from = dev.upload_texture(desc, &px).unwrap();
                let shared = TextureDesc {
                    cpu_readable: true,
                    ..desc
                };
                let to = dev.create_texture(shared).unwrap();
                let mut list = dev.begin().unwrap();
                list.copy_texture(&from, &to);
                list.submit().wait().unwrap();
                assert!(dev.read_by_copy(&to).unwrap() == px, "{format:?} {width}x{height}");
                assert!(dev.readback(&to).unwrap() == px, "{format:?} {width}x{height}");
            }
        }
    }
}
