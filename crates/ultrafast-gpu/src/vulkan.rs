//! Vulkan backend (Linux / NVIDIA L4, and macOS through MoltenVK for testing).
//!
//! Same kernel ABI as the Metal backend, mapped to one descriptor set that
//! is pushed per dispatch (VK_KHR_push_descriptor):
//!
//! | binding | contents                         | Metal equivalent |
//! |---------|----------------------------------|------------------|
//! | 0       | output storage image             | texture(0)       |
//! | 1..=16  | input sampled images (T0..T15)   | texture(1..)     |
//! | 17      | sampler (bilinear, clamp-to-zero)| sampler(0)       |
//! | 18      | params storage buffer (arena)    | buffer(0)        |
//! | 19..    | extra storage buffers (B1..B9)   | buffer(1..)      |
//!
//! Images live in GENERAL layout for their whole life. Command lists know what
//! each command reads and writes, and give each a step ([`Steps`]): after all
//! that wrote what it reads, and all that used what it writes. The GPU gets
//! them step by step, with a memory barrier between two: independent ones (the
//! many small pictures of a frame) overlap there, wherever in the list they
//! are, instead of draining it one after the other.

use crate::pipelines::{Pipelines, hash128};
use crate::stats::Counters;
use crate::steps::{Steps, Use};
use crate::{GpuError, GpuTiming, MemoryShortage, MemoryState, Order, PixelFormat, TextureDesc, TransferStats};
use ash::vk;
use ash::vk::Handle;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc};
use gpu_allocator::{AllocationError, MemoryLocation};
use std::ffi::{CStr, CString};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(windows)]
#[path = "vulkan_surface.rs"]
mod surface;
#[cfg(windows)]
pub use surface::{Drawable, Surface};

/// An OS handle to GPU memory shared with CUDA: a file descriptor, or a
/// Windows NT handle.
#[cfg(not(windows))]
pub type ExportedMemory = i32;
#[cfg(windows)]
pub type ExportedMemory = vk::HANDLE;

/// Frames recorded while earlier ones still execute: what a frame lets go
/// of stays alive until its slot in this ring comes round again.
pub const FRAMES_IN_FLIGHT: usize = 3;
const ARENA_BYTES: usize = 32 << 20;
/// For a lane of small pictures.
const SMALL_ARENA_BYTES: usize = 4 << 20;
const ARENA_ALIGN: usize = 256;
/// Allocations at least this large get their own device memory.
const DEDICATED_BYTES: u64 = 8 << 20;

#[derive(Clone, Copy)]
enum Dedicated {
    Image(vk::Image),
    Buffer(vk::Buffer),
}
const MAX_INPUTS: u32 = 16;
const BINDING_SAMPLER: u32 = 17;
const BINDING_PARAMS: u32 = 18;
const EXTRA_BUFFERS: u32 = 9;
/// Textures a kernel may read besides its inputs.
const EXTRA_INPUTS: u32 = 2;
const BINDING_EXTRA_INPUTS: u32 = BINDING_PARAMS + EXTRA_BUFFERS + 1;
/// Commands put in order and recorded at once, before the GPU gets them. It
/// starts on a long frame while the rest is being prepared; and handing over a
/// very long one at once, the driver waits until the GPU has worked through
/// most of it.
const PIECE: usize = 1024;
/// The same for a driver that runs on the CPU: it keeps what each command
/// needs until it has run them all.
const CPU_PIECE: usize = 512;
/// And while what is drawn may be told to stop: what it draws in takes its
/// memory only once it is worked off.
const MINDED_PIECE: usize = 16;
/// Pieces a list is handed over in at most (but for those it is minded with),
/// and how many of them have their time taken.
const MAX_PIECES: u32 = 256;
/// Queues for what is drawn by renderers whose own only compute.
const DRAWING: u32 = 2;

fn err(e: impl std::fmt::Display + 'static) -> GpuError {
    if (&e as &dyn std::any::Any).downcast_ref() == Some(&vk::Result::ERROR_DEVICE_LOST) {
        crate::has_given_up();
    }
    GpuError::Execution(e.to_string())
}

/// A failed Vulkan call as an error: out of memory as that, else by name.
fn vk_err(inner: &Inner, what: &str, e: vk::Result) -> GpuError {
    match e {
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => inner.shortage(what, 0),
        e => {
            if e == vk::Result::ERROR_DEVICE_LOST {
                crate::has_given_up();
            }
            GpuError::Execution(format!("{what}: {e}"))
        }
    }
}

/// A Vulkan list (extensions, devices), asked again while the driver says
/// it changed under the call (VK_INCOMPLETE): on Windows even the count
/// query does this now and then when several threads create devices at
/// once, and ash passes it on as an error.
fn listed<T>(what: &str, f: impl Fn() -> ash::prelude::VkResult<Vec<T>>) -> Result<Vec<T>, GpuError> {
    for wait in [1, 2, 4, 8, 16, 32] {
        match f() {
            Err(vk::Result::INCOMPLETE) => std::thread::sleep(std::time::Duration::from_millis(wait)),
            r => return r.map_err(|e| GpuError::Execution(format!("{what}: {e}"))),
        }
    }
    f().map_err(|e| GpuError::Execution(format!("{what}: {e}")))
}

/// Where compiled pipelines for a driver (by its pipeline-cache UUID) are
/// kept ([`Pipelines`]): `$ULTRAFAST_CACHE_DIR/pipelines/<uuid>`, else under
/// the user's cache directory. `ULTRAFAST_PIPELINE_CACHE=0` turns the
/// cache off.
fn pipeline_cache_dir(uuid: &[u8; 16]) -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    if std::env::var_os("ULTRAFAST_PIPELINE_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    let dir = std::env::var_os("ULTRAFAST_CACHE_DIR").map(PathBuf::from).or_else(|| {
        if cfg!(windows) {
            return std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("ultrafast"));
        }
        let home = PathBuf::from(std::env::var_os("HOME")?);
        Some(if cfg!(target_os = "macos") {
            home.join("Library/Caches/ultrafast")
        } else {
            std::env::var_os("XDG_CACHE_HOME")
                .map(|d| PathBuf::from(d).join("ultrafast"))
                .unwrap_or_else(|| home.join(".cache/ultrafast"))
        })
    })?;
    let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    Some(dir.join("pipelines").join(hex))
}

/// `$ULTRAFAST_SHARED_CACHE_DIR/pipelines/<uuid>`: compiled pipelines other
/// machines with this driver stored (a bucket mount), read on a local miss
/// and written after a compile.
fn shared_pipeline_dir(uuid: &[u8; 16]) -> Option<std::path::PathBuf> {
    if std::env::var_os("ULTRAFAST_PIPELINE_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    let dir = std::env::var_os("ULTRAFAST_SHARED_CACHE_DIR").filter(|d| !d.is_empty())?;
    let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    Some(std::path::PathBuf::from(dir).join("pipelines").join(hex))
}

/// Which bindings pipelines are made for (one list per set), for the keys of
/// their stored binaries. A driver can use one made for other bindings no
/// better than none at all, and would compile the pipeline in every run: the
/// key said that it is stored.
fn bindings_key(sets: &[&[vk::DescriptorSetLayoutBinding]]) -> u128 {
    let bytes = |set: &[vk::DescriptorSetLayoutBinding]| -> Vec<u8> {
        set.iter()
            .flat_map(|b| {
                [
                    b.binding,
                    b.descriptor_type.as_raw() as u32,
                    b.descriptor_count,
                    b.stage_flags.as_raw(),
                ]
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    };
    let sets: Vec<Vec<u8>> = sets.iter().map(|s| bytes(s)).collect();
    hash128(&sets.iter().map(|s| &s[..]).collect::<Vec<_>>())
}

/// Creates a pipeline through its own stored driver binary: a pipeline
/// built before (by any process, for this driver) loads in place of a
/// driver compile; a new one is compiled and its binary written next to
/// the others. One file per pipeline, so a process reads only what it
/// uses and concurrent writers never merge.
fn cached_pipeline(
    inner: &Inner,
    key: u128,
    create: impl FnOnce(vk::PipelineCache) -> Result<vk::Pipeline, vk::Result>,
) -> Result<vk::Pipeline, vk::Result> {
    let kept = &inner.pipelines;
    // Whoever needs the same one meanwhile finds it stored.
    let being_made = kept
        .dir()
        .map(|_| inner.being_made.lock().unwrap().entry(key).or_default().clone());
    let _made = being_made.as_ref().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
    let stored = kept.load(key);
    let d = &inner.device;
    let cache = match &stored {
        Some(data) => unsafe {
            d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data), None)
        },
        None => unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) },
    }
    .unwrap_or(vk::PipelineCache::null());
    let t0 = std::time::Instant::now();
    let result = create(cache);
    if stored.is_some() {
        inner.cache_hits.fetch_add(1, Ordering::Relaxed);
    } else {
        inner.cache_compiled.fetch_add(1, Ordering::Relaxed);
        inner
            .cache_compile_us
            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    if result.is_ok()
        && stored.is_none()
        && cache != vk::PipelineCache::null()
        && (kept.dir().is_some() || kept.shared().is_some())
        && let Ok(data) = unsafe { d.get_pipeline_cache_data(cache) }
    {
        kept.store(key, data);
    }
    if cache != vk::PipelineCache::null() {
        unsafe { d.destroy_pipeline_cache(cache, None) };
    }
    result
}

/// A buffer and its memory: a sub-allocation, or memory of its own
/// (exported to another API). `ptr` is null for GPU-only memory.
struct RawBuffer {
    buffer: vk::Buffer,
    alloc: Option<Allocation>,
    own: vk::DeviceMemory,
    own_bytes: u64,
    ptr: *mut u8,
    len: usize,
    untouched: Untouched,
}

/// Memory a driver that runs on the CPU set aside for something: it takes it
/// only when that is drawn in for the first time.
struct Untouched(AtomicBool);

impl Untouched {
    fn new(so: bool) -> Untouched {
        Untouched(AtomicBool::new(so))
    }

    /// Whether it still is, and from now on no longer.
    fn touch(&self) -> bool {
        self.0.load(Ordering::Relaxed) && self.0.swap(false, Ordering::Relaxed)
    }
}

struct Slot {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    /// For the later pieces of long lists, and what gets new textures ready
    /// ahead of them.
    more: Vec<vk::CommandBuffer>,
    fence: vk::Fence,
    /// When each piece started and ended, and then when the first textures
    /// to be got ready were.
    queries: vk::QueryPool,
    arena: RawBuffer,
    generation: u64,
    pending: bool,
    /// A frame is being recorded into it (from `begin` until it is
    /// submitted or dropped): another thread must not take it.
    recording: bool,
    /// Resources the last submission used, kept alive until its fence is
    /// waited (Metal command buffers retain them implicitly; Vulkan doesn't).
    retained: Vec<Retained>,
    /// Where its lists draw, when their queue only computes.
    away: Option<Away>,
}

/// What a list draws with on another queue than its own.
struct Away {
    pool: vk::CommandPool,
    cbs: Vec<vk::CommandBuffer>,
    /// The two queues take turns by it: a timeline, and how far it was taken.
    turns: vk::Semaphore,
    turn: u64,
}

/// A queue, and the family it is of.
struct Queue {
    family: u32,
    handle: Mutex<vk::Queue>,
}

#[allow(dead_code)]
enum Retained {
    Texture(Arc<TexInner>),
    Buffer(Arc<BufInner>),
    Kernel(Arc<KernelInner>),
    Setup(Pending),
}

struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    /// What lists are submitted to; each [`Device`] handle has one of them (a
    /// lane). The first `drawing` draw, too. Those after them only compute:
    /// the GPU works on what several of these hold side by side, where the
    /// others take turns.
    queues: Vec<Queue>,
    drawing: usize,
    /// How many lanes submit to each, or draw there.
    lanes: Mutex<Vec<usize>>,
    /// Both families, when there are two: what is made is used by either.
    families: Vec<u32>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pdev: vk::PhysicalDevice,
    /// VK_EXT_memory_budget is enabled: real per-heap usage is known.
    memory_budget: bool,
    #[cfg_attr(windows, allow(dead_code))]
    external_fd: Option<ash::khr::external_memory_fd::Device>,
    /// The same as Windows handles (NVENC on Windows).
    #[cfg(windows)]
    external_win32: Option<ash::khr::external_memory_win32::Device>,
    /// The instance can make window surfaces (Windows: the preview window).
    #[cfg_attr(not(windows), allow(dead_code))]
    surface_ext: bool,
    /// Presenting to windows (VK_KHR_swapchain), when `surface_ext`.
    #[cfg_attr(not(windows), allow(dead_code))]
    swapchain: Option<ash::khr::swapchain::Device>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    draw_set_layout: vk::DescriptorSetLayout,
    draw_layout: vk::PipelineLayout,
    /// [`bindings_key`] of both.
    bindings: u128,
    sampler: vk::Sampler,
    oneshot: Mutex<(vk::CommandPool, vk::CommandBuffer, vk::Fence)>,
    counters: Counters,
    /// Sub-allocates every image and buffer from large blocks: drivers cap
    /// the number of live allocations (4096 on NVIDIA) and each costs a
    /// kernel call.
    allocator: Mutex<ManuallyDrop<Allocator>>,
    /// Device-local bytes in live allocations, and the most there have been
    /// since [`Device::reset_peak`].
    live_bytes: std::sync::atomic::AtomicU64,
    peak_bytes: std::sync::atomic::AtomicU64,
    /// The same since [`Device::take_frame_peak`].
    frame_peak: std::sync::atomic::AtomicU64,
    /// The most device-local memory this process may allocate (0: whatever
    /// the GPU has).
    limit: std::sync::atomic::AtomicU64,
    /// Device memory to count as other programs' ([`Device::pretend_others`]).
    others: std::sync::atomic::AtomicU64,
    timestamp_period: f64,
    /// The most bytes of a buffer a kernel can read.
    max_buffer: u64,
    queue_family: u32,
    name: String,
    traits: crate::Traits,
    /// The driver does the work on the CPU (llvmpipe, SwiftShader).
    cpu: bool,
    /// Compiled pipelines carried between processes ([`cached_pipeline`]).
    pipelines: Arc<Pipelines>,
    /// One lock for each that was asked for: it is held while it is made.
    being_made: Mutex<std::collections::HashMap<u128, Arc<Mutex<()>>>>,
    /// Pipelines loaded from stored binaries, compiled by the driver, and
    /// the time those compiles took.
    cache_hits: std::sync::atomic::AtomicU64,
    cache_compiled: std::sync::atomic::AtomicU64,
    cache_compile_us: std::sync::atomic::AtomicU64,
}

/// Held while an instance is made and its GPUs are listed: one device starts at
/// a time. The loader scans the drivers then, and NVIDIA's isn't safe to scan from
/// two threads at once (two renderers starting together crashed in its X11
/// probe). And llvmpipe goes through all the instances there are to say how much
/// memory is held, also one that is half made or half gone (Mesa 26.3 crashed
/// so): it is asked, and its instances end, under this lock.
fn loader() -> MutexGuard<'static, ()> {
    static LOADER: Mutex<()> = Mutex::new(());
    LOADER.lock().unwrap_or_else(|e| e.into_inner())
}

// SAFETY: Vulkan handles are plain identifiers; every externally
// synchronized object (queue, command pools, ring) is behind a Mutex.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            let d = &self.device;
            // A panic elsewhere may have poisoned a lock; tear down anyway.
            let (pool, _, fence) = *self.oneshot.get_mut().unwrap_or_else(|e| e.into_inner());
            d.destroy_command_pool(pool, None);
            d.destroy_fence(fence, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_pipeline_layout(self.draw_layout, None);
            d.destroy_descriptor_set_layout(self.draw_set_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            ManuallyDrop::drop(&mut self.allocator.lock().unwrap_or_else(|e| e.into_inner()));
            d.destroy_device(None);
            let _others = self.cpu.then(loader);
            self.instance.destroy_instance(None);
        }
    }
}

/// Handle to the GPU. Cheap to clone and safe to share across threads.
/// Clones submit to the same queue; [`Device::fork`] makes a handle with
/// its own queue, so renderers on several threads run side by side on the
/// GPU instead of waiting on each other's barriers.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
    lane: Arc<Lane>,
}

/// One queue and its ring of frames in flight.
struct Lane {
    queue: usize,
    /// Where it draws: the same one, unless that only computes.
    draws: usize,
    ring: Mutex<(usize, Vec<Slot>)>,
    /// Work new textures need before first use (layout setup, uploads),
    /// done ahead of what this lane hands the GPU next instead of by a
    /// submit-and-wait of its own per texture. (Locked until it is handed
    /// over: another list may use them, too.)
    pending: Mutex<Vec<Pending>>,
    /// See [`Device::set_order`].
    order: Mutex<Order>,
    inner: Arc<Inner>,
}

enum Pending {
    /// UNDEFINED -> GENERAL.
    Init(Arc<TexInner>),
    /// Copy tightly packed rows from a staging buffer (after its Init).
    Upload(Arc<TexInner>, Arc<BufInner>),
}

impl Pending {
    fn texture(&self) -> &Arc<TexInner> {
        match self {
            Pending::Init(t) | Pending::Upload(t, _) => t,
        }
    }
}

impl Lane {
    /// Records these into `cb`, followed by a barrier.
    fn set_up(&self, cb: vk::CommandBuffer, pending: &[Pending]) {
        if pending.is_empty() {
            return;
        }
        let d = &self.inner.device;
        let inits: Vec<vk::ImageMemoryBarrier> = pending
            .iter()
            .filter_map(|p| match p {
                Pending::Init(t) => Some(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(t.image)
                        .subresource_range(color_range())
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE),
                ),
                _ => None,
            })
            .collect();
        unsafe {
            if !inits.is_empty() {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &inits,
                );
            }
            for p in pending {
                if let Pending::Upload(t, b) = p {
                    let region = [buffer_image_region(t.desc.width, t.desc.height)];
                    d.cmd_copy_buffer_to_image(cb, b.raw.buffer, t.image, vk::ImageLayout::GENERAL, &region);
                }
            }
        }
        self.inner.full_barrier(cb);
    }
}

// SAFETY: the ring's slots (mapped arena pointers, command pools) are only
// touched behind its Mutex.
unsafe impl Send for Lane {}
unsafe impl Sync for Lane {}

impl Drop for Lane {
    fn drop(&mut self) {
        let inner = &self.inner;
        {
            let mut on = inner.lanes.lock().unwrap_or_else(|e| e.into_inner());
            count_lane(&mut on, self.queue, self.draws, -1);
        }
        unsafe {
            for mut s in self.ring.get_mut().unwrap_or_else(|e| e.into_inner()).1.drain(..) {
                let _ = inner.device.wait_for_fences(&[s.fence], true, u64::MAX);
                inner.device.destroy_command_pool(s.pool, None);
                if let Some(a) = s.away.take() {
                    inner.device.destroy_command_pool(a.pool, None);
                    inner.device.destroy_semaphore(a.turns, None);
                }
                inner.device.destroy_fence(s.fence, None);
                inner.device.destroy_query_pool(s.queries, None);
                inner.destroy_buffer(&mut s.arena);
            }
        }
    }
}

impl Lane {
    fn new(inner: &Arc<Inner>, arena: usize) -> Result<Self, GpuError> {
        let (queue, draws) = {
            let mut on = inner.lanes.lock().unwrap_or_else(|e| e.into_inner());
            let (queue, draws) = queues_for_one_more(&on, inner.drawing);
            count_lane(&mut on, queue, draws, 1);
            (queue, draws)
        };
        let mut lane = Self {
            queue,
            draws,
            ring: Mutex::new((0, Vec::new())),
            pending: Mutex::new(Vec::new()),
            order: Mutex::new(Order::asked()),
            inner: inner.clone(),
        };
        for _ in 0..FRAMES_IN_FLIGHT {
            let slot = inner.new_slot(inner.queues[queue].family, arena)?;
            lane.ring.get_mut().unwrap_or_else(|e| e.into_inner()).1.push(slot);
        }
        Ok(lane)
    }
}

/// Where one more lane submits, and where it draws, when so many are on each
/// queue and the first `drawing` of them draw: where the fewest are. The
/// first of all is the device's own, whose work is for one renderer; the
/// others submit where there is only computing, if there is.
fn queues_for_one_more(on: &[usize], drawing: usize) -> (usize, usize) {
    let fewest = |queues: std::ops::Range<usize>| queues.min_by_key(|&q| on[q]).unwrap_or(0);
    let draws = fewest(0..drawing);
    match on.iter().all(|n| *n == 0) || on.len() == drawing {
        true => (draws, draws),
        false => (fewest(drawing..on.len()), draws),
    }
}

/// So many lanes more (or fewer) submit to `queue` and draw on `draws`.
fn count_lane(on: &mut [usize], queue: usize, draws: usize, more: isize) {
    on[queue] = on[queue].saturating_add_signed(more);
    if draws != queue {
        on[draws] = on[draws].saturating_add_signed(more);
    }
}

struct TexInner {
    image: vk::Image,
    view: vk::ImageView,
    alloc: Option<Allocation>,
    desc: TextureDesc,
    device: Arc<Inner>,
    /// A window image: the swapchain owns it (only the view is ours).
    swapchain: bool,
    untouched: Untouched,
    /// See [`Texture::stand_in`].
    stands_in: AtomicBool,
}

impl TexInner {
    /// The memory behind it.
    fn bytes(&self) -> u64 {
        self.alloc.as_ref().map_or(0, |a| a.size())
    }
}

impl Drop for TexInner {
    fn drop(&mut self) {
        unsafe {
            self.device.device.destroy_image_view(self.view, None);
            if !self.swapchain {
                self.device.device.destroy_image(self.image, None);
            }
        }
        if let Some(a) = self.alloc.take() {
            self.device.free(a);
        }
    }
}

/// A GPU texture. Cheap to clone (reference counted).
#[derive(Clone)]
pub struct Texture {
    inner: Arc<TexInner>,
}

impl Texture {
    pub fn desc(&self) -> TextureDesc {
        self.inner.desc
    }

    /// Identity for caching: two handles to the same GPU texture compare equal.
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// From here on it only stands in where a kernel has no picture to read or
    /// to draw in: nothing is written to it any more, and commands that name
    /// it don't wait for each other.
    pub fn stand_in(&self) {
        self.inner.stands_in.store(true, Ordering::Relaxed);
    }

    /// All of it, if commands wait for each other's use of it.
    fn whole(&self) -> Option<Use> {
        let free = self.inner.stands_in.load(Ordering::Relaxed);
        (!free).then(|| Use::All(self.inner.image.as_raw()))
    }

    /// It is filled with what it shows, at once.
    fn filled(&self) {
        if self.inner.untouched.touch() && self.inner.device.cpu {
            crate::host::taking(self.inner.bytes());
        }
    }
}

struct BufInner {
    raw: RawBuffer,
    device: Arc<Inner>,
}

impl Drop for BufInner {
    fn drop(&mut self) {
        self.device.destroy_buffer(&mut self.raw);
    }
}

// SAFETY: the mapped pointer is only written by the owner between frames.
unsafe impl Send for BufInner {}
unsafe impl Sync for BufInner {}

/// A GPU storage buffer (host-visible).
#[derive(Clone)]
pub struct Buffer {
    inner: Arc<BufInner>,
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.inner.raw.len
    }

    /// Whether this handle is the buffer's only one (nothing else, a frame
    /// in flight included, still holds it).
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    pub fn is_empty(&self) -> bool {
        self.inner.raw.len == 0
    }

    /// The buffer's memory, for filling it from the CPU in place (a
    /// decoder reading frames straight into GPU-visible memory). Writers
    /// report the bytes with [`Device::note_upload`].
    ///
    /// # Safety
    /// No GPU work may access the buffer, and no other slice of it may be
    /// alive, while the returned slice is.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn mapped(&self) -> &mut [u8] {
        let r = &self.inner.raw;
        assert!(!r.ptr.is_null(), "buffer is not host-visible");
        unsafe { std::slice::from_raw_parts_mut(r.ptr, r.len) }
    }
}

struct LibInner {
    module: vk::ShaderModule,
    /// Content hash of the SPIR-V (the pipeline cache key's base).
    hash: u128,
    /// Entry point name -> workgroup size, parsed from the SPIR-V.
    local_sizes: Vec<(String, [u32; 3])>,
    device: Arc<Inner>,
}

impl Drop for LibInner {
    fn drop(&mut self) {
        unsafe { self.device.device.destroy_shader_module(self.module, None) };
    }
}

/// A compiled SPIR-V module holding one or more kernels.
#[derive(Clone)]
pub struct Library {
    inner: Arc<LibInner>,
}

struct KernelInner {
    pipeline: vk::Pipeline,
    local: [u32; 3],
    name: String,
    device: Arc<Inner>,
}

impl Drop for KernelInner {
    fn drop(&mut self) {
        unsafe { self.device.device.destroy_pipeline(self.pipeline, None) };
    }
}

/// A compiled compute pipeline. Cheap to clone.
#[derive(Clone)]
pub struct Kernel {
    inner: Arc<KernelInner>,
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// How many threads a group of it can have at most: as many as the device
    /// says.
    pub fn most_threads(&self) -> u32 {
        u32::MAX
    }
}

fn vk_format(f: PixelFormat) -> vk::Format {
    match f {
        PixelFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        PixelFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        PixelFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        PixelFormat::R32Float => vk::Format::R32_SFLOAT,
        PixelFormat::R16Float => vk::Format::R16_SFLOAT,
        PixelFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        PixelFormat::Depth32Float => vk::Format::D32_SFLOAT,
    }
}

fn new_command_buffer(device: &ash::Device, pool: vk::CommandPool) -> Result<vk::CommandBuffer, vk::Result> {
    let info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    Ok(unsafe { device.allocate_command_buffers(&info)? }[0])
}

/// A command pool with one primary command buffer and a signaled fence.
fn new_pool(
    device: &ash::Device,
    queue_family: u32,
) -> Result<(vk::CommandPool, vk::CommandBuffer, vk::Fence), GpuError> {
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
            None,
        )
    }
    .map_err(err)?;
    let cb = new_command_buffer(device, pool).map_err(err)?;
    let fence = unsafe {
        device.create_fence(
            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
            None,
        )
    }
    .map_err(err)?;
    Ok((pool, cb, fence))
}

impl Inner {
    /// A ring slot for the queues of a family: its command pool and buffer,
    /// fence, timestamp queries and param arena.
    fn new_slot(&self, family: u32, arena: usize) -> Result<Slot, GpuError> {
        let (pool, cb, fence) = new_pool(&self.device, family)?;
        let queries = unsafe {
            self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2 * MAX_PIECES + 2),
                None,
            )
        }
        .map_err(err)?;
        let arena = self.host_buffer(arena, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        Ok(Slot {
            pool,
            cb,
            more: Vec::new(),
            fence,
            queries,
            arena,
            generation: 0,
            pending: false,
            recording: false,
            retained: Vec::new(),
            away: None,
        })
    }

    /// What a slot whose queue only computes draws with.
    fn new_away(&self) -> Result<Away, GpuError> {
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family);
        let pool = unsafe { self.device.create_command_pool(&info, None) }.map_err(err)?;
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        match unsafe { self.device.create_semaphore(&info, None) } {
            Ok(turns) => Ok(Away {
                pool,
                cbs: Vec::new(),
                turns,
                turn: 0,
            }),
            Err(e) => {
                unsafe { self.device.destroy_command_pool(pool, None) };
                Err(err(e))
            }
        }
    }

    /// `info` for a buffer all queues use.
    fn for_all<'a>(&'a self, info: vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
        match self.families.len() {
            0 | 1 => info,
            _ => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families),
        }
    }

    /// The same for an image.
    fn image_for_all<'a>(&'a self, info: vk::ImageCreateInfo<'a>) -> vk::ImageCreateInfo<'a> {
        match self.families.len() {
            0 | 1 => info,
            _ => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families),
        }
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, GpuError> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .ok_or_else(|| err("no suitable memory type"))
    }

    fn host_buffer(&self, len: usize, usage: vk::BufferUsageFlags) -> Result<RawBuffer, GpuError> {
        self.buffer_at(len, usage, MemoryLocation::CpuToGpu, "host buffer")
    }

    /// A buffer in `loc`: CpuToGpu (written by the CPU, read by the GPU:
    /// device-local and mapped when the GPU exposes such memory), GpuToCpu
    /// (cached, for readbacks) or GpuOnly (unmapped).
    fn buffer_at(
        &self,
        len: usize,
        usage: vk::BufferUsageFlags,
        loc: MemoryLocation,
        name: &str,
    ) -> Result<RawBuffer, GpuError> {
        let len = len.max(16);
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &self.for_all(vk::BufferCreateInfo::default().size(len as u64).usage(usage)),
                    None,
                )
                .map_err(err)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let alloc = match self.alloc(name, req, loc, Dedicated::Buffer(buffer)) {
                Ok(a) => a,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            self.device
                .bind_buffer_memory(buffer, alloc.memory(), alloc.offset())
                .map_err(err)?;
            let ptr = alloc
                .mapped_ptr()
                .map(|p| p.as_ptr().cast::<u8>())
                .unwrap_or(std::ptr::null_mut());
            Ok(RawBuffer {
                buffer,
                alloc: Some(alloc),
                own: vk::DeviceMemory::null(),
                own_bytes: 0,
                ptr,
                len,
                // (What the CPU writes was looked at when it was made.)
                untouched: Untouched::new(loc == MemoryLocation::GpuOnly),
            })
        }
    }

    /// Sub-allocates `requirements` in `location`, or gives `dedicated`
    /// its own memory when it is large: big textures come and go as caches
    /// evict them, and sharing blocks with them fragments memory badly.
    fn alloc(
        &self,
        name: &str,
        requirements: vk::MemoryRequirements,
        location: MemoryLocation,
        dedicated: Dedicated,
    ) -> Result<Allocation, GpuError> {
        // (What only a GPU draws in is no memory of the computer's, or is
        // taken as it is drawn in: see `CommandList::draws_in`.)
        if location != MemoryLocation::GpuOnly {
            crate::host::taking(requirements.size);
        }
        crate::host::may_go_on()?;
        let big = requirements.size >= DEDICATED_BYTES;
        let (linear, allocation_scheme) = match dedicated {
            Dedicated::Image(i) if big => (false, AllocationScheme::DedicatedImage(i)),
            Dedicated::Image(_) => (false, AllocationScheme::GpuAllocatorManaged),
            Dedicated::Buffer(b) if big => (true, AllocationScheme::DedicatedBuffer(b)),
            Dedicated::Buffer(_) => (true, AllocationScheme::GpuAllocatorManaged),
        };
        let device = location == MemoryLocation::GpuOnly;
        let limit = self.limit.load(Ordering::Relaxed);
        let others = self.others.load(Ordering::Relaxed);
        if device && limit > 0 && self.live_bytes.load(Ordering::Relaxed) + requirements.size + others > limit {
            return Err(self.shortage(name, requirements.size));
        }
        let allocate = |scheme| {
            self.allocator.lock().unwrap().allocate(&AllocationCreateDesc {
                name,
                requirements,
                location,
                linear,
                allocation_scheme: scheme,
            })
        };
        let made = match allocate(allocation_scheme) {
            // No room for another block to sub-allocate from: memory of
            // exactly its own size may still fit.
            Err(AllocationError::OutOfMemory) if !big => allocate(match dedicated {
                Dedicated::Image(i) => AllocationScheme::DedicatedImage(i),
                Dedicated::Buffer(b) => AllocationScheme::DedicatedBuffer(b),
            }),
            made => made,
        };
        match made {
            Ok(a) => {
                if a.memory_properties().contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    self.count_live(a.size());
                }
                Ok(a)
            }
            Err(AllocationError::OutOfMemory) => Err(self.shortage(name, requirements.size)),
            Err(e) => Err(GpuError::Execution(format!(
                "{name} ({} bytes): {e}",
                requirements.size
            ))),
        }
    }

    fn count_live(&self, bytes: u64) {
        let live = self.live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_bytes.fetch_max(live, Ordering::Relaxed);
        self.frame_peak.fetch_max(live, Ordering::Relaxed);
    }

    fn free(&self, a: Allocation) {
        if a.memory_properties().contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            self.live_bytes.fetch_sub(a.size(), Ordering::Relaxed);
        }
        let _ = self.allocator.lock().unwrap_or_else(|e| e.into_inner()).free(a);
    }

    /// The GPU's memory now (see [`MemoryState`]).
    fn memory_state(&self) -> MemoryState {
        let limit = self.limit.load(Ordering::Relaxed);
        let m = &self.mem_props;
        let device_heaps = || {
            (0..m.memory_heap_count as usize)
                .filter(|&i| m.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        };
        // The largest device-local heap: the one textures live in.
        let heap = device_heaps().max_by_key(|&i| m.memory_heaps[i].size);
        let size = heap.map_or(0, |i| m.memory_heaps[i].size);
        let live = self.live_bytes.load(Ordering::Relaxed);
        if limit > 0 {
            return MemoryState {
                total: limit,
                used: live,
                budget: limit.saturating_sub(self.others.load(Ordering::Relaxed)),
            };
        }
        if !self.memory_budget {
            return MemoryState {
                total: size,
                used: live,
                budget: size,
            };
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        let others = self.cpu.then(loader);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut props)
        };
        drop(others);
        MemoryState {
            total: size,
            used: device_heaps().map(|i| budget.heap_usage[i]).sum(),
            budget: heap.map_or(size, |i| budget.heap_budget[i]).min(size),
        }
    }

    /// The error for `what` (of `bytes`) not fitting.
    fn shortage(&self, what: &str, bytes: u64) -> GpuError {
        GpuError::OutOfMemory(MemoryShortage {
            what: what.to_string(),
            bytes,
            memory: self.memory_state(),
        })
    }

    fn destroy_buffer(&self, raw: &mut RawBuffer) {
        unsafe { self.device.destroy_buffer(raw.buffer, None) };
        if let Some(a) = raw.alloc.take() {
            self.free(a);
        }
        if raw.own != vk::DeviceMemory::null() {
            unsafe { self.device.free_memory(raw.own, None) };
            raw.own = vk::DeviceMemory::null();
            self.live_bytes.fetch_sub(raw.own_bytes, Ordering::Relaxed);
        }
    }

    /// Runs `record` in a one-shot command buffer and waits for it.
    fn oneshot(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<(), GpuError> {
        let os = self.oneshot.lock().unwrap();
        let (pool, cb, fence) = *os;
        unsafe {
            self.device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| vk_err(self, "one-off commands", e))?;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| vk_err(self, "one-off commands", e))?;
            record(cb);
            self.device
                .end_command_buffer(cb)
                .map_err(|e| vk_err(self, "one-off commands", e))?;
            self.device
                .reset_fences(&[fence])
                .map_err(|e| vk_err(self, "one-off commands", e))?;
            let cbs = [cb];
            let submit = vk::SubmitInfo::default().command_buffers(&cbs);
            {
                let q = self.queues[0].handle.lock().unwrap();
                self.device
                    .queue_submit(*q, &[submit], fence)
                    .map_err(|e| vk_err(self, "one-off commands", e))?;
            }
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| vk_err(self, "one-off commands", e))?;
        }
        Ok(())
    }

    fn full_barrier(&self, cb: vk::CommandBuffer) {
        let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(access)
            .dst_access_mask(access | vk::AccessFlags::HOST_READ)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }
}

impl Device {
    /// The GPU with one queue: what a renderer on one thread submits to.
    pub fn new() -> Result<Self, GpuError> {
        Self::with_lanes(1)
    }

    /// The GPU with up to `lanes` queues (as many as its compute family
    /// has, at most 8), for that many renderers made with [`Device::fork`]
    /// to run side by side. Each queue costs start-up and teardown time
    /// (on NVIDIA a channel, about 25 ms each), so only callers that fork
    /// ask for more than one.
    pub fn with_lanes(lanes: usize) -> Result<Self, GpuError> {
        unsafe { Self::create(lanes) }
    }

    unsafe fn create(lanes: usize) -> Result<Self, GpuError> {
        let scan = loader();
        let entry = load_entry()?;
        let app = CString::new("ultrafast").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app)
            .engine_name(&app)
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let mut inst_ext: Vec<*const i8> = Vec::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        let available = listed("instance extensions", || unsafe {
            entry.enumerate_instance_extension_properties(None)
        })?;
        let has_ext = |n: &CStr| available.iter().any(|e| e.extension_name_as_c_str().ok() == Some(n));
        if has_ext(ash::khr::portability_enumeration::NAME) {
            inst_ext.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        if has_ext(ash::khr::get_physical_device_properties2::NAME) {
            inst_ext.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
        }
        // Window surfaces for the preview window (Windows only for now).
        let surface_ext = cfg!(windows) && has_ext(ash::khr::surface::NAME) && has_ext(ash::khr::win32_surface::NAME);
        if surface_ext {
            inst_ext.push(ash::khr::surface::NAME.as_ptr());
            inst_ext.push(ash::khr::win32_surface::NAME.as_ptr());
        }
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(&inst_ext)
                    .flags(flags),
                None,
            )
        }
        .map_err(err)?;

        // Prefer a discrete GPU with a compute queue.
        let pdevs = listed("GPUs", || unsafe { instance.enumerate_physical_devices() })?;
        drop(scan);
        let mut best: Option<(vk::PhysicalDevice, u32, i32)> = None;
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(family) = qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)) else {
                continue;
            };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            };
            if best.is_none_or(|b| score > b.2) {
                best = Some((pd, family as u32, score));
            }
        }
        let (pdev, queue_family, _) = best.ok_or(GpuError::NoDevice)?;
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let cpu = props.device_type == vk::PhysicalDeviceType::CPU;
        let traits = crate::Traits {
            class: match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => crate::Class::Large,
                vk::PhysicalDeviceType::CPU => crate::Class::Cpu,
                _ => crate::Class::Small,
            },
            group_threads: props.limits.max_compute_work_group_invocations,
            shared_bytes: props.limits.max_compute_shared_memory_size,
            id: format!(
                "{:04x}-{:04x}-{:08x}-{}",
                props.vendor_id,
                props.device_id,
                props.driver_version,
                props.pipeline_cache_uuid.map(|b| format!("{b:02x}")).concat()
            ),
        };
        // Said once a process: the device is opened once per command, but a
        // server opens one per session.
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if cpu && !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::note(&crate::cpu_device_warning(&name));
        }

        let dev_exts = listed("device extensions", || unsafe {
            instance.enumerate_device_extension_properties(pdev)
        })?;
        let dev_has = |n: &CStr| dev_exts.iter().any(|e| e.extension_name_as_c_str().ok() == Some(n));
        if !dev_has(ash::khr::push_descriptor::NAME) {
            return Err(GpuError::Execution("VK_KHR_push_descriptor is required".into()));
        }
        let mut exts = vec![ash::khr::push_descriptor::NAME.as_ptr()];
        let portability = c"VK_KHR_portability_subset";
        if dev_has(portability) {
            exts.push(portability.as_ptr());
        }
        let memory_budget = dev_has(ash::ext::memory_budget::NAME);
        if memory_budget {
            exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        // Exporting memory to CUDA (NVENC / NVDEC interop on Linux).
        let external_fd = dev_has(ash::khr::external_memory_fd::NAME);
        if external_fd {
            exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
        }
        // The same through Windows handles (NVENC on Windows).
        #[cfg(windows)]
        let external_win32 = dev_has(ash::khr::external_memory_win32::NAME);
        #[cfg(windows)]
        if external_win32 {
            exts.push(ash::khr::external_memory_win32::NAME.as_ptr());
        }
        let swapchain_ext = surface_ext && dev_has(ash::khr::swapchain::NAME);
        if swapchain_ext {
            exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        // A queue per lane asked for, as far as the family has them. Several
        // lanes get those of a family that only computes, where there is one
        // (NVIDIA: 8 queues, and 16 that draw): the GPU works on what these
        // hold side by side, and on that of those that draw in turns.
        let wanted = lanes.clamp(1, 9) as u32;
        let all = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let computes = |q: &vk::QueueFamilyProperties| {
            q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && q.queue_count > 1
                && q.timestamp_valid_bits > 0
        };
        let beside = all.iter().position(computes).filter(|_| wanted > 1).map(|f| f as u32);
        let drawing = match beside {
            Some(_) => DRAWING,
            None => wanted.min(8),
        };
        let drawing = drawing.min(all[queue_family as usize].queue_count);
        let computing = beside.map_or(0, |f| (wanted - 1).min(all[f as usize].queue_count));
        let priorities = vec![1.0f32; drawing.max(computing) as usize];
        let mut queue_info = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities[..drawing as usize]),
        ];
        if let Some(f) = beside {
            queue_info.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(f)
                    .queue_priorities(&priorities[..computing as usize]),
            );
        }
        let families: Vec<u32> = [Some(queue_family), beside].into_iter().flatten().collect();
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_write_without_format(true)
            .shader_storage_image_read_without_format(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let device = unsafe {
            instance.create_device(
                pdev,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_info)
                    .enabled_extension_names(&exts)
                    .enabled_features(&features)
                    .push_next(&mut f12)
                    .push_next(&mut f13),
                None,
            )
        }
        .map_err(err)?;
        let of = |(family, n): (u32, u32)| (0..n).map(move |k| (family, k));
        let queues: Vec<Queue> = of((queue_family, drawing))
            .chain(beside.into_iter().flat_map(|f| of((f, computing))))
            .map(|(family, k)| Queue {
                family,
                handle: Mutex::new(unsafe { device.get_device_queue(family, k) }),
            })
            .collect();
        let push = ash::khr::push_descriptor::Device::new(&instance, &device);
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        // The kernel ABI: one push-descriptor set.
        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        for i in (1..=MAX_INPUTS).chain(BINDING_EXTRA_INPUTS..BINDING_EXTRA_INPUTS + EXTRA_INPUTS) {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_SAMPLER)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
        for b in BINDING_PARAMS..=BINDING_PARAMS + EXTRA_BUFFERS {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )
        }
        .map_err(err)?;
        let layouts = [set_layout];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None)
        }
        .map_err(err)?;
        // The draw ABI: params, vertices, texture, sampler (both stages).
        let gs = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let dtypes = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
        ];
        let draw_bindings: Vec<vk::DescriptorSetLayoutBinding> = dtypes
            .iter()
            .enumerate()
            .map(|(i, t)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(*t)
                    .descriptor_count(1)
                    .stage_flags(gs)
            })
            .collect();
        let draw_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&draw_bindings),
                None,
            )
        }
        .map_err(err)?;
        let draw_layouts = [draw_set_layout];
        let draw_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&draw_layouts),
                None,
            )
        }
        .map_err(err)?;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                None,
            )
        }
        .map_err(err)?;

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: pdev,
            debug_settings: Default::default(),
            buffer_device_address: false,
            // Blocks start small and grow: with the crate's fixed 256 MB, a
            // process asking a nearly full GPU for a tiny texture needed
            // 256 MB of it.
            allocation_sizes: gpu_allocator::AllocationSizes::new(32 << 20, 32 << 20)
                .with_max_device_memblock_size(256 << 20)
                .with_max_host_memblock_size(64 << 20),
        })
        .map_err(err)?;
        if std::env::var_os("ULTRAFAST_GPU_INFO").is_some() {
            print_memory(&name, &props, &mem_props);
        }
        let external_fd_ext = external_fd.then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        #[cfg(windows)]
        let external_win32_ext =
            external_win32.then(|| ash::khr::external_memory_win32::Device::new(&instance, &device));
        let swapchain = swapchain_ext.then(|| ash::khr::swapchain::Device::new(&instance, &device));
        // Binaries of other drivers live in other directories (and a driver
        // ignores data whose header is not its own).
        let cache_dir = pipeline_cache_dir(&props.pipeline_cache_uuid);
        let shared_dir = shared_pipeline_dir(&props.pipeline_cache_uuid);
        if let Some(dir) = &cache_dir {
            crate::kept::go_on(dir);
        }
        if std::env::var_os("ULTRAFAST_GPU_INFO").is_some() {
            eprintln!(
                "  pipeline cache: {}{}",
                cache_dir.as_ref().map_or("off".into(), |p| p.display().to_string()),
                shared_dir
                    .as_ref()
                    .map_or(String::new(), |p| format!(", shared {}", p.display()))
            );
        }
        let inner = Inner {
            _entry: entry,
            instance,
            push,
            lanes: Mutex::new(vec![0; queues.len()]),
            queues,
            drawing: drawing as usize,
            families,
            mem_props,
            pdev,
            memory_budget,
            external_fd: external_fd_ext,
            #[cfg(windows)]
            external_win32: external_win32_ext,
            surface_ext,
            swapchain,
            set_layout,
            pipeline_layout,
            draw_set_layout,
            draw_layout,
            bindings: bindings_key(&[&bindings, &draw_bindings]),
            sampler,
            oneshot: Mutex::new(new_pool(&device, queue_family)?),
            counters: Counters::default(),
            allocator: Mutex::new(ManuallyDrop::new(allocator)),
            live_bytes: Default::default(),
            peak_bytes: Default::default(),
            frame_peak: Default::default(),
            limit: std::sync::atomic::AtomicU64::new(
                std::env::var("ULTRAFAST_GPU_MEMORY_MB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .map_or(0, |mb| mb << 20),
            ),
            others: Default::default(),
            timestamp_period: props.limits.timestamp_period as f64,
            max_buffer: props.limits.max_storage_buffer_range as u64,
            queue_family,
            name,
            traits,
            cpu,
            device,
            pipelines: Arc::new(Pipelines::new(props.pipeline_cache_uuid, cache_dir, shared_dir)),
            being_made: Default::default(),
            cache_hits: Default::default(),
            cache_compiled: Default::default(),
            cache_compile_us: Default::default(),
        };
        let inner = Arc::new(inner);
        let lane = Arc::new(Lane::new(&inner, ARENA_BYTES)?);
        Ok(Self { inner, lane })
    }

    /// A handle to the same GPU that submits to its own queue (the one the
    /// fewest others submit to): for a renderer on another thread.
    pub fn fork(&self) -> Result<Device, GpuError> {
        Ok(Self {
            inner: self.inner.clone(),
            lane: Arc::new(Lane::new(&self.inner, ARENA_BYTES)?),
        })
    }

    /// Like [`Device::fork`], for small pictures: it sets little memory
    /// aside for their data (a frame with more than that asks for it).
    pub fn fork_small(&self) -> Result<Device, GpuError> {
        Ok(Self {
            inner: self.inner.clone(),
            lane: Arc::new(Lane::new(&self.inner, SMALL_ARENA_BYTES)?),
        })
    }

    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Whether the driver does the work on the CPU (llvmpipe, SwiftShader):
    /// see [`crate::cpu_device_warning`].
    pub fn is_cpu(&self) -> bool {
        self.inner.cpu
    }

    /// How the lists of this handle and its clones go from here on: for tests,
    /// since nothing they draw may show it.
    pub fn set_order(&self, order: Order) {
        *self.lane.order.lock().unwrap() = order;
    }

    /// Whether it works on commands that don't need each other at the same
    /// time.
    pub fn overlaps(&self) -> bool {
        !self.inner.cpu && *self.lane.order.lock().unwrap() != Order::InTurn
    }

    /// What large kernels can count on.
    pub fn traits(&self) -> crate::Traits {
        self.inner.traits.clone()
    }

    pub fn backend(&self) -> &'static str {
        "vulkan"
    }

    /// The most bytes of one buffer a kernel can read.
    pub fn max_buffer(&self) -> u64 {
        self.inner.max_buffer
    }

    /// Device-local memory this process uses (driver-reported with
    /// VK_EXT_memory_budget; otherwise what it allocated).
    pub fn memory_in_use(&self) -> u64 {
        self.inner.memory_state().used
    }

    /// The GPU's memory as this process sees it: its size, what this
    /// process holds and what other programs leave it.
    pub fn memory_state(&self) -> MemoryState {
        self.inner.memory_state()
    }

    /// Limits the device memory this process allocates to `bytes` (0: no
    /// limit of its own); past it allocations fail as they do on a full
    /// GPU. ULTRAFAST_GPU_MEMORY_MB sets it from the start.
    pub fn set_memory_limit(&self, bytes: u64) {
        self.inner.limit.store(bytes, Ordering::Relaxed);
    }

    /// Counts `bytes` of the memory limit as held by other programs: what a
    /// shared GPU looks like, for tests.
    pub fn pretend_others(&self, bytes: u64) {
        self.inner.others.store(bytes, Ordering::Relaxed);
    }

    /// The most device memory live at once since [`Device::reset_peak`]
    /// (textures and buffers; the driver's own share is not in it).
    pub fn memory_peak(&self) -> u64 {
        self.inner.peak_bytes.load(Ordering::Relaxed)
    }

    /// Device memory live now, counted as [`Device::memory_peak`] counts it.
    pub fn memory_live(&self) -> u64 {
        self.inner.live_bytes.load(Ordering::Relaxed)
    }

    pub fn reset_peak(&self) {
        let live = self.inner.live_bytes.load(Ordering::Relaxed);
        self.inner.peak_bytes.store(live, Ordering::Relaxed);
    }

    /// The most device memory live at once since the last call.
    pub fn take_frame_peak(&self) -> u64 {
        let live = self.inner.live_bytes.load(Ordering::Relaxed);
        self.inner.frame_peak.swap(live, Ordering::Relaxed).max(live)
    }

    /// The largest groups of live allocations by label, for debugging.
    pub fn memory_breakdown(&self, top: usize) -> String {
        let r = self.inner.allocator.lock().unwrap().generate_report();
        let mut by: std::collections::HashMap<&str, (u64, u32)> = std::collections::HashMap::new();
        for a in &r.allocations {
            let kind = if a.name.starts_with("texture") && !a.name.contains("1920x1080") {
                "texture other sizes"
            } else {
                a.name.as_str()
            };
            let e = by.entry(kind).or_default();
            e.0 += a.size;
            e.1 += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by_key(|(_, (b, _))| std::cmp::Reverse(*b));
        v.iter()
            .take(top)
            .map(|(n, (b, c))| format!("{n} x{c} = {} MiB", b >> 20))
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// (bytes in live allocations, bytes of memory blocks holding them).
    pub fn memory_allocated(&self) -> (u64, u64) {
        let r = self.inner.allocator.lock().unwrap().generate_report();
        (r.total_allocated_bytes, r.total_capacity_bytes)
    }

    /// Size of the largest device-local heap, or the memory limit.
    pub fn memory_bytes(&self) -> u64 {
        self.inner.memory_state().total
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

    /// Creates a library from a SPIR-V module (as produced by Slang).
    pub fn library(&self, spirv: &[u8]) -> Result<Library, GpuError> {
        if !spirv.len().is_multiple_of(4) {
            return Err(GpuError::ShaderCompile("SPIR-V size is not a multiple of 4".into()));
        }
        let words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let module = unsafe {
            self.inner
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| GpuError::ShaderCompile(e.to_string()))?;
        Ok(Library {
            inner: Arc::new(LibInner {
                module,
                hash: hash128(&[spirv]),
                local_sizes: spirv_local_sizes(&words),
                device: self.inner.clone(),
            }),
        })
    }

    pub fn create_texture(&self, desc: TextureDesc) -> Result<Texture, GpuError> {
        self.or_reclaim(|| self.try_create_texture(desc))
    }

    /// `make`, and once more if it ran out of memory: finished frames may
    /// still hold what they used (until their ring slots come round again),
    /// and it is let go first.
    fn or_reclaim<T>(&self, make: impl Fn() -> Result<T, GpuError>) -> Result<T, GpuError> {
        match make() {
            Err(e) if e.is_out_of_memory() => {
                self.reclaim();
                make()
            }
            made => made,
        }
    }

    /// Waits for this handle's frames in flight and lets go of the
    /// resources they kept alive. Frames normally release them only when
    /// their ring slot is reused; under memory pressure that delay is
    /// several frames' worth of replaced textures.
    pub fn reclaim(&self) {
        // Textures let go of before any list used them: only their own
        // setup holds them.
        {
            let mut pending = self.lane.pending.lock().unwrap();
            let mut held: std::collections::HashMap<*const TexInner, usize> = Default::default();
            for p in pending.iter() {
                *held.entry(Arc::as_ptr(p.texture())).or_default() += 1;
            }
            pending.retain(|p| Arc::strong_count(p.texture()) > held[&Arc::as_ptr(p.texture())]);
        }
        let mut ring = self.lane.ring.lock().unwrap();
        let d = &self.inner.device;
        for s in ring.1.iter_mut().filter(|s| !s.recording) {
            unsafe {
                let _ = d.wait_for_fences(&[s.fence], true, u64::MAX);
            }
            s.retained.clear();
        }
    }

    fn try_create_texture(&self, desc: TextureDesc) -> Result<Texture, GpuError> {
        let d = &self.inner.device;
        unsafe {
            let image = d
                .create_image(
                    &self.inner.image_for_all(
                        vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .format(vk_format(desc.format))
                            .extent(vk::Extent3D {
                                width: desc.width.max(1),
                                height: desc.height.max(1),
                                depth: 1,
                            })
                            .mip_levels(1)
                            .array_layers(1)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(
                                vk::ImageUsageFlags::STORAGE
                                    | vk::ImageUsageFlags::SAMPLED
                                    | vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST
                                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                            )
                            .initial_layout(vk::ImageLayout::UNDEFINED),
                    ),
                    None,
                )
                .map_err(|e| vk_err(&self.inner, "texture", e))?;
            let req = d.get_image_memory_requirements(image);
            let label = format!("texture {}x{} {:?}", desc.width, desc.height, desc.format);
            let alloc = match self
                .inner
                .alloc(&label, req, MemoryLocation::GpuOnly, Dedicated::Image(image))
            {
                Ok(a) => a,
                Err(e) => {
                    d.destroy_image(image, None);
                    return Err(e);
                }
            };
            d.bind_image_memory(image, alloc.memory(), alloc.offset())
                .map_err(err)?;
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk_format(desc.format))
                        .subresource_range(color_range()),
                    None,
                )
                .map_err(err)?;
            Counters::add(&self.inner.counters.textures_created, 1);
            let inner = Arc::new(TexInner {
                image,
                view,
                alloc: Some(alloc),
                desc,
                device: self.inner.clone(),
                swapchain: false,
                untouched: Untouched::new(true),
                stands_in: AtomicBool::new(false),
            });
            // Images stay in GENERAL for their whole life; the transition is
            // recorded ahead of this lane's next command.
            self.lane.pending.lock().unwrap().push(Pending::Init(inner.clone()));
            Ok(Texture { inner })
        }
    }

    /// Creates a GPU texture filled with `bytes` (tightly packed rows).
    /// Counted as an upload.
    /// The copy is recorded at the front of this lane's next command list
    /// (no wait here).
    /// Like [`upload_texture`](Self::upload_texture) from bytes already in
    /// a host-visible buffer (filled through [`Buffer::mapped`] by a decoder
    /// thread): no copy on this thread, the GPU reads the buffer. The
    /// buffer must hold the texture's rows tightly packed.
    pub fn upload_texture_from(&self, desc: TextureDesc, buffer: &Buffer) -> Result<Texture, GpuError> {
        let tex = self.create_texture(desc)?;
        tex.filled();
        self.lane
            .pending
            .lock()
            .unwrap()
            .push(Pending::Upload(tex.inner.clone(), buffer.inner.clone()));
        let bytes = desc.width as u64 * desc.height as u64 * desc.format.bytes_per_pixel() as u64;
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, bytes);
        Ok(tex)
    }

    pub fn upload_texture(&self, desc: TextureDesc, bytes: &[u8]) -> Result<Texture, GpuError> {
        let tex = self.create_texture(desc)?;
        tex.filled();
        let staging = self.or_reclaim(|| self.inner.host_buffer(bytes.len(), vk::BufferUsageFlags::TRANSFER_SRC))?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr, bytes.len()) };
        let staging = Arc::new(BufInner {
            raw: staging,
            device: self.inner.clone(),
        });
        self.lane
            .pending
            .lock()
            .unwrap()
            .push(Pending::Upload(tex.inner.clone(), staging));
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, bytes.len() as u64);
        Ok(tex)
    }

    pub fn create_buffer(&self, len: usize, init: Option<&[u8]>) -> Result<Buffer, GpuError> {
        let raw = self.or_reclaim(|| {
            self.inner.host_buffer(
                len,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDEX_BUFFER,
            )
        })?;
        if let Some(data) = init {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), raw.ptr, data.len().min(raw.len)) };
            Counters::add(&self.inner.counters.uploads, 1);
            Counters::add(&self.inner.counters.upload_bytes, data.len() as u64);
        }
        Ok(Buffer {
            inner: Arc::new(BufInner {
                raw,
                device: self.inner.clone(),
            }),
        })
    }

    /// Pipelines created so far: (loaded from stored binaries, compiled by
    /// the driver, seconds spent compiling).
    pub fn pipeline_stats(&self) -> (u64, u64, f64) {
        let i = &self.inner;
        (
            i.cache_hits.load(Ordering::Relaxed),
            i.cache_compiled.load(Ordering::Relaxed),
            i.cache_compile_us.load(Ordering::Relaxed) as f64 / 1e6,
        )
    }

    /// The device's UUID (matches CUDA's `cuDeviceGetUuid` for the same GPU).
    pub fn uuid(&self) -> [u8; 16] {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties2(self.inner.pdev, &mut props)
        };
        id.device_uuid
    }

    /// A device-local storage buffer whose memory is exported for CUDA to
    /// import, so NVENC can read what kernels write without a copy: as an
    /// opaque file descriptor (VK_KHR_external_memory_fd; the importer takes
    /// ownership), or on Windows an opaque NT handle
    /// (VK_KHR_external_memory_win32; the importer must close it). Returns
    /// the buffer, the descriptor or handle, and the size of the memory
    /// behind it.
    pub fn create_exported_buffer(&self, len: usize) -> Result<(Buffer, ExportedMemory, u64), GpuError> {
        #[cfg(not(windows))]
        let (ext, handle) = (
            self.inner
                .external_fd
                .as_ref()
                .ok_or_else(|| err("VK_KHR_external_memory_fd is not supported"))?,
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        );
        #[cfg(windows)]
        let (ext, handle) = (
            self.inner
                .external_win32
                .as_ref()
                .ok_or_else(|| err("VK_KHR_external_memory_win32 is not supported"))?,
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32,
        );
        let d = &self.inner.device;
        unsafe {
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let buffer = d
                .create_buffer(
                    &self.inner.for_all(
                        vk::BufferCreateInfo::default()
                            .size(len as u64)
                            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
                            .push_next(&mut ext_info),
                    ),
                    None,
                )
                .map_err(err)?;
            let req = d.get_buffer_memory_requirements(buffer);
            let ty = self
                .inner
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty)
                    .push_next(&mut export)
                    .push_next(&mut dedicated),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(vk_err(&self.inner, "encoder buffer", e));
                }
            };
            self.inner.count_live(req.size);
            d.bind_buffer_memory(buffer, memory, 0).map_err(err)?;
            #[cfg(not(windows))]
            let fd = ext
                .get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(handle))
                .map_err(err)?;
            #[cfg(windows)]
            let fd = ext
                .get_memory_win32_handle(
                    &vk::MemoryGetWin32HandleInfoKHR::default()
                        .memory(memory)
                        .handle_type(handle),
                )
                .map_err(err)?;
            let buf = Buffer {
                inner: Arc::new(BufInner {
                    raw: RawBuffer {
                        buffer,
                        alloc: None,
                        own: memory,
                        own_bytes: req.size,
                        ptr: std::ptr::null_mut(),
                        len,
                        untouched: Untouched::new(true),
                    },
                    device: self.inner.clone(),
                }),
            };
            Ok((buf, fd, req.size))
        }
    }

    /// A buffer only the GPU reads and writes (accumulators, simulation
    /// state): device-local, never mapped. `read_buffer` / `write_buffer`
    /// must not be used on it.
    pub fn create_private_buffer(&self, len: usize) -> Result<Buffer, GpuError> {
        let raw = self.or_reclaim(|| {
            self.inner.buffer_at(
                len,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
                MemoryLocation::GpuOnly,
                "private buffer",
            )
        })?;
        Ok(Buffer {
            inner: Arc::new(BufInner {
                raw,
                device: self.inner.clone(),
            }),
        })
    }

    /// Copies the first `len` bytes of a buffer to the CPU (the GPU must be
    /// done writing it). Counted as a readback.
    pub fn read_buffer(&self, buf: &Buffer, len: usize) -> Vec<u8> {
        let len = len.min(buf.len());
        let mut out = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(buf.inner.raw.ptr, out.as_mut_ptr(), len) };
        Counters::add(&self.inner.counters.readbacks, 1);
        Counters::add(&self.inner.counters.readback_bytes, len as u64);
        out
    }

    pub fn write_buffer(&self, buf: &Buffer, data: &[u8]) {
        assert!(data.len() <= buf.len(), "write past end of buffer");
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.inner.raw.ptr, data.len()) };
        Counters::add(&self.inner.counters.uploads, 1);
        Counters::add(&self.inner.counters.upload_bytes, data.len() as u64);
    }

    /// Starts recording a frame. Blocks only if the frame that last used this
    /// ring slot is still executing. Threads recording at once each get a
    /// slot of their own (the ring grows when more record than it has).
    pub fn begin(&self) -> Result<CommandList, GpuError> {
        let (slot, cb, arena, queries) = {
            let mut ring = self.lane.ring.lock().unwrap();
            let n = ring.1.len();
            let free = (0..n).map(|k| (ring.0 + k) % n).find(|&i| !ring.1[i].recording);
            let idx = match free {
                Some(i) => i,
                None => {
                    let family = self.inner.queues[self.lane.queue].family;
                    let arena = ring.1.first().map_or(ARENA_BYTES, |s| s.arena.len);
                    ring.1.push(self.inner.new_slot(family, arena)?);
                    n
                }
            };
            ring.0 = (idx + 1) % ring.1.len();
            let s = &mut ring.1[idx];
            let d = &self.inner.device;
            unsafe {
                d.wait_for_fences(&[s.fence], true, u64::MAX)
                    .map_err(|e| vk_err(&self.inner, "waiting for a frame", e))?;
                s.retained.clear();
                d.reset_command_pool(s.pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| vk_err(&self.inner, "command pool", e))?;
                if let Some(a) = &s.away {
                    d.reset_command_pool(a.pool, vk::CommandPoolResetFlags::empty())
                        .map_err(|e| vk_err(&self.inner, "command pool", e))?;
                }
                d.begin_command_buffer(
                    s.cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| vk_err(&self.inner, "command buffer", e))?;
                d.cmd_reset_query_pool(s.cb, s.queries, 0, 2);
                d.cmd_write_timestamp(s.cb, vk::PipelineStageFlags::TOP_OF_PIPE, s.queries, 0);
                // Orders this frame after everything submitted before it
                // (barriers inside a list only track that list's commands).
                self.inner.full_barrier(s.cb);
            }
            s.recording = true;
            s.generation += 1;
            s.pending = false;
            (idx, s.cb, (s.arena.ptr, s.arena.buffer, s.arena.len), s.queries)
        };
        Ok(CommandList {
            device: self.clone(),
            slot,
            failed: None,
            cb,
            fresh: 0,
            arena_ptr: arena.0,
            arena_buf: arena.1,
            arena_len: arena.2,
            arena_used: 0,
            overflow: None,
            steps: Default::default(),
            queued: Vec::new(),
            images: Vec::new(),
            buffers: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
            busy: false,
            order: *self.lane.order.lock().unwrap(),
            queries,
            commands: 0,
            more: 0,
            handed: 0,
            pieces: 0,
            ahead: false,
            drawn: 0,
            turn: None,
            away: None,
            handing: std::time::Duration::ZERO,
            submitted: false,
            retained: Vec::new(),
            #[cfg(windows)]
            presents: Vec::new(),
            #[cfg(windows)]
            ready: Default::default(),
        })
    }

    /// Copies a CPU-readable texture to CPU memory, tightly packed. Counted
    /// as a readback.
    pub fn readback(&self, tex: &Texture) -> Result<Vec<u8>, GpuError> {
        let desc = tex.inner.desc;
        let len = desc.width as usize * desc.height as usize * desc.format.bytes_per_pixel();
        let mut staging = self.or_reclaim(|| {
            self.inner.buffer_at(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuToCpu,
                "readback",
            )
        })?;
        let d = &self.inner.device;
        // (No list may use what is got ready here before it is.)
        let mut pending = Some(self.lane.pending.lock().unwrap()).filter(|p| !p.is_empty());
        let copied = self.inner.oneshot(|cb| unsafe {
            if let Some(pending) = &pending {
                self.lane.set_up(cb, pending);
            }
            self.inner.full_barrier(cb);
            let region = [buffer_image_region(desc.width, desc.height)];
            d.cmd_copy_image_to_buffer(cb, tex.inner.image, vk::ImageLayout::GENERAL, staging.buffer, &region);
            self.inner.full_barrier(cb);
        });
        let mut out = vec![0u8; len];
        if copied.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(staging.ptr, out.as_mut_ptr(), len) };
        }
        self.inner.destroy_buffer(&mut staging);
        copied?;
        if let Some(pending) = &mut pending {
            pending.clear();
        }
        drop(pending);
        Counters::add(&self.inner.counters.readbacks, 1);
        Counters::add(&self.inner.counters.readback_bytes, len as u64);
        Ok(out)
    }
}

/// Prints the device's memory heaps and types (`ULTRAFAST_GPU_INFO=1`).
fn print_memory(name: &str, props: &vk::PhysicalDeviceProperties, mem: &vk::PhysicalDeviceMemoryProperties) {
    eprintln!(
        "gpu: {name}, Vulkan {}.{}.{}, max allocations {}",
        vk::api_version_major(props.api_version),
        vk::api_version_minor(props.api_version),
        vk::api_version_patch(props.api_version),
        props.limits.max_memory_allocation_count
    );
    for i in 0..mem.memory_heap_count as usize {
        let h = mem.memory_heaps[i];
        eprintln!("  heap {i}: {} MiB {:?}", h.size >> 20, h.flags);
    }
    for i in 0..mem.memory_type_count as usize {
        let t = mem.memory_types[i];
        eprintln!("  type {i}: heap {} {:?}", t.heap_index, t.property_flags);
    }
}

/// Loads the Vulkan loader: `ULTRAFAST_VULKAN_LIB`, the system default, then
/// Homebrew locations on macOS (MoltenVK).
fn load_entry() -> Result<ash::Entry, GpuError> {
    if let Some(p) = std::env::var_os("ULTRAFAST_VULKAN_LIB") {
        return unsafe { ash::Entry::load_from(p) }
            .map_err(|e| GpuError::Execution(format!("cannot load Vulkan: {e}")));
    }
    let first = unsafe { ash::Entry::load() };
    if let Ok(e) = first {
        return Ok(e);
    }
    for p in [
        "/opt/homebrew/lib/libvulkan.dylib",
        "/usr/local/lib/libvulkan.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
    ] {
        if let Ok(e) = unsafe { ash::Entry::load_from(p) } {
            return Ok(e);
        }
    }
    Err(GpuError::Execution(format!(
        "cannot load Vulkan: {}",
        first.err().map(|e| e.to_string()).unwrap_or_default()
    )))
}

/// A graphics pipeline for 3D passes (see the Metal backend for the ABI).
#[derive(Clone)]
pub struct DrawPipeline {
    inner: Arc<KernelInner>,
    pub samples: u32,
}

pub struct DrawTarget<'a> {
    pub resolve: &'a Texture,
    pub color: Option<&'a Texture>,
    pub depth: Option<&'a Texture>,
    pub clear: [f32; 4],
}

pub struct Draw<'a> {
    pub pipeline: &'a DrawPipeline,
    pub params: &'a [f32],
    pub vertices: BufferBinding<'a>,
    pub indices: &'a Buffer,
    pub index_count: u32,
    pub texture: &'a Texture,
    /// Bound at binding 4 (shadow maps); pass any texture when unused.
    pub texture2: &'a Texture,
    /// Bound at binding 5 (environment maps); pass any texture when unused.
    pub texture3: &'a Texture,
    /// Bound at binding 6 (prefiltered environment); any texture when unused.
    pub texture4: &'a Texture,
}

fn samples_flag(n: u32) -> vk::SampleCountFlags {
    match n {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        _ => vk::SampleCountFlags::TYPE_1,
    }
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
        let inner = &self.inner;
        let vname = CString::new(vertex).unwrap();
        let fname = CString::new(fragment).unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(library.inner.module)
                .name(&vname),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(library.inner.module)
                .name(&fname),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples_flag(samples));
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth)
            .depth_write_enable(depth)
            .depth_compare_op(vk::CompareOp::LESS);
        let blend_kind = blend;
        // Premultiplied blending: src + dst * (1 - src.a), or additive.
        let dst = if blend == crate::Blend::Add {
            vk::BlendFactor::ONE
        } else {
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        };
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(blend != crate::Blend::Opaque)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(dst)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            // Additive light adds color but composites alpha as over.
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let formats = [vk_format(color)];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(if depth {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::UNDEFINED
            });
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dynamic)
            .layout(inner.draw_layout)
            .push_next(&mut rendering)];
        let key = hash128(&[
            &inner.bindings.to_le_bytes(),
            &library.inner.hash.to_le_bytes(),
            vertex.as_bytes(),
            fragment.as_bytes(),
            &[samples as u8, depth as u8, blend_kind as u8, color as u8],
        ]);
        let pipeline = cached_pipeline(inner, key, |cache| {
            unsafe { inner.device.create_graphics_pipelines(cache, &info, None) }
                .map(|p| p[0])
                .map_err(|(_, e)| e)
        })
        .map_err(|e| GpuError::Pipeline(vertex.to_string(), e.to_string()))?;
        Ok(DrawPipeline {
            inner: Arc::new(KernelInner {
                pipeline,
                local: [1, 1, 1],
                name: vertex.to_string(),
                device: inner.clone(),
            }),
            samples,
        })
    }

    /// A render attachment: multisampled color, or depth.
    pub fn create_attachment(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
        samples: u32,
    ) -> Result<Texture, GpuError> {
        self.or_reclaim(|| self.try_create_attachment(width, height, format, samples))
    }

    fn try_create_attachment(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
        samples: u32,
    ) -> Result<Texture, GpuError> {
        let depth = format == PixelFormat::Depth32Float;
        let aspect = if depth {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let usage = if depth {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        } | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        let d = &self.inner.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(1)
            .layer_count(1);
        unsafe {
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk_format(format))
                        .extent(vk::Extent3D {
                            width: width.max(1),
                            height: height.max(1),
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(samples_flag(samples))
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
                .map_err(|e| vk_err(&self.inner, "attachment", e))?;
            let req = d.get_image_memory_requirements(image);
            let label = format!("attachment {width}x{height} {format:?} x{samples}");
            let alloc = match self
                .inner
                .alloc(&label, req, MemoryLocation::GpuOnly, Dedicated::Image(image))
            {
                Ok(a) => a,
                Err(e) => {
                    d.destroy_image(image, None);
                    return Err(e);
                }
            };
            d.bind_image_memory(image, alloc.memory(), alloc.offset())
                .map_err(err)?;
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk_format(format))
                        .subresource_range(range),
                    None,
                )
                .map_err(err)?;
            self.inner.oneshot(|cb| {
                let barrier = [vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barrier,
                );
            })?;
            Counters::add(&self.inner.counters.textures_created, 1);
            let desc = TextureDesc {
                width,
                height,
                format,
                cpu_readable: false,
            };
            Ok(Texture {
                inner: Arc::new(TexInner {
                    image,
                    view,
                    alloc: Some(alloc),
                    desc,
                    device: self.inner.clone(),
                    swapchain: false,
                    untouched: Untouched::new(true),
                    stands_in: AtomicBool::new(false),
                }),
            })
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

fn buffer_image_region(w: u32, h: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
}

/// Workgroup sizes of every entry point in a SPIR-V module.
fn spirv_local_sizes(words: &[u32]) -> Vec<(String, [u32; 3])> {
    let mut names: Vec<(u32, String)> = Vec::new();
    let mut sizes: Vec<(u32, [u32; 3])> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let ins = &words[i..i + wc];
        match op {
            // OpEntryPoint: model, id, name...
            15 if wc > 3 => {
                let bytes: Vec<u8> = ins[3..].iter().flat_map(|w| w.to_le_bytes()).collect();
                let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                names.push((ins[2], String::from_utf8_lossy(&bytes[..end]).into_owned()));
            }
            // OpExecutionMode id LocalSize(17) x y z
            16 if wc >= 6 && ins[2] == 17 => sizes.push((ins[1], [ins[3], ins[4], ins[5]])),
            _ => {}
        }
        i += wc;
    }
    names
        .into_iter()
        .map(|(id, n)| {
            let s = sizes.iter().find(|s| s.0 == id).map(|s| s.1).unwrap_or([1, 1, 1]);
            (n, s)
        })
        .collect()
}

impl Library {
    pub fn kernel(&self, name: &str) -> Result<Kernel, GpuError> {
        crate::host::may_go_on()?;
        // Slang names a module's only entry point `main` in SPIR-V.
        let sizes = &self.inner.local_sizes;
        let (spv_name, local) = sizes
            .iter()
            .find(|(n, _)| n == name)
            .or_else(|| (sizes.len() == 1).then(|| &sizes[0]))
            .map(|(n, s)| (n.clone(), *s))
            .ok_or_else(|| GpuError::NoSuchKernel(name.to_string()))?;
        let cname = CString::new(spv_name).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.inner.module)
            .name(&cname);
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.inner.device.pipeline_layout)];
        let dev = &self.inner.device;
        let key = hash128(&[
            &dev.bindings.to_le_bytes(),
            &self.inner.hash.to_le_bytes(),
            cname.as_bytes(),
        ]);
        let pipeline = cached_pipeline(dev, key, |cache| {
            unsafe { dev.device.create_compute_pipelines(cache, &info, None) }
                .map(|p| p[0])
                .map_err(|(_, e)| e)
        })
        .map_err(|e| GpuError::Pipeline(name.to_string(), e.to_string()))?;
        Ok(Kernel {
            inner: Arc::new(KernelInner {
                pipeline,
                local,
                name: name.to_string(),
                device: self.inner.device.clone(),
            }),
        })
    }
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
    /// The buffer, and where it starts and how long it is there.
    fn of(&self) -> Option<(&Buffer, u64, u64)> {
        match self {
            BufferBinding::Buffer(b) | BufferBinding::New(b) => Some((b, 0, vk::WHOLE_SIZE)),
            BufferBinding::From(b, at) | BufferBinding::Read(b, at) => Some((b, *at as u64, vk::WHOLE_SIZE)),
            BufferBinding::Part(b, at, len) => Some((b, *at as u64, *len as u64)),
            BufferBinding::Data(_) => None,
        }
    }
}

/// Extra bindings for kernels that need more than textures and params.
#[derive(Default)]
pub struct Bindings<'a> {
    pub buffers: &'a [BufferBinding<'a>],
    /// Overrides the dispatch grid in threads (default: output texture size).
    pub grid: Option<(u32, u32)>,
    /// Ignored on Vulkan: the workgroup size is fixed by the shader.
    pub threadgroup: Option<(u32, u32)>,
    /// Textures it reads besides its inputs (two at most).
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

/// A turn two queues take: a timeline, and how far it has to be.
#[derive(Clone, Copy)]
struct Turn {
    of: vk::Semaphore,
    at: u64,
}

/// Records one frame's commands. A long frame's are handed to the GPU in
/// pieces as they are recorded ([`PIECE`]).
pub struct CommandList {
    device: Device,
    slot: usize,
    cb: vk::CommandBuffer,
    /// What the commands the driver hasn't worked off draw in for the first
    /// time, in bytes.
    fresh: u64,
    arena_ptr: *mut u8,
    arena_buf: vk::Buffer,
    arena_len: usize,
    arena_used: usize,
    /// Where per-frame data goes once the arena is full (a frame drawing
    /// a lot of geometry): a buffer of its own, kept until the frame is done.
    overflow: Option<(Arc<BufInner>, usize)>,
    /// Which commands wait for which, and those that aren't recorded yet.
    steps: Steps,
    queued: Vec<Queued>,
    /// What the pictures and buffers of those are bound as.
    images: Vec<vk::DescriptorImageInfo>,
    buffers: Vec<vk::DescriptorBufferInfo>,
    /// What the next one reads and writes.
    reads: Vec<Use>,
    writes: Vec<Use>,
    /// Something was recorded since the last barrier.
    busy: bool,
    order: Order,
    queries: vk::QueryPool,
    /// Commands recorded since the GPU was last handed some, how many command
    /// buffers it took besides its first, how many pieces the GPU was handed,
    /// how many of them had their time taken, and whether what got new
    /// textures ready had.
    commands: usize,
    more: usize,
    handed: usize,
    pieces: u32,
    ahead: bool,
    /// How often it drew on another queue than its own, and what the next
    /// piece it hands to its own waits for.
    drawn: usize,
    turn: Option<Turn>,
    /// It is drawing there, and what it goes on with after that.
    away: Option<Leave>,
    /// The time handing those pieces took: the driver holds a piece there
    /// while the GPU is far behind.
    handing: std::time::Duration,
    submitted: bool,
    /// What recording ran into (no room for a frame's data): the list is
    /// not executed (what is left of it, when the GPU was handed pieces),
    /// and waiting for it gives this.
    failed: Option<GpuError>,
    retained: Vec<Retained>,
    /// Window images to show once this list is submitted.
    #[cfg(windows)]
    presents: Vec<surface::PresentReq>,
    /// Window images already made writable in this list.
    #[cfg(windows)]
    ready: std::collections::HashSet<u64>,
}

/// A command that isn't recorded yet: others may run before it.
struct Queued {
    step: u32,
    /// What it draws in for the first time, in bytes.
    fresh: u64,
    what: What,
}

/// (Where its pictures and buffers are in the list's: `images` and `buffers`
/// from there on.)
enum What {
    Dispatch {
        pipeline: vk::Pipeline,
        images: usize,
        /// How many pictures it reads: its inputs, and the others.
        inputs: u32,
        more: u32,
        /// Its params, and so many buffers.
        buffers: usize,
        extra: u32,
        groups: Groups,
    },
    Clear {
        buffer: vk::Buffer,
        at: u64,
        len: u64,
    },
    Copy {
        from: vk::Image,
        to: vk::Image,
        size: [u32; 2],
    },
    Pass {
        resolve: vk::ImageView,
        color: Option<vk::ImageView>,
        depth: Option<vk::ImageView>,
        clear: [f32; 4],
        size: [u32; 2],
        draws: Vec<Drawn>,
    },
}

/// How many threadgroups run: so many, or what a buffer says from a byte on.
enum Groups {
    Of(u32, u32),
    Counted(vk::Buffer, u64),
}

/// A draw of a pass: its four pictures, and its params and vertices.
struct Drawn {
    pipeline: vk::Pipeline,
    images: usize,
    buffers: usize,
    indices: vk::Buffer,
    count: u32,
}

/// For a command buffer that is submitted once.
fn once() -> vk::CommandBufferBeginInfo<'static> {
    vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
}

/// What a list that draws on another queue goes on with.
struct Leave {
    /// The turn what is drawn takes, and the one after it.
    there: Turn,
    back: Turn,
    next: vk::CommandBuffer,
    timed: bool,
}

/// Hands command buffers to a queue: they wait for turn `after`, those that
/// wait for turn `then` go on when they are done, and `signals` are set.
unsafe fn submit(
    d: &ash::Device,
    on: &Queue,
    cbs: &[vk::CommandBuffer],
    after: Option<Turn>,
    then: Option<Turn>,
    signals: &[vk::Semaphore],
    fence: vk::Fence,
) -> ash::prelude::VkResult<()> {
    let waits: Vec<vk::Semaphore> = after.iter().map(|t| t.of).collect();
    let waits_at: Vec<u64> = after.iter().map(|t| t.at).collect();
    let all: Vec<vk::Semaphore> = then.iter().map(|t| t.of).chain(signals.iter().copied()).collect();
    // (Those of a window are not counted: their numbers aren't looked at.)
    let all_at: Vec<u64> = then.iter().map(|t| t.at).chain(signals.iter().map(|_| 0)).collect();
    let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
    let mut turns = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&waits_at)
        .signal_semaphore_values(&all_at);
    let mut info = vk::SubmitInfo::default()
        .command_buffers(cbs)
        .wait_semaphores(&waits)
        .wait_dst_stage_mask(&stages[..waits.len()])
        .signal_semaphores(&all);
    if after.is_some() || then.is_some() {
        info = info.push_next(&mut turns);
    }
    let q = on.handle.lock().unwrap();
    unsafe { d.queue_submit(*q, &[info], fence) }
}

fn bound((buffer, at, len): (vk::Buffer, u64, u64)) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default().buffer(buffer).offset(at).range(len)
}

/// Which of `all` it is, added if it is a new one.
fn number_of(one: vk::Pipeline, all: &mut Vec<vk::Pipeline>) -> usize {
    all.iter().position(|p| *p == one).unwrap_or_else(|| {
        all.push(one);
        all.len() - 1
    })
}

/// A write of one descriptor.
fn put<'a>(binding: u32, kind: vk::DescriptorType) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_binding(binding)
        .descriptor_type(kind)
}

impl Inner {
    /// Records a command that waited.
    unsafe fn record(
        &self,
        cb: vk::CommandBuffer,
        what: &What,
        all_images: &[vk::DescriptorImageInfo],
        all_buffers: &[vk::DescriptorBufferInfo],
    ) {
        use std::slice::from_ref;
        let d = &self.device;
        let sampler = vk::DescriptorImageInfo::default().sampler(self.sampler);
        let read = |binding: u32, i: usize| {
            let kind = vk::DescriptorType::SAMPLED_IMAGE;
            put(binding, kind).image_info(from_ref(&all_images[i]))
        };
        let buffer = |binding: u32, i: usize| {
            let kind = vk::DescriptorType::STORAGE_BUFFER;
            put(binding, kind).buffer_info(from_ref(&all_buffers[i]))
        };
        let sampled = |binding: u32| put(binding, vk::DescriptorType::SAMPLER).image_info(from_ref(&sampler));
        match what {
            What::Dispatch {
                pipeline,
                images,
                inputs,
                more,
                buffers,
                extra,
                groups,
            } => {
                let mut writes = Vec::with_capacity(4 + (inputs + more + extra) as usize);
                let out = put(0, vk::DescriptorType::STORAGE_IMAGE);
                writes.push(out.image_info(from_ref(&all_images[*images])));
                for k in 0..*inputs {
                    writes.push(read(1 + k, images + 1 + k as usize));
                }
                for k in 0..*more {
                    writes.push(read(BINDING_EXTRA_INPUTS + k, images + 1 + (inputs + k) as usize));
                }
                writes.push(sampled(BINDING_SAMPLER));
                for k in 0..=*extra {
                    writes.push(buffer(BINDING_PARAMS + k, buffers + k as usize));
                }
                let point = vk::PipelineBindPoint::COMPUTE;
                unsafe {
                    d.cmd_bind_pipeline(cb, point, *pipeline);
                    self.push
                        .cmd_push_descriptor_set(cb, point, self.pipeline_layout, 0, &writes);
                    match *groups {
                        Groups::Of(x, y) => d.cmd_dispatch(cb, x, y, 1),
                        Groups::Counted(buffer, at) => d.cmd_dispatch_indirect(cb, buffer, at),
                    }
                }
            }
            What::Clear { buffer, at, len } => unsafe { d.cmd_fill_buffer(cb, *buffer, *at, *len, 0) },
            What::Copy { from, to, size } => {
                let layers = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);
                let region = [vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D {
                        width: size[0],
                        height: size[1],
                        depth: 1,
                    })];
                let layout = vk::ImageLayout::GENERAL;
                unsafe { d.cmd_copy_image(cb, *from, layout, *to, layout, &region) };
            }
            What::Pass {
                resolve,
                color,
                depth,
                clear,
                size: [w, h],
                draws,
            } => {
                let clear = vk::ClearValue {
                    color: vk::ClearColorValue { float32: *clear },
                };
                let drawn = vk::RenderingAttachmentInfo::default()
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear);
                let colors = [match color {
                    Some(msaa) => drawn
                        .image_view(*msaa)
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(*resolve)
                        .resolve_image_layout(vk::ImageLayout::GENERAL),
                    None => drawn.image_view(*resolve),
                }];
                let deep = vk::RenderingAttachmentInfo::default()
                    .image_view(depth.unwrap_or(vk::ImageView::null()))
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                    });
                let area = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: *w, height: *h },
                };
                let mut info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&colors);
                if depth.is_some() {
                    info = info.depth_attachment(&deep);
                }
                unsafe {
                    d.cmd_begin_rendering(cb, &info);
                    // Negative height flips y so clip space matches Metal (y up).
                    let vp = vk::Viewport {
                        x: 0.0,
                        y: *h as f32,
                        width: *w as f32,
                        height: -(*h as f32),
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    d.cmd_set_viewport(cb, 0, &[vp]);
                    d.cmd_set_scissor(cb, 0, &[area]);
                    let point = vk::PipelineBindPoint::GRAPHICS;
                    for draw in draws {
                        let writes = [
                            buffer(0, draw.buffers),
                            buffer(1, draw.buffers + 1),
                            read(2, draw.images),
                            sampled(3),
                            read(4, draw.images + 1),
                            read(5, draw.images + 2),
                            read(6, draw.images + 3),
                        ];
                        d.cmd_bind_pipeline(cb, point, draw.pipeline);
                        self.push
                            .cmd_push_descriptor_set(cb, point, self.draw_layout, 0, &writes);
                        d.cmd_bind_index_buffer(cb, draw.indices, 0, vk::IndexType::UINT32);
                        d.cmd_draw_indexed(cb, draw.count, 1, 0, 0, 0);
                    }
                    d.cmd_end_rendering(cb);
                }
            }
        }
    }
}

impl CommandList {
    /// Looks whether there is room for what the next command draws in for the
    /// first time, and whether to go on.
    fn look(&mut self, fresh: u64) {
        crate::host::look(fresh);
        if let Err(e) = crate::host::may_go_on() {
            self.failed.get_or_insert(e);
        }
    }

    /// How much of it nothing was drawn in so far, on a driver that runs on
    /// the CPU and takes the memory only now.
    fn first_drawn_in(&self, bytes: u64, untouched: &Untouched) -> u64 {
        match self.device.inner.cpu && untouched.touch() {
            true => bytes,
            false => 0,
        }
    }

    fn fresh_texture(&self, t: &Texture) -> u64 {
        self.first_drawn_in(t.inner.bytes(), &t.inner.untouched)
    }

    fn fresh_buffer(&self, b: &Buffer) -> u64 {
        self.first_drawn_in(b.inner.raw.len as u64, &b.inner.raw.untouched)
    }

    /// Counts a command about to be recorded, which draws in `fresh` bytes
    /// for the first time, and hands the GPU those before it when they are
    /// many. (What comes after waits for them where it needs to: a barrier
    /// reaches back over all that was submitted.) A driver on the CPU works
    /// them off first, and is asked whether to go on, when what is drawn may
    /// be told to stop, or when what they draw in comes to so much that the
    /// memory must be looked at first ([`crate::host::look_every`]).
    fn count(&mut self, fresh: u64) {
        self.commands += 1;
        let cpu = self.device.inner.cpu;
        let minded = cpu && crate::host::minded();
        let most = match (cpu, minded) {
            (_, true) => MINDED_PIECE,
            (true, false) => CPU_PIECE,
            (false, false) => PIECE,
        };
        let timed = self.pieces + 1 < MAX_PIECES;
        let much = self.fresh.saturating_add(fresh) > crate::host::piece();
        // (Only what is before it can be worked off first.)
        let heavy = much && self.fresh > 0;
        let long = self.commands > most && (timed || minded);
        if !(long || heavy) || self.failed.is_some() {
            self.fresh += fresh;
            if much {
                self.look(fresh);
            }
            return;
        }
        let wait = minded || heavy;
        if self.hand_over(wait) {
            if wait {
                // (What they drew in is taken now.)
                self.fresh = 0;
            }
            if wait || much {
                self.look(fresh);
            }
        }
        self.fresh += fresh;
    }

    /// Hands the GPU what was recorded so far, and goes on. `wait`: only once
    /// it is done.
    fn hand_over(&mut self, wait: bool) -> bool {
        self.commands = 0;
        let timed = self.pieces + 1 < MAX_PIECES;
        let inner = self.device.inner.clone();
        let d = &inner.device;
        // Without memory for another command buffer this one goes on.
        let Ok(next) = self.next_piece() else {
            return false;
        };
        let handing = std::time::Instant::now();
        let handed = unsafe {
            if timed {
                self.time_between(next);
            }
            match wait {
                false => self.hand(None, &[], vk::Fence::null()),
                true => {
                    let fence = self.device.lane.ring.lock().unwrap().1[self.slot].fence;
                    d.reset_fences(&[fence])
                        .and_then(|()| self.hand(None, &[], fence))
                        .and_then(|()| d.wait_for_fences(&[fence], true, u64::MAX))
                }
            }
        };
        self.handing += handing.elapsed();
        self.cb = next;
        match handed {
            Ok(()) => self.pieces += timed as u32,
            Err(e) => self.failed = Some(vk_err(&inner, "submitting part of a frame", e)),
        }
        self.failed.is_none()
    }

    /// Another command buffer for this list's own queue, begun.
    fn next_piece(&mut self) -> ash::prelude::VkResult<vk::CommandBuffer> {
        let inner = &self.device.inner;
        let mut ring = self.device.lane.ring.lock().unwrap();
        let s = &mut ring.1[self.slot];
        if s.more.len() <= self.more {
            s.more.push(new_command_buffer(&inner.device, s.pool)?);
        }
        let next = s.more[self.more];
        unsafe { inner.device.begin_command_buffer(next, &once())? };
        self.more += 1;
        Ok(next)
    }

    /// Takes the time the piece recorded so far ends at, and that `next`
    /// starts at.
    unsafe fn time_between(&self, next: vk::CommandBuffer) {
        let d = &self.device.inner.device;
        let (done, start) = (self.pieces * 2 + 1, self.pieces * 2 + 2);
        unsafe {
            d.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, done);
            d.cmd_reset_query_pool(next, self.queries, start, 2);
            d.cmd_write_timestamp(next, vk::PipelineStageFlags::TOP_OF_PIPE, self.queries, start);
        }
    }

    /// Hands the GPU what was recorded so far, on this list's own queue, and
    /// ahead of it what gets the lane's new textures ready: they may be used
    /// here, or by another list that comes later. Those that wait for `turn`
    /// go on then.
    unsafe fn hand(
        &mut self,
        turn: Option<Turn>,
        signals: &[vk::Semaphore],
        fence: vk::Fence,
    ) -> ash::prelude::VkResult<()> {
        let (inner, lane) = (self.device.inner.clone(), self.device.lane.clone());
        let mut pending = lane.pending.lock().unwrap();
        let mut cbs = Vec::with_capacity(2);
        if !pending.is_empty() {
            cbs.push(self.next_piece()?);
            unsafe { self.set_up(cbs[0], &pending)? };
        }
        cbs.push(self.cb);
        let on = &inner.queues[lane.queue];
        unsafe {
            inner.device.end_command_buffer(self.cb)?;
            submit(&inner.device, on, &cbs, self.turn.take(), turn, signals, fence)?;
        }
        self.handed += 1;
        self.retained.extend(pending.drain(..).map(Retained::Setup));
        Ok(())
    }

    /// Records into `cb`, and ends it, what gets these ready. (The first time
    /// takes its time, too: that is when pictures come.)
    unsafe fn set_up(&mut self, cb: vk::CommandBuffer, pending: &[Pending]) -> ash::prelude::VkResult<()> {
        let first = !std::mem::replace(&mut self.ahead, true);
        let d = &self.device.inner.device;
        let start = 2 * MAX_PIECES;
        unsafe {
            if first {
                d.cmd_reset_query_pool(cb, self.queries, start, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.queries, start);
            }
            self.device.lane.set_up(cb, pending);
            if first {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, start + 1);
            }
            d.end_command_buffer(cb)
        }
    }

    /// Before something is drawn by a list whose queue only computes: what
    /// comes next is recorded for one that draws, after all that was so far.
    /// (Those that follow each other are drawn in one go.)
    fn leave(&mut self) -> Result<(), GpuError> {
        if self.away.is_some() || self.device.lane.draws == self.device.lane.queue {
            return Ok(());
        }
        let inner = self.device.inner.clone();
        let d = &inner.device;
        let (cb, turn) = {
            let mut ring = self.device.lane.ring.lock().unwrap();
            let s = &mut ring.1[self.slot];
            if s.away.is_none() {
                s.away = Some(inner.new_away()?);
            }
            let a = s.away.as_mut().expect("made");
            if a.cbs.len() <= self.drawn {
                a.cbs.push(new_command_buffer(d, a.pool).map_err(err)?);
            }
            unsafe { d.begin_command_buffer(a.cbs[self.drawn], &once()) }.map_err(err)?;
            // (Two turns: to that queue, and back.)
            a.turn += 2;
            (
                a.cbs[self.drawn],
                Turn {
                    of: a.turns,
                    at: a.turn,
                },
            )
        };
        let next = self.next_piece().map_err(err)?;
        let timed = self.pieces + 2 < MAX_PIECES;
        let there = Turn {
            at: turn.at - 1,
            ..turn
        };
        unsafe {
            if timed {
                self.time_between(cb);
            }
            self.hand(Some(there), &[], vk::Fence::null())
                .map_err(|e| vk_err(&inner, "submitting part of a frame", e))?;
        }
        self.pieces += timed as u32;
        self.commands = 0;
        self.drawn += 1;
        self.cb = cb;
        self.away = Some(Leave {
            there,
            back: turn,
            next,
            timed,
        });
        Ok(())
    }

    /// Hands what was drawn since [`CommandList::leave`] to the queue that
    /// draws, and goes on.
    fn come_back(&mut self) {
        let Some(l) = self.away.take() else { return };
        let inner = self.device.inner.clone();
        let on = &inner.queues[self.device.lane.draws];
        let handed = unsafe {
            if l.timed {
                self.time_between(l.next);
            }
            inner.device.end_command_buffer(self.cb).and_then(|()| {
                let none = vk::Fence::null();
                submit(&inner.device, on, &[self.cb], Some(l.there), Some(l.back), &[], none)
            })
        };
        self.cb = l.next;
        self.pieces += l.timed as u32;
        match handed {
            Ok(()) => self.turn = Some(l.back),
            Err(e) => self.failed = Some(vk_err(&inner, "submitting part of a frame", e)),
        }
    }

    /// Everything after this waits for everything before it.
    fn barrier_all(&mut self) {
        self.device.inner.full_barrier(self.cb);
        self.busy = false;
        Counters::add(&self.device.inner.counters.barriers, 1);
    }

    /// Puts a command after those before it, which reads and writes what
    /// `self.reads` and `self.writes` say. `beside`: see [`Bindings::beside`].
    fn queue(&mut self, fresh: u64, beside: bool, what: What) {
        let step = match self.order {
            Order::InTurn => self.queued.len() as u32 + 1,
            _ => self.steps.next(&self.reads, &self.writes, beside),
        };
        self.reads.clear();
        self.writes.clear();
        self.queued.push(Queued { step, fresh, what });
        if self.queued.len() == PIECE {
            self.record();
            self.come_back();
            if self.failed.is_none() && self.pieces + 1 < MAX_PIECES {
                self.hand_over(false);
            }
        }
    }

    /// The places of a buffer are given out anew: what is written or read
    /// there from here on waits for all that used any of it so far.
    pub fn again(&mut self, buf: &Buffer) {
        self.steps.again(buf.inner.raw.buffer.as_raw());
    }

    /// The same for the places of a picture.
    pub fn again_in(&mut self, tex: &Texture) {
        self.steps.again(tex.inner.image.as_raw());
    }

    /// Records the commands that are waiting: those of a step together, and
    /// each step after the one before it.
    fn record(&mut self) {
        self.steps.forget();
        let queued = std::mem::take(&mut self.queued);
        let images = std::mem::take(&mut self.images);
        let buffers = std::mem::take(&mut self.buffers);
        let mut order: Vec<&Queued> = queued.iter().collect();
        if self.order == Order::Backwards {
            order.reverse();
        }
        // (Those of a kernel together, and what draws last: that may be on
        // another queue.)
        let mut kernels: Vec<vk::Pipeline> = Vec::new();
        order.sort_by_cached_key(|q| {
            let what = match &q.what {
                What::Pass { .. } => usize::MAX,
                What::Dispatch { pipeline, .. } => 1 + number_of(*pipeline, &mut kernels),
                _ => 0,
            };
            (q.step, what)
        });
        let mut step = 0;
        for q in order {
            if self.failed.is_some() {
                break;
            }
            match &q.what {
                What::Pass { draws, .. } => {
                    if self.away.is_none() {
                        self.count(q.fresh);
                    }
                    self.commands += draws.len();
                    if let Err(e) = self.leave() {
                        self.failed.get_or_insert(e);
                        break;
                    }
                }
                _ => {
                    self.come_back();
                    self.count(q.fresh);
                }
            }
            if q.step != step {
                step = q.step;
                if self.busy {
                    self.barrier_all();
                }
            }
            self.busy = true;
            unsafe { self.device.inner.record(self.cb, &q.what, &images, &buffers) };
        }
    }

    /// Copies per-frame data (params, dynamic geometry) where kernels can
    /// read it: the frame's arena, or an overflow buffer when it is full.
    /// Returns (buffer, offset, length).
    fn arena_write(&mut self, data: &[u8]) -> (vk::Buffer, u64, u64) {
        let len = data.len().max(16);
        let offset = self.arena_used;
        if offset + len <= self.arena_len {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.arena_ptr.add(offset), data.len()) };
            self.arena_used = (offset + len).next_multiple_of(ARENA_ALIGN);
            return (self.arena_buf, offset as u64, len as u64);
        }
        let fits = self.overflow.as_ref().is_some_and(|(b, used)| used + len <= b.raw.len);
        if !fits {
            let inner = self.device.inner.clone();
            let raw = match inner.host_buffer(len.max(self.arena_len), vk::BufferUsageFlags::STORAGE_BUFFER) {
                Ok(raw) => raw,
                Err(e) => {
                    // Recording goes on into a stand-in of the right size;
                    // the list is not executed (see `failed`).
                    self.failed.get_or_insert(e);
                    return (self.arena_buf, 0, len.min(self.arena_len) as u64);
                }
            };
            let buf = Arc::new(BufInner { raw, device: inner });
            self.retained.push(Retained::Buffer(buf.clone()));
            self.overflow = Some((buf, 0));
        }
        let (buf, used) = self.overflow.as_mut().unwrap();
        let offset = *used;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.raw.ptr.add(offset), data.len()) };
        *used = (offset + len).next_multiple_of(ARENA_ALIGN);
        (buf.raw.buffer, offset as u64, len as u64)
    }

    pub fn dispatch(&mut self, kernel: &Kernel, out: &Texture, inputs: &[&Texture], params: &[f32]) {
        self.dispatch_ex(kernel, out, inputs, params, Bindings::default());
    }

    pub fn dispatch_ex(&mut self, kernel: &Kernel, out: &Texture, inputs: &[&Texture], params: &[f32], b: Bindings) {
        #[cfg(windows)]
        self.prepare_drawable(out);
        let mut fresh = self.fresh_texture(out);
        let (images, buffers) = (self.images.len(), self.buffers.len());
        self.retained.push(Retained::Kernel(kernel.inner.clone()));
        self.writes.extend(out.whole().map(|all| match b.new {
            true => Use::New(out.inner.image.as_raw()),
            false => all,
        }));
        self.picture(out);
        for t in inputs.iter().chain(b.more) {
            self.reads.extend(t.whole());
            self.picture(t);
        }
        self.params(params);
        for binding in b.buffers {
            fresh += self.buffer(binding);
        }
        let groups = match b.counted {
            Some((buf, at)) => {
                // (It says itself where in a part it is.)
                let raw = buf.inner.raw.buffer;
                let known = b.buffers.iter().any(|b| match b.of() {
                    Some((b, from, len)) => b.inner.raw.buffer == raw && at as u64 >= from && (at as u64 - from) < len,
                    None => false,
                });
                if !known {
                    self.reads.push(Use::All(raw.as_raw()));
                    self.retained.push(Retained::Buffer(buf.inner.clone()));
                }
                Groups::Counted(raw, at as u64)
            }
            None => {
                let l = kernel.inner.local;
                let (gw, gh) = b.grid.unwrap_or((out.inner.desc.width, out.inner.desc.height));
                Groups::Of(gw.max(1).div_ceil(l[0]), gh.max(1).div_ceil(l[1]))
            }
        };
        let what = What::Dispatch {
            pipeline: kernel.inner.pipeline,
            images,
            inputs: inputs.len() as u32,
            more: b.more.len() as u32,
            buffers,
            extra: b.buffers.len() as u32,
            groups,
        };
        self.queue(fresh, b.beside, what);
        Counters::add(&self.device.inner.counters.dispatches, 1);
    }

    /// Binds a picture to the next command.
    fn picture(&mut self, t: &Texture) {
        let info = vk::DescriptorImageInfo::default()
            .image_view(t.inner.view)
            .image_layout(vk::ImageLayout::GENERAL);
        self.images.push(info);
        self.retained.push(Retained::Texture(t.inner.clone()));
    }

    /// Binds its params.
    fn params(&mut self, params: &[f32]) {
        let bytes = unsafe { std::slice::from_raw_parts(params.as_ptr().cast::<u8>(), std::mem::size_of_val(params)) };
        let at = self.arena_write(bytes);
        self.buffers.push(bound(at));
        Counters::add(&self.device.inner.counters.uniform_bytes, bytes.len() as u64);
    }

    /// Binds a buffer: what of it is drawn in for the first time.
    fn buffer(&mut self, binding: &BufferBinding) -> u64 {
        let Some((buf, at, len)) = binding.of() else {
            if let BufferBinding::Data(data) = binding {
                let at = self.arena_write(data);
                self.buffers.push(bound(at));
                Counters::add(&self.device.inner.counters.uploads, 1);
                Counters::add(&self.device.inner.counters.upload_bytes, data.len() as u64);
            }
            return 0;
        };
        let raw = buf.inner.raw.buffer;
        self.buffers.push(bound((raw, at, len)));
        self.retained.push(Retained::Buffer(buf.inner.clone()));
        let of = raw.as_raw();
        match binding {
            BufferBinding::Read(..) => self.reads.push(Use::All(of)),
            BufferBinding::Part(..) => self.writes.push(Use::Part(of, at)),
            BufferBinding::New(_) => self.writes.push(Use::New(of)),
            // Storage buffers may be read and written (accumulators).
            _ => self.writes.push(Use::All(of)),
        }
        self.fresh_buffer(buf)
    }

    /// Runs a 3D pass: clears, draws, and resolves into `target.resolve`.
    pub fn draw_pass(&mut self, target: DrawTarget, draws: &[Draw]) {
        let mut fresh = 0;
        for t in [Some(target.resolve), target.color, target.depth].into_iter().flatten() {
            fresh += self.fresh_texture(t);
            self.writes.extend(t.whole());
            self.retained.push(Retained::Texture(t.inner.clone()));
        }
        let mut all = Vec::with_capacity(draws.len());
        for draw in draws {
            let (images, buffers) = (self.images.len(), self.buffers.len());
            for t in [draw.texture, draw.texture2, draw.texture3, draw.texture4] {
                self.reads.extend(t.whole());
                self.picture(t);
            }
            self.params(draw.params);
            // Vertices: a persistent buffer, or per-frame data in the arena.
            match draw.vertices.of() {
                Some((b, at, _)) => self.buffer(&BufferBinding::Read(b, at as usize)),
                None => self.buffer(&draw.vertices),
            };
            let indices = draw.indices.inner.raw.buffer;
            self.reads.push(Use::All(indices.as_raw()));
            self.retained.push(Retained::Buffer(draw.indices.inner.clone()));
            self.retained.push(Retained::Kernel(draw.pipeline.inner.clone()));
            all.push(Drawn {
                pipeline: draw.pipeline.inner.pipeline,
                images,
                buffers,
                indices,
                count: draw.index_count,
            });
        }
        let to = target.resolve.inner.desc;
        let what = What::Pass {
            resolve: target.resolve.inner.view,
            color: target.color.map(|t| t.inner.view),
            depth: target.depth.map(|t| t.inner.view),
            clear: target.clear,
            size: [to.width, to.height],
            draws: all,
        };
        self.queue(fresh, false, what);
        Counters::add(&self.device.inner.counters.dispatches, draws.len() as u64);
    }

    /// Sets so many bytes of a buffer to zero, from a byte on.
    pub fn clear_buffer_range(&mut self, buf: &Buffer, offset: usize, len: usize) {
        self.clear_as(Use::All(buf.inner.raw.buffer.as_raw()), buf, offset, len);
    }

    /// The same where a part of it starts that commands use as one
    /// ([`BufferBinding::Part`]).
    pub fn clear_part(&mut self, buf: &Buffer, offset: usize, len: usize) {
        let part = Use::Part(buf.inner.raw.buffer.as_raw(), offset as u64);
        self.clear_as(part, buf, offset, len);
    }

    fn clear_as(&mut self, used: Use, buf: &Buffer, offset: usize, len: usize) {
        let len = len.min(buf.len().saturating_sub(offset)) & !3;
        if len == 0 {
            return;
        }
        self.writes.push(used);
        self.retained.push(Retained::Buffer(buf.inner.clone()));
        let what = What::Clear {
            buffer: buf.inner.raw.buffer,
            at: offset as u64,
            len: len as u64,
        };
        self.queue(self.fresh_buffer(buf), false, what);
    }

    pub fn clear_buffer(&mut self, buf: &Buffer) {
        self.clear_buffer_range(buf, 0, buf.len());
    }

    pub fn copy_texture(&mut self, src: &Texture, dst: &Texture) {
        self.reads.extend(src.whole());
        self.writes.extend(dst.whole());
        self.retained.push(Retained::Texture(src.inner.clone()));
        self.retained.push(Retained::Texture(dst.inner.clone()));
        let what = What::Copy {
            from: src.inner.image,
            to: dst.inner.image,
            size: [src.inner.desc.width, src.inner.desc.height],
        };
        self.queue(self.fresh_texture(dst), false, what);
    }

    /// What recording ran into, if it did. (What waits is recorded first.)
    pub fn failed(&mut self) -> Option<&GpuError> {
        self.record();
        self.come_back();
        self.failed.as_ref()
    }

    /// How long handing the GPU the pieces of a long list took so far (see
    /// `count`): recording waits there while the GPU is far behind.
    pub fn handing(&self) -> std::time::Duration {
        self.handing
    }

    /// Hands the list to the GPU. What keeps it from executing (recording
    /// ran out of memory, the driver refused it) is the error of waiting
    /// for it.
    pub fn submit(mut self) -> Submitted {
        self.record();
        self.come_back();
        if self.failed.is_some() {
            return self.abandon();
        }
        // What the CPU reads after the fence (readbacks, diff counts) is
        // complete and visible.
        self.barrier_all();
        let inner = self.device.inner.clone();
        let lane = self.device.lane.clone();
        let fence = lane.ring.lock().unwrap().1[self.slot].fence;
        let submitted = unsafe {
            let d = &inner.device;
            let done = self.pieces * 2 + 1;
            d.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, done);
            #[cfg(windows)]
            let signals = surface::signals(&self.presents);
            #[cfg(not(windows))]
            let signals: [vk::Semaphore; 0] = [];
            d.reset_fences(&[fence]).and_then(|()| self.hand(None, &signals, fence))
        };
        if let Err(e) = submitted {
            self.failed = Some(vk_err(&inner, "submitting a frame", e));
            return self.abandon();
        }
        #[cfg(windows)]
        surface::present(&inner, *inner.queues[lane.queue].handle.lock().unwrap(), &self.presents);
        crate::host::taking(self.fresh);
        let mut ring = lane.ring.lock().unwrap();
        let s = &mut ring.1[self.slot];
        s.pending = true;
        s.recording = false;
        s.retained = std::mem::take(&mut self.retained);
        self.submitted = true;
        Submitted {
            device: inner.clone(),
            lane: lane.clone(),
            slot: self.slot,
            generation: s.generation,
            fence: s.fence,
            queries: s.queries,
            pieces: self.pieces + 1,
            ahead: self.ahead,
            failed: None,
        }
    }

    /// A list that will not execute, as something to wait for that fails.
    fn abandon(mut self) -> Submitted {
        let (generation, fence) = {
            let ring = self.device.lane.ring.lock().unwrap();
            (ring.1[self.slot].generation, ring.1[self.slot].fence)
        };
        Submitted {
            device: self.device.inner.clone(),
            lane: self.device.lane.clone(),
            slot: self.slot,
            generation,
            fence,
            queries: self.queries,
            pieces: 0,
            ahead: false,
            failed: self.failed.take(),
        }
        // Dropped here: its slot's fence is signaled again.
    }
}

impl Drop for CommandList {
    /// A list abandoned mid-frame is ended and submitted empty-handed so its
    /// ring slot's fence is signaled again.
    fn drop(&mut self) {
        if self.submitted {
            return;
        }
        #[cfg(windows)]
        surface::abandon(&self.presents);
        let inner = self.device.inner.clone();
        let lane = self.device.lane.clone();
        let mut ring = lane.ring.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut ring.1[self.slot];
        s.recording = false;
        // What the GPU was handed already goes on using it.
        if self.handed > 0 {
            s.retained = std::mem::take(&mut self.retained);
        }
        unsafe {
            let d = &inner.device;
            let _ = d.end_command_buffer(self.cb);
            let _ = d.reset_fences(&[s.fence]);
            let on = &inner.queues[lane.queue];
            let _ = submit(d, on, &[], self.turn.take(), None, &[], s.fence);
        }
    }
}

/// How long the GPU worked on pieces that started and ended at `spans`: they
/// may overlap, and it may have waited between them for the next.
fn busy(mut spans: Vec<[u64; 2]>) -> u64 {
    spans.sort_unstable();
    let (mut sum, mut until) = (0, 0);
    for [start, end] in spans {
        sum += end.saturating_sub(start.max(until));
        until = until.max(end);
    }
    sum
}

pub struct Submitted {
    device: Arc<Inner>,
    lane: Arc<Lane>,
    slot: usize,
    generation: u64,
    fence: vk::Fence,
    queries: vk::QueryPool,
    pieces: u32,
    ahead: bool,
    /// It never executed, and why.
    failed: Option<GpuError>,
}

impl Submitted {
    fn timing(&self) -> GpuTiming {
        let ring = self.lane.ring.lock().unwrap();
        if ring.1[self.slot].generation != self.generation {
            return GpuTiming::default();
        }
        let times = |from: u32, ts: &mut [[u64; 2]]| unsafe {
            let (d, whole) = (&self.device.device, vk::QueryResultFlags::TYPE_64);
            d.get_query_pool_results(self.queries, from, ts.as_flattened_mut(), whole)
        };
        let mut ts = vec![[0u64; 2]; self.pieces as usize + self.ahead as usize];
        let (pieces, ahead) = ts.split_at_mut(self.pieces as usize);
        let taken = times(0, pieces).and_then(|()| match ahead.is_empty() {
            true => Ok(()),
            false => times(2 * MAX_PIECES, ahead),
        });
        match taken {
            Ok(()) => GpuTiming {
                gpu_ms: busy(ts) as f64 * self.device.timestamp_period / 1e6,
            },
            Err(_) => GpuTiming::default(),
        }
    }

    pub fn try_timing(&self) -> Option<Result<GpuTiming, GpuError>> {
        if let Some(e) = &self.failed {
            return Some(Err(e.clone()));
        }
        match unsafe { self.device.device.get_fence_status(self.fence) } {
            Ok(true) => Some(Ok(self.timing())),
            Ok(false) => None,
            Err(e) => Some(Err(vk_err(&self.device, "a frame", e))),
        }
    }

    pub fn wait(self) -> Result<GpuTiming, GpuError> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        {
            let ring = self.lane.ring.lock().unwrap();
            if ring.1[self.slot].generation != self.generation {
                // The slot was reused, so this frame finished long ago.
                return Ok(GpuTiming::default());
            }
        }
        unsafe { self.device.device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .map_err(|e| vk_err(&self.device, "waiting for a frame", e))?;
        Ok(self.timing())
    }
}

#[cfg(test)]
mod tests {
    use super::{Device, bindings_key, busy, count_lane, queues_for_one_more, vk};

    /// One asks how much memory there is while others start and end. (The driver
    /// that draws on the CPU counts what all of them hold.)
    #[test]
    fn memory_is_asked_for_while_others_start() {
        let Some(one) = Device::new().ok().filter(Device::is_cpu) else {
            return;
        };
        let others = 4;
        let ended = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..others {
                s.spawn(|| {
                    for _ in 0..25 {
                        assert!(Device::new().unwrap().memory_state().total > 0);
                    }
                    ended.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                });
            }
            while ended.load(std::sync::atomic::Ordering::Relaxed) < others {
                assert!(one.memory_state().total > 0);
            }
        });
    }

    /// The first lane draws where it submits. Others submit where there is
    /// only computing, each to a queue of its own as long as there is one:
    /// also those that come when others have gone.
    #[test]
    fn a_lane_gets_the_queue_with_the_fewest() {
        // Two queues that draw, three that only compute.
        let mut on = vec![0; 5];
        let add = |on: &mut Vec<usize>| {
            let (queue, draws) = queues_for_one_more(on, 2);
            count_lane(on, queue, draws, 1);
            (queue, draws)
        };
        let first: Vec<_> = (0..5).map(|_| add(&mut on)).collect();
        assert_eq!(first, [(0, 0), (2, 1), (3, 0), (4, 1), (2, 0)]);
        // The one on queue 3 goes, and another comes.
        count_lane(&mut on, 3, 0, -1);
        assert_eq!(add(&mut on), (3, 0));
        // Where every queue draws, they take them in turn.
        let mut on = vec![0; 2];
        let all: Vec<_> = (0..4).map(|_| add(&mut on)).collect();
        assert_eq!(all, [(0, 0), (1, 1), (0, 0), (1, 1)]);
    }

    #[test]
    fn stored_pipelines_are_of_their_bindings() {
        let list = |buffers: u32, kind: vk::DescriptorType| -> Vec<vk::DescriptorSetLayoutBinding<'static>> {
            let of = |b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            };
            (0..buffers).map(of).collect()
        };
        let (two, five) = (
            list(2, vk::DescriptorType::STORAGE_BUFFER),
            list(5, vk::DescriptorType::STORAGE_BUFFER),
        );
        let images = list(2, vk::DescriptorType::SAMPLED_IMAGE);
        let key = bindings_key(&[&two, &five]);
        assert_eq!(key, bindings_key(&[&two.clone(), &five.clone()]));
        assert_ne!(key, bindings_key(&[&five, &two]));
        assert_ne!(key, bindings_key(&[&five, &five]));
        assert_ne!(key, bindings_key(&[&images, &five]));
        assert_ne!(key, bindings_key(&[&two]));
    }

    #[test]
    fn gpu_time_is_the_time_it_worked() {
        assert_eq!(busy(vec![]), 0);
        assert_eq!(busy(vec![[10, 20]]), 10);
        // Overlaps count once, waits between pieces not at all.
        assert_eq!(busy(vec![[10, 20], [15, 30], [40, 50]]), 30);
        assert_eq!(busy(vec![[40, 50], [10, 45], [20, 30]]), 40);
        // Clocks that go backwards.
        assert_eq!(busy(vec![[20, 10]]), 0);
    }
}
