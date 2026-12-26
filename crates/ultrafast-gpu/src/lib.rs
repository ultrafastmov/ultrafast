//! Thin native GPU layer for ultrafast.
//!
//! This is deliberately not a general graphics abstraction. It exposes the
//! handful of concepts the renderer needs (textures, compute kernels, command
//! lists) with static dispatch to one native backend per platform, and it
//! counts every CPU<->GPU transfer so copies are always visible.
//!
//! Backends: Metal (macOS). Vulkan + CUDA interop (Linux, NVIDIA L4) is next.

// Engine code: wide kernel and pass signatures and indexed loops over
// parallel arrays are the clearest form here.
#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::needless_range_loop)]

#[cfg(test)]
ultrafast_test_cache::own!();

mod host;
mod kept;
mod pipelines;
mod stats;
mod steps;
pub use host::{
    HostMemory, LEFT_ROOM, allow_memory, drawing, go_on, halt, halted, held_memory, host_memory, largest_drawn,
    let_go_of, look_every, may_go_on, memory_limit, mind, one_of_several, several, stop_asked, stop_one, when_limited,
    when_taken,
};
pub use kept::keep_to_limit;
pub use stats::TransferStats;

#[cfg(backend_metal)]
pub mod metal;
#[cfg(backend_metal)]
mod surface;
pub mod vulkan;

#[cfg(backend_metal)]
pub use metal::FRAMES_IN_FLIGHT;
#[cfg(backend_metal)]
pub use metal::{
    Bindings, Buffer, BufferBinding, CommandList, Device, Draw, DrawPipeline, DrawTarget, Kernel, Library, Submitted,
    Texture,
};
#[cfg(backend_metal)]
pub use surface::{Drawable, Surface};
#[cfg(backend_vulkan)]
pub use vulkan::ExportedMemory;
#[cfg(backend_vulkan)]
pub use vulkan::FRAMES_IN_FLIGHT;
#[cfg(backend_vulkan)]
pub use vulkan::{
    Bindings, Buffer, BufferBinding, CommandList, Device, Draw, DrawPipeline, DrawTarget, Kernel, Library, Submitted,
    Texture,
};
#[cfg(all(backend_vulkan, windows))]
pub use vulkan::{Drawable, Surface};

/// When the commands of a list run that need nothing of each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Order {
    /// Side by side.
    #[default]
    Together,
    /// The same, but recorded the last one first.
    Backwards,
    /// One after the other, as they come.
    InTurn,
}

impl Order {
    /// What `ULTRAFAST_ORDER` says: `backwards`, `in-turn`.
    fn asked() -> Order {
        match std::env::var("ULTRAFAST_ORDER").as_deref() {
            Ok("backwards") => Order::Backwards,
            Ok("in-turn") => Order::InTurn,
            _ => Order::Together,
        }
    }
}

/// How a draw pipeline combines fragments with the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blend {
    /// Replace (3D meshes with depth).
    Opaque,
    /// Premultiplied source-over.
    Over,
    /// Additive (sparks, light).
    Add,
}

/// The backend this build renders with: "metal" or "vulkan".
/// What to tell someone whose renders run on `device`, a driver that does
/// Vulkan's work on the CPU (llvmpipe, SwiftShader): the GPU isn't visible
/// to this process, and every frame takes many times longer.
pub fn cpu_device_warning(device: &str) -> String {
    format!(
        "rendering on {device}, a driver that runs on the CPU, so renders take many times longer: \
         no GPU is visible to this process (a sandbox, a container without the GPU, or no GPU driver)"
    )
}

/// What kind of GPU a device is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// One with memory of its own, or Apple's.
    Large,
    /// Part of a processor, or a virtual machine's.
    Small,
    /// A driver that does the work on the CPU.
    Cpu,
}

/// What large kernels can count on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Traits {
    pub class: Class,
    /// How many threads there can be in a group, and the bytes they can share.
    pub group_threads: u32,
    pub shared_bytes: u32,
    /// Another one for another GPU, and for another version of its driver.
    pub id: String,
}

/// Whether the GPU gave up on something this program had it do: what is asked
/// of that device from then on fails, too.
static GAVE_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether that happened.
pub fn gave_up() -> bool {
    GAVE_UP.load(std::sync::atomic::Ordering::Relaxed)
}

/// It has. (Or a test says so.)
pub fn has_given_up() {
    GAVE_UP.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Where a device's notes go (the warning above): stderr, or what
/// [`notes_to`] names.
static NOTES: std::sync::Mutex<Option<fn(&str)>> = std::sync::Mutex::new(None);

/// Sends a device's notes to `say` instead of stderr (`None`: to stderr
/// again). An export does: writing to a pipe nobody reads would hold it up.
pub fn notes_to(say: Option<fn(&str)>) {
    *NOTES.lock().unwrap_or_else(|e| e.into_inner()) = say;
}

/// Says a device's note: on stderr after `ultrafast: `, or to [`notes_to`]'s.
pub fn note(text: &str) {
    let say = *NOTES.lock().unwrap_or_else(|e| e.into_inner());
    match say {
        Some(say) => say(text),
        None => eprintln!("ultrafast: {text}"),
    }
}

#[cfg(backend_metal)]
pub const BACKEND: &str = "metal";
#[cfg(backend_vulkan)]
pub const BACKEND: &str = "vulkan";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Linear premultiplied working format.
    Rgba16Float,
    /// 8-bit export / image format.
    Rgba8Unorm,
    /// 8-bit BGRA, the native layout of video frames and display surfaces.
    Bgra8Unorm,
    /// Single channel float (coverage accumulators, depth-like data).
    R32Float,
    /// Single channel half (masks, coverage).
    R16Float,
    /// Full-precision RGBA (simulation state).
    Rgba32Float,
    /// Depth attachment for 3D passes.
    Depth32Float,
}

impl PixelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            PixelFormat::Rgba16Float => 8,
            PixelFormat::Rgba8Unorm | PixelFormat::Bgra8Unorm | PixelFormat::R32Float | PixelFormat::Depth32Float => 4,
            PixelFormat::R16Float => 2,
            PixelFormat::Rgba32Float => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Whether the CPU will read this texture back. Readable textures live in
    /// shared memory; everything else is GPU-private.
    pub cpu_readable: bool,
}

/// GPU execution time of one submitted command list, in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuTiming {
    pub gpu_ms: f64,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum GpuError {
    #[error("no GPU device available")]
    NoDevice,
    #[error("shader compile failed: {0}")]
    ShaderCompile(String),
    #[error("kernel `{0}` not found")]
    NoSuchKernel(String),
    #[error("pipeline creation failed for `{0}`: {1}")]
    Pipeline(String, String),
    #[error("command buffer failed: {0}")]
    Execution(String),
    /// The GPU has no room for an allocation, after finished frames were
    /// let go of. Nothing is lost: free something (or wait for another
    /// process to) and the same call can succeed.
    #[error("out of GPU memory: {}", .0)]
    OutOfMemory(MemoryShortage),
    /// What is being drawn gets nothing more (see [`halt`]).
    #[error("{0}")]
    Halted(String),
}

impl GpuError {
    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, GpuError::OutOfMemory(_))
    }
}

/// What did not fit in GPU memory, and how full it was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryShortage {
    /// What was asked for ("texture 3840x2160 Rgba16Float").
    pub what: String,
    /// Its size in bytes (0: not known).
    pub bytes: u64,
    pub memory: MemoryState,
}

impl std::fmt::Display for MemoryShortage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.what)?;
        if self.bytes > 0 {
            write!(f, " needs {}", human_bytes(self.bytes))?;
        }
        let m = &self.memory;
        if m.total > 0 {
            write!(
                f,
                ", with {} free of {} (this process holds {}",
                human_bytes(m.free()),
                human_bytes(m.total),
                human_bytes(m.used)
            )?;
            match m.others() {
                0 => write!(f, ")")?,
                o => write!(f, ", other programs {})", human_bytes(o))?,
            }
        }
        Ok(())
    }
}

/// The GPU's memory as this process sees it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryState {
    /// The GPU's memory, or the limit this process was given.
    pub total: u64,
    /// What this process holds.
    pub used: u64,
    /// What this process can hold now: `total` less what other programs
    /// hold, where the driver reports it.
    pub budget: u64,
}

impl MemoryState {
    /// What this process can still allocate.
    pub fn free(&self) -> u64 {
        self.budget.saturating_sub(self.used)
    }

    /// What other programs hold (or is otherwise out of reach).
    pub fn others(&self) -> u64 {
        self.total.saturating_sub(self.budget.max(self.used))
    }
}

/// "812 MiB", "12.9 GiB": bytes for people, in powers of 1024.
pub fn human_bytes(b: u64) -> String {
    let mb = b as f64 / (1u64 << 20) as f64;
    if b < 1 << 10 {
        format!("{b} bytes")
    } else if b < 1 << 20 {
        format!("{:.0} KiB", b as f64 / 1024.0)
    } else if mb < 10.0 {
        format!("{mb:.1} MiB")
    } else if mb < 1000.0 {
        format!("{mb:.0} MiB")
    } else {
        format!("{:.1} GiB", mb / 1024.0)
    }
}
