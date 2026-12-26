//! NVENC export on NVIDIA GPUs without a trip through the CPU.
//!
//! The renderer's last kernel writes each frame as NV12 into a Vulkan
//! buffer whose memory is exported (an opaque fd on Linux, an NT handle on
//! Windows) and imported into CUDA; the
//! hardware encoder registers that CUDA pointer as its input. A frame is
//! never read back: the only bytes that reach the CPU are the compressed
//! bitstream. Several buffers are kept so the GPU renders the next frames
//! while the encoder works on an earlier one.
//!
//! libcuda and libnvidia-encode (nvcuda.dll and nvEncodeAPI64.dll on
//! Windows) come from the driver and are loaded at runtime, so a build runs
//! (and falls back) on machines without them.

use crate::nvenc_sys as sys;
use crate::{Codec, EncodeRate};

/// Frames the encoder may hold before the oldest is read back.
pub const DEPTH: usize = 4;
use libloading::Library;
use std::ffi::c_void;
use std::ptr::null_mut;
use ultrafast_gpu::{Buffer, Device};

#[cfg(not(windows))]
const CUDA_LIB: &str = "libcuda.so.1";
#[cfg(windows)]
const CUDA_LIB: &str = "nvcuda.dll";
#[cfg(not(windows))]
const NVENC_LIB: &str = "libnvidia-encode.so.1";
#[cfg(windows)]
const NVENC_LIB: &str = "nvEncodeAPI64.dll";

const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> sys::GUID {
    sys::GUID {
        Data1: d1,
        Data2: d2,
        Data3: d3,
        Data4: d4,
    }
}

// From nvEncodeAPI.h (static consts there, so bindgen cannot see them).
const CODEC_H264: sys::GUID = guid(
    0x6bc82762,
    0x4e63,
    0x4ca4,
    [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
);
const CODEC_HEVC: sys::GUID = guid(
    0x790cdc88,
    0x4522,
    0x4d7b,
    [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
);
const H264_HIGH: sys::GUID = guid(
    0xe7cbc309,
    0x4f7a,
    0x4b89,
    [0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10],
);
const HEVC_MAIN: sys::GUID = guid(
    0xb514c39a,
    0xb55b,
    0x40fa,
    [0x87, 0x8f, 0xf1, 0x25, 0x3b, 0x4d, 0xfd, 0xec],
);
/// P4: the middle of NVENC's speed/quality range (P1 fastest, P7 best).
const PRESET_P4: sys::GUID = guid(
    0x90a7b826,
    0xdf06,
    0x4862,
    [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
);
const PRESETS: [sys::GUID; 7] = [
    guid(
        0xfc0a8d3e,
        0x45f8,
        0x4cf8,
        [0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf],
    ),
    guid(
        0xf581cfb8,
        0x88d6,
        0x4381,
        [0x93, 0xf0, 0xdf, 0x13, 0xf9, 0xc2, 0x7d, 0xab],
    ),
    guid(
        0x36850110,
        0x3a07,
        0x441f,
        [0x94, 0xd5, 0x36, 0x70, 0x63, 0x1f, 0x91, 0xf6],
    ),
    PRESET_P4,
    guid(
        0x21c6e6b4,
        0x297a,
        0x4cba,
        [0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3],
    ),
    guid(
        0x8e75c279,
        0x6299,
        0x4ab6,
        [0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5],
    ),
    guid(
        0x84848c12,
        0x6f71,
        0x4c13,
        [0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74],
    ),
];

/// Encoder speed knobs, over what the export asks: ULTRAFAST_NVENC_PRESET
/// 1..7 (the standard quality level's 2: on an L4 it encodes 1080x1920 30%
/// faster than P4 for 0.2 dB less PSNR at the same bitrate),
/// ULTRAFAST_NVENC_TUNING hq | ll | ull (default hq),
/// ULTRAFAST_NVENC_MULTIPASS 0 | 1 (quarter) | 2 (full) (default: the
/// export's, else the preset's). ULTRAFAST_NVENC_SPLIT 1..3 sets the
/// strips a frame is encoded in (default: one per encoder engine).
fn knobs(rate: &EncodeRate) -> (sys::GUID, sys::NV_ENC_TUNING_INFO, Option<sys::NV_ENC_MULTI_PASS>) {
    let preset = std::env::var("ULTRAFAST_NVENC_PRESET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|p| (1..=7).contains(p))
        .unwrap_or(rate.preset.clamp(1, 7) as usize);
    let preset = PRESETS[preset - 1];
    let tuning = match std::env::var("ULTRAFAST_NVENC_TUNING").as_deref() {
        Ok("ll") => sys::NV_ENC_TUNING_INFO_NV_ENC_TUNING_INFO_LOW_LATENCY,
        Ok("ull") => sys::NV_ENC_TUNING_INFO_NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
        _ => sys::NV_ENC_TUNING_INFO_NV_ENC_TUNING_INFO_HIGH_QUALITY,
    };
    let multipass = std::env::var("ULTRAFAST_NVENC_MULTIPASS")
        .ok()
        .and_then(|v| v.parse().ok())
        .or(rate
            .multipass
            .then_some(sys::_NV_ENC_MULTI_PASS_NV_ENC_TWO_PASS_FULL_RESOLUTION));
    (preset, tuning, multipass)
}

const fn struct_version(v: u32) -> u32 {
    sys::NVENCAPI_VERSION | (v << 16) | (0x7 << 28)
}
const OPEN_SESSION_VER: u32 = struct_version(1);
const PRESET_CONFIG_VER: u32 = struct_version(5) | (1 << 31);
const CONFIG_VER: u32 = struct_version(9) | (1 << 31);
const INITIALIZE_VER: u32 = struct_version(7) | (1 << 31);
const REGISTER_VER: u32 = struct_version(5);
const MAP_VER: u32 = struct_version(4);
const BITSTREAM_VER: u32 = struct_version(1);
const PIC_PARAMS_VER: u32 = struct_version(7) | (1 << 31);
const LOCK_VER: u32 = struct_version(2) | (1 << 31);
const CAPS_PARAM_VER: u32 = struct_version(1);
const FUNCTION_LIST_VER: u32 = struct_version(2);
/// How long apart to ask for a session where other programs have all that the
/// GPU allows.
pub const ASK_AGAIN: std::time::Duration = std::time::Duration::from_millis(100);
/// CUDA_EXTERNAL_MEMORY_DEDICATED (cuda.h).
const CUDA_DEDICATED: u32 = 1;

fn zeroed<T>() -> T {
    // SAFETY: only used for the C structs below, for which all-zero is the
    // documented initial state.
    unsafe { std::mem::zeroed() }
}

/// CUDA_MEMCPY2D (cuda.h).
#[repr(C)]
pub(crate) struct Memcpy2d {
    pub src_x_in_bytes: usize,
    pub src_y: usize,
    pub src_memory_type: u32,
    pub src_host: *const c_void,
    pub src_device: sys::CUdeviceptr,
    pub src_array: *mut c_void,
    pub src_pitch: usize,
    pub dst_x_in_bytes: usize,
    pub dst_y: usize,
    pub dst_memory_type: u32,
    pub dst_host: *mut c_void,
    pub dst_device: sys::CUdeviceptr,
    pub dst_array: *mut c_void,
    pub dst_pitch: usize,
    pub width_in_bytes: usize,
    pub height: usize,
}

/// CU_MEMORYTYPE_DEVICE.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) const MEMORY_DEVICE: u32 = 2;

/// The CUDA driver calls the interop needs.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) struct Cuda {
    _lib: Library,
    init: unsafe extern "C" fn(u32) -> sys::CUresult,
    device_get_count: unsafe extern "C" fn(*mut i32) -> sys::CUresult,
    device_get: unsafe extern "C" fn(*mut sys::CUdevice, i32) -> sys::CUresult,
    device_get_uuid: unsafe extern "C" fn(*mut sys::CUuuid, sys::CUdevice) -> sys::CUresult,
    ctx_create: unsafe extern "C" fn(*mut sys::CUcontext, u32, sys::CUdevice) -> sys::CUresult,
    ctx_push: unsafe extern "C" fn(sys::CUcontext) -> sys::CUresult,
    ctx_pop: unsafe extern "C" fn(*mut sys::CUcontext) -> sys::CUresult,
    import_memory:
        unsafe extern "C" fn(*mut sys::CUexternalMemory, *const sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC) -> sys::CUresult,
    mapped_buffer: unsafe extern "C" fn(
        *mut sys::CUdeviceptr,
        sys::CUexternalMemory,
        *const sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC,
    ) -> sys::CUresult,
    destroy_memory: unsafe extern "C" fn(sys::CUexternalMemory) -> sys::CUresult,
    mem_free: unsafe extern "C" fn(sys::CUdeviceptr) -> sys::CUresult,
    pub(crate) memcpy_2d_async: unsafe extern "C" fn(*const Memcpy2d, *mut c_void) -> sys::CUresult,
    pub(crate) stream_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> sys::CUresult,
    pub(crate) stream_synchronize: unsafe extern "C" fn(*mut c_void) -> sys::CUresult,
    pub(crate) stream_destroy: unsafe extern "C" fn(*mut c_void) -> sys::CUresult,
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        // SAFETY: the symbol's C signature matches the field it fills.
        *unsafe { $lib.get($name) }.map_err(|e| format!("libcuda: {e}"))?
    };
}

/// The CUDA and NVENC drivers, loaded once for the process and never
/// unloaded (unloading libcuda while its threads live crashes at exit), with
/// one CUDA context per GPU, made on first use and kept: an encoder for a
/// warm service's next request costs a session, not a context.
struct Driver {
    cuda: Cuda,
    create_instance: unsafe extern "C" fn(*mut sys::NV_ENCODE_API_FUNCTION_LIST) -> sys::NVENCSTATUS,
    _nvenc: Library,
    contexts: std::sync::Mutex<Vec<([u8; 16], usize)>>,
    /// Contexts encoders own one each (ULTRAFAST_NVENC_OWN_CTX=1), free to take.
    spare: std::sync::Mutex<Vec<([u8; 16], usize)>>,
}

// SAFETY: function pointers and driver handles; contexts are only made
// current around calls (push/pop), which CUDA allows from any thread.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

fn driver() -> Result<&'static Driver, String> {
    static DRIVER: std::sync::OnceLock<Result<Driver, String>> = std::sync::OnceLock::new();
    DRIVER
        .get_or_init(|| {
            let cuda = Cuda::load()?;
            // SAFETY: plain driver calls with valid out-pointers.
            unsafe {
                cu((cuda.init)(0), "cuInit")?;
                let nvenc = Library::new(NVENC_LIB).map_err(|e| format!("libnvidia-encode: {e}"))?;
                let create_instance = *nvenc
                    .get(b"NvEncodeAPICreateInstance\0")
                    .map_err(|e| format!("libnvidia-encode: {e}"))?;
                Ok(Driver {
                    cuda,
                    create_instance,
                    _nvenc: nvenc,
                    contexts: Default::default(),
                    spare: Default::default(),
                })
            }
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Starts loading the CUDA driver and NVENC and making the CUDA context on
/// a thread of its own, so an encoder opened soon after finds them ready:
/// they take about 130 ms, which then mostly pass while the Vulkan device
/// starts (20 to 60 ms saved on an RTX 5090, where both wait on the GPU's
/// firmware).
/// Only on a machine with one CUDA device; with more, which one the Vulkan
/// device is isn't known yet, and the encoder makes its own as before.
pub fn prewarm() {
    let _ = std::thread::Builder::new()
        .name("ultrafast-nvenc-warm".into())
        .spawn(|| {
            let Ok(driver) = driver() else { return };
            if let Some(uuid) = driver.only_device() {
                let _ = driver.context(uuid);
            }
        });
}

/// Whether the drivers are there. (Which films the GPU can encode shows when
/// an encoder is opened.)
pub fn available() -> bool {
    driver().is_ok()
}

impl Driver {
    /// The UUID of the machine's CUDA device, if it has exactly one.
    fn only_device(&self) -> Option<[u8; 16]> {
        let cuda = &self.cuda;
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            let mut count = 0;
            cu((cuda.device_get_count)(&mut count), "cuDeviceGetCount").ok()?;
            if count != 1 {
                return None;
            }
            let mut d = 0;
            cu((cuda.device_get)(&mut d, 0), "cuDeviceGet").ok()?;
            let mut id: sys::CUuuid = zeroed();
            cu((cuda.device_get_uuid)(&mut id, d), "cuDeviceGetUuid").ok()?;
            Some(std::mem::transmute::<[std::ffi::c_char; 16], [u8; 16]>(id.bytes))
        }
    }

    /// The context for the CUDA device that is the Vulkan device `uuid`.
    fn context(&self, uuid: [u8; 16]) -> Result<sys::CUcontext, String> {
        let mut contexts = self.contexts.lock().unwrap();
        if let Some((_, c)) = contexts.iter().find(|(u, _)| *u == uuid) {
            return Ok(*c as sys::CUcontext);
        }
        let ctx = self.new_context(uuid)?;
        contexts.push((uuid, ctx as usize));
        Ok(ctx)
    }

    /// A context of its own for one encoder (kept for the next when it is
    /// done): sessions sharing a context may wait on each other's work.
    fn own_context(&self, uuid: [u8; 16]) -> Result<sys::CUcontext, String> {
        let mut spare = self.spare.lock().unwrap();
        if let Some(i) = spare.iter().position(|(u, _)| *u == uuid) {
            return Ok(spare.swap_remove(i).1 as sys::CUcontext);
        }
        drop(spare);
        self.new_context(uuid)
    }

    fn give_back(&self, uuid: [u8; 16], ctx: sys::CUcontext) {
        self.spare.lock().unwrap().push((uuid, ctx as usize));
    }

    fn new_context(&self, uuid: [u8; 16]) -> Result<sys::CUcontext, String> {
        let cuda = &self.cuda;
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            let mut count = 0;
            cu((cuda.device_get_count)(&mut count), "cuDeviceGetCount")?;
            let mut chosen = None;
            for i in 0..count {
                let mut d = 0;
                cu((cuda.device_get)(&mut d, i), "cuDeviceGet")?;
                let mut id: sys::CUuuid = zeroed();
                cu((cuda.device_get_uuid)(&mut id, d), "cuDeviceGetUuid")?;
                let bytes: [u8; 16] = std::mem::transmute(id.bytes);
                if bytes == uuid {
                    chosen = Some(d);
                }
            }
            let dev = chosen.ok_or("no CUDA device matches the Vulkan device")?;
            let mut ctx = null_mut();
            cu((cuda.ctx_create)(&mut ctx, 0, dev), "cuCtxCreate")?;
            let mut pop = null_mut();
            cu((cuda.ctx_pop)(&mut pop), "cuCtxPopCurrent")?;
            Ok(ctx)
        }
    }
}

impl Cuda {
    fn load() -> Result<Self, String> {
        // SAFETY: loading the driver library runs its initializers only.
        let lib = unsafe { Library::new(CUDA_LIB) }.map_err(|e| format!("libcuda: {e}"))?;
        Ok(Self {
            init: sym!(lib, b"cuInit\0"),
            device_get_count: sym!(lib, b"cuDeviceGetCount\0"),
            device_get: sym!(lib, b"cuDeviceGet\0"),
            device_get_uuid: sym!(lib, b"cuDeviceGetUuid\0"),
            ctx_create: sym!(lib, b"cuCtxCreate_v2\0"),
            ctx_push: sym!(lib, b"cuCtxPushCurrent_v2\0"),
            ctx_pop: sym!(lib, b"cuCtxPopCurrent_v2\0"),
            import_memory: sym!(lib, b"cuImportExternalMemory\0"),
            mapped_buffer: sym!(lib, b"cuExternalMemoryGetMappedBuffer\0"),
            destroy_memory: sym!(lib, b"cuDestroyExternalMemory\0"),
            mem_free: sym!(lib, b"cuMemFree_v2\0"),
            memcpy_2d_async: sym!(lib, b"cuMemcpy2DAsync_v2\0"),
            stream_create: sym!(lib, b"cuStreamCreate\0"),
            stream_synchronize: sym!(lib, b"cuStreamSynchronize\0"),
            stream_destroy: sym!(lib, b"cuStreamDestroy_v2\0"),
            _lib: lib,
        })
    }
}

/// CUDA_ERROR_OUT_OF_MEMORY.
const CUDA_OUT_OF_MEMORY: sys::CUresult = 2;

pub(crate) fn cu(r: sys::CUresult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!(
            "{what}: {}CUDA error {r}",
            if r == CUDA_OUT_OF_MEMORY {
                "out of GPU memory, "
            } else {
                ""
            }
        ))
    }
}

/// The process's CUDA driver and the context of `device`'s GPU (shared with
/// NVDEC).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) fn cuda_context(device: &Device) -> Result<(&'static Cuda, sys::CUcontext), String> {
    let driver = driver()?;
    Ok((&driver.cuda, driver.context(device.uuid())?))
}

/// Runs `f` with `ctx` current on this thread.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) fn in_context<T>(
    cuda: &Cuda,
    ctx: sys::CUcontext,
    f: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    // SAFETY: contexts live for the rest of the process.
    unsafe { cu((cuda.ctx_push)(ctx), "cuCtxPushCurrent")? };
    let r = f();
    let mut pop = null_mut();
    unsafe { (cuda.ctx_pop)(&mut pop) };
    r
}

/// A Vulkan buffer of `len` bytes that CUDA also sees: (buffer, imported
/// memory, its device pointer). Call with the context current.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) unsafe fn import_buffer(
    cuda: &Cuda,
    device: &Device,
    len: usize,
) -> Result<(Buffer, sys::CUexternalMemory, sys::CUdeviceptr), String> {
    let (buffer, handle, size) = device.create_exported_buffer(len).map_err(|e| e.to_string())?;
    let (memory, ptr) = unsafe { import_memory(cuda, handle, size, len)? };
    Ok((buffer, memory, ptr))
}

/// Imports memory Vulkan exported and maps its first `len` bytes (context
/// current): (memory, device pointer).
unsafe fn import_memory(
    cuda: &Cuda,
    handle: ultrafast_gpu::ExportedMemory,
    size: u64,
    len: usize,
) -> Result<(sys::CUexternalMemory, sys::CUdeviceptr), String> {
    unsafe {
        let mut desc: sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC = zeroed();
        #[cfg(not(windows))]
        {
            desc.type_ = sys::CUexternalMemoryHandleType_enum_CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
            desc.handle.fd = handle;
        }
        #[cfg(windows)]
        {
            desc.type_ = sys::CUexternalMemoryHandleType_enum_CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
            desc.handle.win32.handle = handle as *mut c_void;
        }
        desc.size = size;
        desc.flags = CUDA_DEDICATED;
        let mut memory = null_mut();
        let imported = cu((cuda.import_memory)(&mut memory, &desc), "cuImportExternalMemory");
        // CUDA keeps its own reference to Windows memory: the handle stays ours.
        #[cfg(windows)]
        CloseHandle(handle);
        imported?;
        let mut bd: sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC = zeroed();
        bd.size = len as u64;
        let mut ptr = 0;
        if let Err(e) = cu(
            (cuda.mapped_buffer)(&mut ptr, memory, &bd),
            "cuExternalMemoryGetMappedBuffer",
        ) {
            (cuda.destroy_memory)(memory);
            return Err(e);
        }
        Ok((memory, ptr))
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CloseHandle(handle: isize) -> i32;
}

/// Lets go of a buffer from [`import_buffer`] (context current).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // shared with NVDEC (Linux)
pub(crate) unsafe fn release_buffer(cuda: &Cuda, memory: sys::CUexternalMemory, ptr: sys::CUdeviceptr) {
    unsafe {
        (cuda.mem_free)(ptr);
        (cuda.destroy_memory)(memory);
    }
}

/// The NVENC sessions of this process.
///
/// The driver runs one thread for all of them, started with the first
/// session and stopped when none is left. Every 10 seconds the thread reads
/// the first session's memory, even once that session is closed (620.70.06
/// does, and crashes in libnvcuvid). So the first session closes last: when
/// its encoder is done before the others, it is kept until they are.
struct Sessions {
    /// Encoders with a session, or opening one.
    open: usize,
    /// The first session, once its encoder is done with it.
    kept: Option<Session>,
}

static SESSIONS: std::sync::Mutex<Sessions> = std::sync::Mutex::new(Sessions { open: 0, kept: None });

fn sessions() -> std::sync::MutexGuard<'static, Sessions> {
    SESSIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sessions this process may have open (ULTRAFAST_NVENC_SESSIONS; as many
/// as the driver allows). One more is refused as the driver would.
fn most_sessions() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = std::env::var("ULTRAFAST_NVENC_SESSIONS").ok();
        most.and_then(|v| v.parse().ok()).unwrap_or(usize::MAX)
    })
}

/// An encoder's place among the process's sessions.
struct Place {
    first: bool,
}

impl Place {
    /// Opens a session with `open`, which closes what it opened if it fails.
    fn take(open: impl FnOnce() -> Result<(), String>) -> Result<Place, String> {
        let mut s = sessions();
        if s.open + usize::from(s.kept.is_some()) >= most_sessions() {
            let r = sys::_NVENCSTATUS_NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY;
            nv(r, "ULTRAFAST_NVENC_SESSIONS")?;
        }
        if s.open == 0 {
            // Others wait, so that this is the first to the driver too.
            open()?;
            s.open = 1;
            return Ok(Place { first: true });
        }
        s.open += 1;
        drop(s);
        let place = Place { first: false };
        match open() {
            Ok(()) => Ok(place),
            Err(e) => {
                place.leave(None);
                Err(e)
            }
        }
    }

    /// The encoder is done with its session (None: it has none).
    fn leave(self, session: Option<Session>) {
        if self.first {
            // (Locked while it closes: the next session is a first one.)
            let mut s = sessions();
            s.open -= 1;
            if s.open > 0 {
                s.kept = session;
            } else if let Some(session) = session {
                session.close();
            }
            return;
        }
        if let Some(session) = session {
            session.close();
        }
        let mut s = sessions();
        s.open -= 1;
        if s.open == 0
            && let Some(first) = s.kept.take()
        {
            first.close();
        }
    }
}

/// A session no encoder uses any more.
struct Session {
    cuda: &'static Cuda,
    ctx: sys::CUcontext,
    session: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void) -> sys::NVENCSTATUS,
}

// SAFETY: driver handles whoever has them may use, with the context made
// current around the call.
unsafe impl Send for Session {}

impl Session {
    fn close(self) {
        // SAFETY: an encoder made the session and has let go of everything
        // it made in it; the context lives as long as the process.
        unsafe {
            if (self.cuda.ctx_push)(self.ctx) == 0 {
                (self.destroy)(self.session);
                let mut pop = null_mut();
                (self.cuda.ctx_pop)(&mut pop);
            }
        }
    }
}

/// One frame's input: the Vulkan buffer kernels write, as CUDA sees it.
struct Slot {
    buffer: Buffer,
    memory: sys::CUexternalMemory,
    ptr: sys::CUdeviceptr,
}

// SAFETY: the session and CUDA handles are used by one thread at a time
// (`&mut self`), with the context made current around every call.
unsafe impl Send for Encoder {}

/// A hardware encode session reading NV12 frames from shared GPU buffers.
pub struct Encoder {
    cuda: &'static Cuda,
    api: Box<sys::NV_ENCODE_API_FUNCTION_LIST>,
    session: *mut c_void,
    place: Option<Place>,
    ctx: sys::CUcontext,
    /// The GPU whose context this encoder owns (given back on drop), if it
    /// owns one.
    owned: Option<[u8; 16]>,
    slots: Vec<Slot>,
    /// The session's own handles of the input buffers.
    registered: Vec<sys::NV_ENC_REGISTERED_PTR>,
    /// Output buffers, one handed over with each frame and read back only
    /// once DEPTH frames are queued, so the encoder works while the GPU
    /// renders the next frames. The encoder fills them in the order they
    /// were handed over with frames in decode order: with B-frames, the
    /// buffer handed over with a frame may hold a later one.
    bitstreams: Vec<sys::NV_ENC_OUTPUT_PTR>,
    /// Output buffers handed over and not read back yet, oldest first.
    queued: std::collections::VecDeque<usize>,
    /// How many of `queued`, from the front, the encoder has frames for:
    /// all up to the last picture it took without asking for more input
    /// (B-frames wait for the reference frame after them).
    ready: usize,
    /// The inputs of frames not read back yet: (frame, mapped input).
    mapped: Vec<(u64, sys::NV_ENC_INPUT_PTR)>,
    next_bitstream: usize,
    width: u32,
    height: u32,
    pitch: u32,
    frames: u64,
    /// B-frames between reference frames, as opened.
    b_frames: u8,
    /// The QP delta of every macroblock of a key frame (empty: none), and
    /// the frames from one key frame to the next.
    key_map: Vec<i8>,
    key_every: u32,
    /// What the session is opened with, to open it again.
    opened: (Codec, f64, EncodeRate, Option<u32>),
    /// The frame the session it has started at.
    anew: u64,
    /// The session it starts anew with, being opened (see
    /// [`Encoder::prepare`]), in an encoder without input buffers.
    next: Option<std::thread::JoinHandle<Result<Encoder, String>>>,
    /// The session it had before, being closed.
    before: Option<std::thread::JoinHandle<()>>,
}

/// One encoded frame, as the encoder writes them: in decode order.
pub struct Packet<'a> {
    /// The frame's access unit (Annex B).
    pub data: &'a [u8],
    /// Which frame it is: its index in display order, counting from the
    /// first frame given to [`Encoder::encode`].
    pub frame: u64,
    /// A key (IDR) frame: decoding can start here.
    pub key: bool,
}

/// Input buffers the encoder may hold at once with `rate`: frames queued
/// before the oldest is read back, and B-frames waiting for the frame they
/// refer to. Callers cycle through at least this many slots besides their
/// own frames in flight.
pub fn frames_held(rate: &EncodeRate) -> usize {
    DEPTH + rate.b_frames as usize + 1
}

impl Encoder {
    /// Opens an encoder for `width` x `height` at `fps` with `slots` input
    /// buffers on `device`'s GPU. Odd heights are rounded up to even (4:2:0).
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        fps: f64,
        codec: Codec,
        rate: EncodeRate,
        slots: usize,
    ) -> Result<Self, String> {
        let driver = driver()?;
        let own = std::env::var("ULTRAFAST_NVENC_OWN_CTX").is_ok_and(|v| v == "1");
        let ctx = if own {
            driver.own_context(device.uuid())?
        } else {
            driver.context(device.uuid())?
        };
        // SAFETY: plain driver calls with valid out-pointers; the driver
        // and the context live for the rest of the process.
        unsafe {
            let create = driver.create_instance;
            let mut api: Box<sys::NV_ENCODE_API_FUNCTION_LIST> = Box::new(zeroed());
            api.version = FUNCTION_LIST_VER;
            nv(create(&mut *api), "NvEncodeAPICreateInstance")?;
            let split = std::env::var("ULTRAFAST_NVENC_SPLIT").ok().and_then(|v| v.parse().ok());
            let mut enc = Self {
                cuda: &driver.cuda,
                api,
                session: null_mut(),
                place: None,
                ctx,
                owned: own.then(|| device.uuid()),
                slots: Vec::new(),
                registered: Vec::new(),
                bitstreams: Vec::new(),
                queued: Default::default(),
                ready: 0,
                mapped: Vec::new(),
                next_bitstream: 0,
                width,
                height: height.next_multiple_of(2),
                pitch: width.next_multiple_of(256),
                frames: 0,
                b_frames: 0,
                key_map: Vec::new(),
                key_every: 0,
                opened: (codec, fps, rate, split),
                anew: 0,
                next: None,
                before: None,
            };
            enc.place = Some(Place::take(|| enc.open_session())?);
            for _ in 0..slots {
                enc.add_slot(device)?;
            }
            Ok(enc)
        }
    }

    /// Bytes per row of the Y and CbCr planes in the input buffers.
    pub fn pitch(&self) -> u32 {
        self.pitch
    }

    /// Rows of the Y plane (the frame height rounded up to even).
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The input buffer of slot `i`: NV12, `pitch` bytes per row.
    pub fn buffer(&self, i: usize) -> &Buffer {
        &self.slots[i].buffer
    }

    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    fn with_ctx<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        // SAFETY: the context lives as long as the encoder.
        unsafe { cu((self.cuda.ctx_push)(self.ctx), "cuCtxPushCurrent")? };
        let r = f();
        let mut pop = null_mut();
        unsafe { (self.cuda.ctx_pop)(&mut pop) };
        r
    }

    /// Opens a session as it was opened the first time, whole frames where
    /// the driver won't split them (by size, codec, settings).
    fn open_session(&mut self) -> Result<(), String> {
        let (codec, fps, rate, split) = self.opened;
        // SAFETY: the encoder's own driver calls.
        let Err(e) = (unsafe { self.open(codec, fps, rate, split) }) else {
            return Ok(());
        };
        if self.session.is_null() {
            return Err(e);
        }
        self.close_session();
        if split.is_some() {
            return Err(e);
        }
        unsafe { self.open(codec, fps, rate, Some(1)) }.inspect_err(|_| self.close_session())
    }

    /// Opens and configures the session; `split` is how many strips to
    /// encode each frame in (None: one per encoder engine).
    unsafe fn open(&mut self, codec: Codec, fps: f64, rate: EncodeRate, split: Option<u32>) -> Result<(), String> {
        let api = &*self.api;
        let mut open: sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS = zeroed();
        open.version = OPEN_SESSION_VER;
        open.deviceType = sys::_NV_ENC_DEVICE_TYPE_NV_ENC_DEVICE_TYPE_CUDA;
        open.device = self.ctx.cast();
        open.apiVersion = sys::NVENCAPI_VERSION;
        let mut session = null_mut();
        nv(
            unsafe { api.nvEncOpenEncodeSessionEx.unwrap()(&mut open, &mut session) },
            "nvEncOpenEncodeSessionEx",
        )?;
        self.session = session;
        let (codec_guid, profile) = match codec {
            Codec::H264 => (CODEC_H264, H264_HIGH),
            Codec::Hevc => (CODEC_HEVC, HEVC_MAIN),
        };
        let (preset_guid, tuning, multipass) = knobs(&rate);
        let mut preset: sys::NV_ENC_PRESET_CONFIG = zeroed();
        preset.version = PRESET_CONFIG_VER;
        preset.presetCfg.version = CONFIG_VER;
        self.call(
            unsafe { api.nvEncGetEncodePresetConfigEx.unwrap()(session, codec_guid, preset_guid, tuning, &mut preset) },
            "nvEncGetEncodePresetConfigEx",
        )?;
        let mut cfg = preset.presetCfg;
        cfg.version = CONFIG_VER;
        cfg.profileGUID = profile;
        let cap = |what: sys::NV_ENC_CAPS| -> i32 {
            let mut param: sys::NV_ENC_CAPS_PARAM = zeroed();
            param.version = CAPS_PARAM_VER;
            param.capsToQuery = what;
            let mut v = 0;
            let r = unsafe { api.nvEncGetEncodeCaps.unwrap()(session, codec_guid, &mut param, &mut v) };
            if r == sys::_NVENCSTATUS_NV_ENC_SUCCESS { v } else { 0 }
        };
        let gop = if rate.gop > 0 {
            rate.gop
        } else {
            (fps * 2.0).round().max(1.0) as u32
        };
        cfg.gopLength = gop;
        // B-frames as asked, as far as this GPU encodes them for the codec
        // (HEVC's came with Turing), the middle one of three a reference
        // for the others where it can be. Without lookahead the pattern is
        // fixed, and frames come out in decode order (see `Packet`).
        let b_frames = (rate.b_frames as i32)
            .min(cap(sys::_NV_ENC_CAPS_NV_ENC_CAPS_NUM_MAX_BFRAMES))
            .max(0) as u8;
        self.b_frames = b_frames;
        cfg.frameIntervalP = b_frames as i32 + 1;
        let b_ref = if b_frames >= 2 && cap(sys::_NV_ENC_CAPS_NV_ENC_CAPS_SUPPORT_BFRAME_REF_MODE) & 2 != 0 {
            sys::_NV_ENC_BFRAME_REF_MODE_NV_ENC_BFRAME_REF_MODE_MIDDLE
        } else {
            sys::_NV_ENC_BFRAME_REF_MODE_NV_ENC_BFRAME_REF_MODE_DISABLED
        };
        cfg.rcParams.rateControlMode = sys::_NV_ENC_PARAMS_RC_MODE_NV_ENC_PARAMS_RC_VBR;
        let bits = |b: u64| b.min(u32::MAX as u64) as u32;
        match rate.quality {
            // Constant quality: VBR with no average target, capped.
            Some(q) => {
                let q = q.clamp(1.0, 51.0);
                cfg.rcParams.averageBitRate = 0;
                cfg.rcParams.maxBitRate = bits(rate.bitrate);
                cfg.rcParams.targetQuality = q.floor() as u8;
                cfg.rcParams.targetQualityLSB = ((q - q.floor()) * 256.0) as u8;
            }
            None => {
                cfg.rcParams.averageBitRate = bits(rate.bitrate);
                cfg.rcParams.maxBitRate = bits(rate.bitrate * 2);
            }
        }
        if let Some(cap) = rate.cap {
            // Held over a quarter of a second, the first frames to half of
            // that: a second then goes over the cap by a tenth, or by a
            // third where the parts of two workers join.
            cfg.rcParams.maxBitRate = bits(cap);
            cfg.rcParams.vbvBufferSize = bits(cap / 4);
            cfg.rcParams.vbvInitialDelay = bits(cap / 8);
            // Asked to stay where the average already is: constant bitrate.
            if rate.quality.is_none() && cap <= rate.bitrate {
                cfg.rcParams.rateControlMode = sys::_NV_ENC_PARAMS_RC_MODE_NV_ENC_PARAMS_RC_CBR;
            }
        }
        if let Some(m) = multipass {
            cfg.rcParams.multiPass = m;
        }
        // No lookahead: it would hold frames back beyond the B-frames
        // `encode` waits for, and choose their pattern itself.
        cfg.rcParams.set_enableLookahead(0);
        cfg.rcParams.lookaheadDepth = 0;
        // Key frames finer than the rate control picks: a QP delta on each
        // of their macroblocks (H.264's are 16x16).
        self.key_map.clear();
        if rate.key_qp_delta != 0 && codec == Codec::H264 {
            cfg.rcParams.qpMapMode = sys::_NV_ENC_QP_MAP_MODE_NV_ENC_QP_MAP_DELTA;
            let mbs = (self.width as usize).div_ceil(16) * (self.height as usize).div_ceil(16);
            self.key_map = vec![rate.key_qp_delta; mbs];
            self.key_every = gop;
        }
        let vui = sys::NV_ENC_CONFIG_H264_VUI_PARAMETERS {
            videoSignalTypePresentFlag: 1,
            videoFormat: sys::_NV_ENC_VUI_VIDEO_FORMAT_NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED,
            videoFullRangeFlag: 0,
            colourDescriptionPresentFlag: 1,
            colourPrimaries: sys::_NV_ENC_VUI_COLOR_PRIMARIES_NV_ENC_VUI_COLOR_PRIMARIES_BT709,
            transferCharacteristics: sys::_NV_ENC_VUI_TRANSFER_CHARACTERISTIC_NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709,
            colourMatrix: sys::_NV_ENC_VUI_MATRIX_COEFFS_NV_ENC_VUI_MATRIX_COEFFS_BT709,
            ..zeroed()
        };
        match codec {
            Codec::H264 => unsafe {
                let h = &mut cfg.encodeCodecConfig.h264Config;
                h.idrPeriod = gop;
                h.set_repeatSPSPPS(1);
                h.h264VUIParameters = vui;
                h.useBFramesAsRef = b_ref;
            },
            Codec::Hevc => unsafe {
                let h = &mut cfg.encodeCodecConfig.hevcConfig;
                h.idrPeriod = gop;
                h.set_repeatSPSPPS(1);
                h.hevcVUIParameters = vui;
                h.useBFramesAsRef = b_ref;
            },
        }
        let (num, den) = if (fps - fps.round()).abs() < 1e-3 {
            (fps.round() as u32, 1)
        } else {
            ((fps * 1001.0).round() as u32, 1001)
        };
        let mut init: sys::NV_ENC_INITIALIZE_PARAMS = zeroed();
        init.version = INITIALIZE_VER;
        init.encodeGUID = codec_guid;
        init.presetGUID = preset_guid;
        init.encodeWidth = self.width;
        init.encodeHeight = self.height;
        init.darWidth = self.width;
        init.darHeight = self.height;
        init.maxEncodeWidth = self.width;
        init.maxEncodeHeight = self.height;
        init.frameRateNum = num;
        init.frameRateDen = den;
        init.enablePTD = 1;
        init.encodeConfig = &mut cfg;
        init.tuningInfo = tuning;
        // Each frame in strips, one per encoder engine (up to three): as
        // fast as the engines together, the same size and picture (on an
        // RTX 5090 a 1080x1920 frame at P4 takes 0.7 ms in three strips,
        // 1.7 ms whole). One engine, or none asked: the driver's choice.
        // (Of an HEVC frame of 193 to 256 rows, four rows of its blocks, in
        // three strips an engine reads past the end, and the driver ends the
        // program: 620.85. Two are right.)
        let strips = match split {
            Some(n) => n,
            None => {
                let engines = cap(sys::_NV_ENC_CAPS_NV_ENC_CAPS_NUM_ENCODER_ENGINES).clamp(1, 3) as u32;
                let four = codec == Codec::Hevc && self.height.div_ceil(64) == 4;
                if four { engines.min(2) } else { engines }
            }
        };
        if split.is_some() || strips >= 2 {
            init.set_splitEncodeMode(match strips {
                0 | 1 => sys::_NV_ENC_SPLIT_ENCODE_MODE_NV_ENC_SPLIT_DISABLE_MODE,
                2 => sys::_NV_ENC_SPLIT_ENCODE_MODE_NV_ENC_SPLIT_TWO_FORCED_MODE,
                _ => sys::_NV_ENC_SPLIT_ENCODE_MODE_NV_ENC_SPLIT_THREE_FORCED_MODE,
            });
        }
        self.call(
            unsafe { api.nvEncInitializeEncoder.unwrap()(session, &mut init) },
            "nvEncInitializeEncoder",
        )?;
        for _ in 0..DEPTH + b_frames as usize + 1 {
            let mut bs: sys::NV_ENC_CREATE_BITSTREAM_BUFFER = zeroed();
            bs.version = BITSTREAM_VER;
            self.call(
                unsafe { api.nvEncCreateBitstreamBuffer.unwrap()(session, &mut bs) },
                "nvEncCreateBitstreamBuffer",
            )?;
            self.bitstreams.push(bs.bitstreamBuffer);
        }
        Ok(())
    }

    unsafe fn add_slot(&mut self, device: &Device) -> Result<(), String> {
        let len = self.pitch as usize * self.height as usize * 3 / 2;
        let (buffer, handle, size) = device.create_exported_buffer(len).map_err(|e| e.to_string())?;
        let cuda = &self.cuda;
        let (memory, ptr) = self.with_ctx(|| unsafe { import_memory(cuda, handle, size, len) })?;
        // (Let go of with the encoder, also if it can't be registered.)
        self.slots.push(Slot { buffer, memory, ptr });
        let registered = self.register(ptr)?;
        self.registered.push(registered);
        Ok(())
    }

    /// The session's own handle of the input buffer at `ptr`.
    fn register(&self, ptr: sys::CUdeviceptr) -> Result<sys::NV_ENC_REGISTERED_PTR, String> {
        let mut reg: sys::NV_ENC_REGISTER_RESOURCE = zeroed();
        reg.version = REGISTER_VER;
        reg.resourceType = sys::_NV_ENC_INPUT_RESOURCE_TYPE_NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        reg.width = self.width;
        reg.height = self.height;
        reg.pitch = self.pitch;
        reg.resourceToRegister = ptr as *mut c_void;
        reg.bufferFormat = sys::_NV_ENC_BUFFER_FORMAT_NV_ENC_BUFFER_FORMAT_NV12;
        reg.bufferUsage = sys::_NV_ENC_BUFFER_USAGE_NV_ENC_INPUT_IMAGE;
        let (api, session) = (&*self.api, self.session);
        self.with_ctx(|| {
            self.call(
                unsafe { api.nvEncRegisterResource.unwrap()(session, &mut reg) },
                "nvEncRegisterResource",
            )
        })?;
        Ok(reg.registeredResource)
    }

    /// Takes back the session's handle of every input buffer, which stays.
    fn unregister(&mut self) {
        let registered = std::mem::take(&mut self.registered);
        if registered.is_empty() {
            return;
        }
        let _ = self.with_ctx(|| {
            for r in registered {
                // SAFETY: registered by this encoder in this session, once.
                unsafe { self.api.nvEncUnregisterResource.unwrap()(self.session, r) };
            }
            Ok(())
        });
    }

    /// Lets go of an input buffer no session has a handle of.
    fn release_slot(&self, s: &Slot) {
        // SAFETY: handles created by this encoder, released once.
        let _ = self.with_ctx(|| unsafe {
            (self.cuda.mem_free)(s.ptr);
            (self.cuda.destroy_memory)(s.memory);
            Ok(())
        });
    }

    /// B-frames between reference frames, as opened (the GPU may have
    /// fewer than asked for): a frame comes out at most this many frames
    /// after a later one.
    pub fn b_frames(&self) -> u8 {
        self.b_frames
    }

    /// Queues the frame in input buffer `i` (the GPU must be done writing
    /// it). Encoded frames come out through `out` in decode order, up to
    /// [`DEPTH`] frames later (and B-frames after the frame they refer to);
    /// buffer `i` stays in use until its own frame has come out (callers
    /// cycle through [`Encoder::new`]'s slots, which must number at least
    /// their frames in flight plus [`frames_held`]).
    pub fn encode(&mut self, i: usize, out: &mut dyn FnMut(Packet) -> Result<(), String>) -> Result<(), String> {
        let api = &*self.api;
        let session = self.session;
        let registered = self.registered[i];
        // (Counted from where its session started, as the first frame of a
        // session is in one that has just been opened.)
        let frame = self.frames - self.anew;
        let (w, h, pitch) = (self.width, self.height, self.pitch);
        let b = self.next_bitstream;
        let bitstream = self.bitstreams[b];
        let (mapped, held) = self.with_ctx(|| unsafe {
            let mut map: sys::NV_ENC_MAP_INPUT_RESOURCE = zeroed();
            map.version = MAP_VER;
            map.registeredResource = registered;
            self.call(
                api.nvEncMapInputResource.unwrap()(session, &mut map),
                "nvEncMapInputResource",
            )?;
            let mut pic: sys::NV_ENC_PIC_PARAMS = zeroed();
            pic.version = PIC_PARAMS_VER;
            pic.inputWidth = w;
            pic.inputHeight = h;
            pic.inputPitch = pitch;
            pic.inputBuffer = map.mappedResource;
            pic.outputBitstream = bitstream;
            pic.bufferFmt = map.mappedBufferFmt;
            pic.pictureStruct = sys::_NV_ENC_PIC_STRUCT_NV_ENC_PIC_STRUCT_FRAME;
            pic.inputTimeStamp = frame;
            pic.frameIdx = frame as u32;
            // The encoder makes every `key_every`th frame from where it
            // started a key frame.
            if !self.key_map.is_empty() && frame.is_multiple_of(self.key_every as u64) {
                pic.qpDeltaMap = self.key_map.as_ptr().cast_mut();
                pic.qpDeltaMapSize = self.key_map.len() as u32;
            }
            match api.nvEncEncodePicture.unwrap()(session, &mut pic) {
                sys::_NVENCSTATUS_NV_ENC_SUCCESS => Ok((map.mappedResource, false)),
                // A B-frame: encoded once the frame after it is.
                sys::_NVENCSTATUS_NV_ENC_ERR_NEED_MORE_INPUT => Ok((map.mappedResource, true)),
                r => {
                    api.nvEncUnmapInputResource.unwrap()(session, map.mappedResource);
                    self.call(r, "nvEncEncodePicture").map(|_| (null_mut(), false))
                }
            }
        })?;
        self.mapped.push((frame, mapped));
        self.queued.push_back(b);
        if !held {
            self.ready = self.queued.len();
        }
        self.next_bitstream = (b + 1) % self.bitstreams.len();
        self.frames += 1;
        while self.queued.len() >= DEPTH && self.ready > 0 {
            self.drain_one(out)?;
        }
        Ok(())
    }

    /// Gives out every frame it has been handed (blocks until they are
    /// encoded) without ending the stream: for a live picture, whose watcher
    /// waits for the newest frame. (B-frames still wait for the frame after
    /// them.)
    pub fn drain(&mut self, out: &mut dyn FnMut(Packet) -> Result<(), String>) -> Result<(), String> {
        while self.ready > 0 {
            self.drain_one(out)?;
        }
        Ok(())
    }

    /// Reads back the oldest output buffer the encoder has a frame for
    /// (blocks until it is done with it) and lets go of that frame's input.
    fn drain_one(&mut self, out: &mut dyn FnMut(Packet) -> Result<(), String>) -> Result<(), String> {
        if self.ready == 0 {
            return Ok(());
        }
        let Some(b) = self.queued.pop_front() else {
            return Ok(());
        };
        self.ready -= 1;
        let api = &*self.api;
        let session = self.session;
        let bitstream = self.bitstreams[b];
        let anew = self.anew;
        let (result, frame) = self.with_ctx(|| unsafe {
            let mut lock: sys::NV_ENC_LOCK_BITSTREAM = zeroed();
            lock.version = LOCK_VER;
            lock.outputBitstream = bitstream;
            let r = self.call(
                api.nvEncLockBitstream.unwrap()(session, &mut lock),
                "nvEncLockBitstream",
            );
            let frame = r.is_ok().then_some(lock.outputTimeStamp);
            let result = r.and_then(|_| {
                let bytes = std::slice::from_raw_parts(
                    lock.bitstreamBufferPtr as *const u8,
                    lock.bitstreamSizeInBytes as usize,
                );
                let w = out(Packet {
                    data: bytes,
                    frame: anew + lock.outputTimeStamp,
                    key: lock.pictureType == sys::_NV_ENC_PIC_TYPE_NV_ENC_PIC_TYPE_IDR,
                });
                api.nvEncUnlockBitstream.unwrap()(session, bitstream);
                w
            });
            Ok((result, frame))
        })?;
        // The frame this buffer holds is done; with B-frames, not
        // necessarily the one handed over with it. (If the buffer couldn't
        // be read, the encoder is dropped next and lets go of every input.)
        let done = frame.and_then(|f| self.mapped.iter().position(|&(m, _)| m == f));
        if let Some(i) = done {
            let (_, mapped) = self.mapped.remove(i);
            let _ = self.with_ctx(|| unsafe {
                api.nvEncUnmapInputResource.unwrap()(session, mapped);
                Ok(())
            });
        }
        result
    }

    /// Flushes the encoder (end of stream): the frames it still holds come
    /// out through `out`.
    pub fn finish(&mut self, out: &mut dyn FnMut(Packet) -> Result<(), String>) -> Result<(), String> {
        let api = &*self.api;
        let session = self.session;
        self.with_ctx(|| unsafe {
            let mut pic: sys::NV_ENC_PIC_PARAMS = zeroed();
            pic.version = PIC_PARAMS_VER;
            pic.encodePicFlags = sys::_NV_ENC_PIC_FLAGS_NV_ENC_PIC_FLAG_EOS as u32;
            self.call(
                api.nvEncEncodePicture.unwrap()(session, &mut pic),
                "nvEncEncodePicture (end of stream)",
            )
        })?;
        // Every frame handed over has an output now.
        self.ready = self.queued.len();
        while !self.queued.is_empty() {
            self.drain_one(out)?;
        }
        Ok(())
    }

    /// Starts anew, as an encoder just opened: the frames it holds come out
    /// through `out`, the next one is a key frame, and nothing is left of
    /// what the encoder learned from those before it.
    ///
    /// The session is another one for that: the one [`Encoder::prepare`]
    /// opened, or else its own closed and opened again. Resetting it is not
    /// enough: its rate control keeps what it saw before, which shows in some
    /// pictures only, a second into what follows.
    ///
    /// Other programs may have taken the session in between (or the GPU's
    /// memory): it is asked for until there is one, or until `wait`, told for
    /// how long, says no. An error that waiting doesn't mend comes at once.
    pub fn restart(
        &mut self,
        wait: &mut dyn FnMut(std::time::Duration) -> bool,
        out: &mut dyn FnMut(Packet) -> Result<(), String>,
    ) -> Result<(), String> {
        self.finish(out)?;
        self.anew = self.frames;
        self.next_bitstream = 0;
        if let Some(next) = self.next.take()
            && let Ok(Ok(next)) = next.join()
        {
            self.go_on_with(next);
            return Ok(());
        }
        self.wait_for_end();
        self.unregister();
        let session = self.empty_session();
        match self.place.take() {
            Some(place) => place.leave(session),
            None => {
                if let Some(session) = session {
                    session.close();
                }
            }
        }
        let since = std::time::Instant::now();
        self.place = loop {
            match Place::take(|| self.open_session()) {
                Ok(place) => break Some(place),
                Err(e) if !comes_free(&e) || !wait(since.elapsed()) => return Err(e),
                Err(_) => std::thread::sleep(ASK_AGAIN),
            }
        };
        self.register_all(&self.inputs())
    }

    /// Opens the session that [`Encoder::restart`] goes on with, on a thread
    /// of its own: opening one and closing the one before takes 36 ms (45 at
    /// 4K), which frames that come fast would wait for. Until then it is one
    /// more of the sessions the GPU allows, and of the GPU's memory. If it
    /// can't be had, starting anew opens one itself.
    pub fn prepare(&mut self) {
        if self.next.is_some() || self.before.as_ref().is_some_and(|b| !b.is_finished()) {
            return;
        }
        self.wait_for_end();
        let inputs = self.inputs();
        let mut next = Encoder {
            cuda: self.cuda,
            api: self.api.clone(),
            session: null_mut(),
            place: None,
            ctx: self.ctx,
            owned: None,
            slots: Vec::new(),
            registered: Vec::new(),
            bitstreams: Vec::new(),
            queued: Default::default(),
            ready: 0,
            mapped: Vec::new(),
            next_bitstream: 0,
            width: self.width,
            height: self.height,
            pitch: self.pitch,
            frames: 0,
            b_frames: 0,
            key_map: Vec::new(),
            key_every: 0,
            opened: self.opened,
            anew: 0,
            next: None,
            before: None,
        };
        let open = std::thread::Builder::new().name("ultrafast-nvenc-next".into());
        self.next = open
            .spawn(move || {
                next.place = Some(Place::take(|| next.open_session())?);
                next.register_all(&inputs)?;
                Ok(next)
            })
            .ok();
    }

    /// Goes on with the session of `next`; its own is closed on a thread of
    /// its own.
    fn go_on_with(&mut self, mut next: Encoder) {
        use std::mem::swap;
        swap(&mut self.session, &mut next.session);
        swap(&mut self.place, &mut next.place);
        swap(&mut self.registered, &mut next.registered);
        swap(&mut self.bitstreams, &mut next.bitstreams);
        swap(&mut self.b_frames, &mut next.b_frames);
        swap(&mut self.key_map, &mut next.key_map);
        swap(&mut self.key_every, &mut next.key_every);
        self.wait_for_end();
        let end = std::thread::Builder::new().name("ultrafast-nvenc-end".into());
        self.before = end.spawn(move || drop(next)).ok();
    }

    /// Waits until the session it had before is closed.
    fn wait_for_end(&mut self) {
        if let Some(before) = self.before.take() {
            let _ = before.join();
        }
    }

    /// The input buffers, as CUDA sees them.
    fn inputs(&self) -> Vec<sys::CUdeviceptr> {
        self.slots.iter().map(|s| s.ptr).collect()
    }

    /// Makes the session's own handles of the input buffers at `inputs`.
    fn register_all(&mut self, inputs: &[sys::CUdeviceptr]) -> Result<(), String> {
        for ptr in inputs {
            let registered = self.register(*ptr)?;
            self.registered.push(registered);
        }
        Ok(())
    }

    /// The session without its output buffers, to be closed (None: there is
    /// none).
    fn empty_session(&mut self) -> Option<Session> {
        let bitstreams = std::mem::take(&mut self.bitstreams);
        let session = std::mem::replace(&mut self.session, null_mut());
        if session.is_null() {
            return None;
        }
        let _ = self.with_ctx(|| {
            for b in bitstreams {
                // SAFETY: made by this encoder in this session, destroyed
                // once.
                unsafe { self.api.nvEncDestroyBitstreamBuffer.unwrap()(session, b) };
            }
            Ok(())
        });
        Some(Session {
            cuda: self.cuda,
            ctx: self.ctx,
            session,
            destroy: self.api.nvEncDestroyEncoder.unwrap(),
        })
    }

    /// Ends a session that failed to open, so it can be opened again.
    fn close_session(&mut self) {
        if let Some(session) = self.empty_session() {
            session.close();
        }
    }

    fn call(&self, r: sys::NVENCSTATUS, what: &str) -> Result<(), String> {
        if r == sys::_NVENCSTATUS_NV_ENC_SUCCESS {
            return Ok(());
        }
        let detail = if self.session.is_null() {
            String::new()
        } else {
            // SAFETY: returns a static string owned by the session.
            unsafe {
                let p = self.api.nvEncGetLastErrorString.unwrap()(self.session);
                if p.is_null() {
                    String::new()
                } else {
                    format!(": {}", std::ffi::CStr::from_ptr(p).to_string_lossy())
                }
            }
        };
        Err(format!("{what}: {}NVENC error {r}{detail}", full(r)))
    }
}

/// What an error says when the GPU's memory is full.
const NO_MEMORY: &str = "out of GPU memory, ";
/// What an error says when as many sessions are open as the driver allows:
/// those of all programs together (12 on a GeForce with driver 620).
const NONE_FREE: &str = "every encoder the GPU allows is in use (all programs together), ";

/// Says so of the statuses NVENC gives when the GPU is full, and when it has
/// no encoder left.
fn full(r: sys::NVENCSTATUS) -> &'static str {
    match r {
        sys::_NVENCSTATUS_NV_ENC_ERR_OUT_OF_MEMORY => NO_MEMORY,
        sys::_NVENCSTATUS_NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY => NONE_FREE,
        _ => "",
    }
}

/// Whether an error is that every encoder the GPU allows is in use.
pub fn none_free(e: &str) -> bool {
    e.contains(NONE_FREE)
}

/// Whether what an error says is missing may come free again by itself.
fn comes_free(e: &str) -> bool {
    none_free(e) || e.contains(NO_MEMORY)
}

fn nv(r: sys::NVENCSTATUS, what: &str) -> Result<(), String> {
    if r == sys::_NVENCSTATUS_NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(format!("{what}: {}NVENC error {r}", full(r)))
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // The session it would have gone on with, and the one it had before.
        if let Some(next) = self.next.take() {
            drop(next.join());
        }
        self.wait_for_end();
        // The frames it was stopped with, then what they were in.
        let mapped = std::mem::take(&mut self.mapped);
        if !self.session.is_null() && !mapped.is_empty() {
            let _ = self.with_ctx(|| {
                for (_, mapped) in mapped {
                    // SAFETY: mapped by this encoder, unmapped once.
                    unsafe { self.api.nvEncUnmapInputResource.unwrap()(self.session, mapped) };
                }
                Ok(())
            });
        }
        self.unregister();
        let slots = std::mem::take(&mut self.slots);
        for s in &slots {
            self.release_slot(s);
        }
        match (self.place.take(), self.empty_session()) {
            (Some(place), session) => place.leave(session),
            (None, Some(session)) => session.close(),
            (None, None) => {}
        }
        // The context outlives the encoder: the process's, or this
        // encoder's own, kept for the next one.
        if let (Some(uuid), Ok(driver)) = (self.owned, driver()) {
            driver.give_back(uuid, self.ctx);
        }
        // The Vulkan buffers go last: CUDA no longer maps them.
        drop(slots);
    }
}
