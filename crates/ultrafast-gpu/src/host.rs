//! The computer's own memory, which a program should stop before it has used
//! up. (What a driver that runs on the CPU sets aside for pictures says little:
//! it uses what it draws in, a small part of it.)

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Memory in bytes: all there is to this process, what is free of it, and how
/// much the computer can still put elsewhere when it is full (swap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    pub total: u64,
    pub free: u64,
    pub swap: u64,
}

/// The computer's memory as this process may use it (a container's limit is
/// its limit, and so is [`allow_memory`]'s). None where this isn't known
/// (other systems than Linux and macOS).
pub fn host_memory() -> Option<HostMemory> {
    #[cfg(target_os = "macos")]
    let m = mac::host()?;
    #[cfg(not(target_os = "macos"))]
    let m = host_memory_in(std::path::Path::new("/"))?;
    Some(match ALLOWED.load(Ordering::Relaxed) {
        0 => m,
        allowed => m.within(allowed, held_memory().unwrap_or(0)),
    })
}

/// What this process may use, if someone said so (0: all there is).
static ALLOWED: AtomicU64 = AtomicU64::new(0);

/// This process may use so many bytes of memory, as if the computer had no
/// more.
pub fn allow_memory(bytes: u64) {
    ALLOWED.store(bytes, Ordering::Relaxed);
}

impl HostMemory {
    /// As if there were `allowed` in all, of which `held` is used.
    fn within(self, allowed: u64, held: u64) -> HostMemory {
        HostMemory {
            total: self.total.min(allowed),
            free: self.free.min(allowed.saturating_sub(held)),
            swap: 0,
        }
    }
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
fn host_memory_in(root: &std::path::Path) -> Option<HostMemory> {
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok();
    let info = read(root.join("proc/meminfo"))?;
    let mut m = HostMemory {
        total: kilobytes(&info, "MemTotal:")?,
        free: kilobytes(&info, "MemAvailable:")?,
        swap: kilobytes(&info, "SwapFree:").unwrap_or(0),
    };
    // Its control groups, from its own up.
    let top = root.join("sys/fs/cgroup");
    let groups = read(root.join("proc/self/cgroup")).unwrap_or_default();
    if let Some(own) = groups.lines().find_map(|l| l.strip_prefix("0::")) {
        let mut dir = top.join(own.trim_start_matches('/'));
        while dir.starts_with(&top) {
            let number = |f: &str| read(dir.join(f)).and_then(|s| s.trim().parse::<u64>().ok());
            if let (Some(max), Some(used)) = (number("memory.max"), number("memory.current")) {
                // (Files kept in memory make room when it is needed.)
                let stat = read(dir.join("memory.stat")).unwrap_or_default();
                let cached = ["active_file", "inactive_file"]
                    .map(|k| plain(&stat, k))
                    .iter()
                    .sum::<u64>();
                m.total = m.total.min(max);
                m.free = m.free.min(max.saturating_sub(used.saturating_sub(cached)));
            }
            if let (Some(max), Some(used)) = (number("memory.swap.max"), number("memory.swap.current")) {
                m.swap = m.swap.min(max.saturating_sub(used));
            }
            if !dir.pop() {
                break;
            }
        }
    }
    // (Those of the older kind: a container sees its own at the top.)
    let old = top.join("memory");
    let number = |f: &str| read(old.join(f)).and_then(|s| s.trim().parse::<u64>().ok());
    if let (Some(max), Some(used)) = (number("memory.limit_in_bytes"), number("memory.usage_in_bytes")) {
        let stat = read(old.join("memory.stat")).unwrap_or_default();
        let cached = ["total_active_file", "total_inactive_file"];
        let cached = cached.map(|k| plain(&stat, k)).iter().sum::<u64>();
        m.total = m.total.min(max);
        m.free = m.free.min(max.saturating_sub(used.saturating_sub(cached)));
    }
    Some(m)
}

/// What this process holds in memory (None where this isn't known).
pub fn held_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    return mac::held();
    #[cfg(not(target_os = "macos"))]
    kilobytes(&std::fs::read_to_string("/proc/self/status").ok()?, "VmRSS:")
}

/// `KEY   123 kB`, in bytes.
fn kilobytes(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix(key))?;
    line.trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()
        .map(|n| n << 10)
}

/// `key 123`.
fn plain(text: &str, key: &str) -> u64 {
    let line = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(' '));
    line.and_then(|n| n.trim().parse().ok()).unwrap_or(0)
}

/// On macOS: what is free, or only keeps files and what programs can do
/// without. (Compiled, but not run on a Mac yet.)
#[cfg(target_os = "macos")]
mod mac {
    use super::HostMemory;

    pub fn host() -> Option<HostMemory> {
        let mut total = 0u64;
        let mut size = std::mem::size_of::<u64>();
        // SAFETY: the name ends in 0, and `size` bytes of `total` may be written.
        let read = unsafe {
            let to = (&raw mut total).cast();
            libc::sysctlbyname(c"hw.memsize".as_ptr(), to, &mut size, std::ptr::null_mut(), 0)
        };
        // SAFETY: plain numbers.
        let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `count` says how much of `vm` may be written.
        #[allow(deprecated)]
        let asked = unsafe {
            let to = (&raw mut vm).cast();
            libc::host_statistics64(libc::mach_host_self(), libc::HOST_VM_INFO64, to, &mut count)
        };
        if read != 0 || asked != libc::KERN_SUCCESS || total == 0 {
            return None;
        }
        // SAFETY: asks for one number.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as u64;
        let (free, files, spare) = (vm.free_count, vm.external_page_count, vm.purgeable_count);
        let free = (free as u64 + files as u64 + spare as u64) * page;
        // (It writes what doesn't fit to files as large as it needs.)
        Some(HostMemory {
            total,
            free: free.min(total),
            swap: total,
        })
    }

    pub fn held() -> Option<u64> {
        // SAFETY: plain numbers.
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is of the kind that is asked for.
        let asked = unsafe {
            let to = (&raw mut info).cast::<libc::rusage_info_t>();
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, to)
        };
        (asked == 0).then_some(info.ri_phys_footprint)
    }
}

static HALT: Mutex<Option<String>> = Mutex::new(None);
/// (Asked for every allocation.)
static HALTED: AtomicBool = AtomicBool::new(false);

static MINDED: AtomicBool = AtomicBool::new(false);

/// Whether what is drawn from here on may be told to stop. (A driver that runs
/// on the CPU gets it in small pieces then: it takes the memory it was given
/// only as it draws, and what it was told to draw can't be taken back.)
pub fn mind(on: bool) {
    MINDED.store(on, Ordering::SeqCst);
}

pub(crate) fn minded() -> bool {
    MINDED.load(Ordering::Relaxed)
}

static PIECE: AtomicU64 = AtomicU64::new(u64::MAX);
static TAKEN: AtomicU64 = AtomicU64::new(0);
static LOOK: OnceLock<fn(u64)> = OnceLock::new();

/// The memory is looked at (see [`when_taken`]) whenever some `bytes` more of
/// it were taken by what is drawn from here on. (A driver that runs on the CPU
/// draws so far first: pictures take their memory when they are drawn in for
/// the first time.)
pub fn look_every(bytes: u64) {
    PIECE.store(bytes, Ordering::SeqCst);
}

/// `look` looks at the memory, and may [`halt`] what takes it: so many bytes
/// are taken next, at once.
pub fn when_taken(look: fn(u64)) {
    let _ = LOOK.set(look);
}

static LIMIT: OnceLock<fn() -> Option<(u64, u64)>> = OnceLock::new();

/// `limit` says what this program holds and may hold, in bytes, while a film
/// is held to a limit of memory (one with packs), and None otherwise: near it,
/// what is drawn keeps less from one frame to the next.
pub fn when_limited(limit: fn() -> Option<(u64, u64)>) {
    let _ = LIMIT.set(limit);
}

/// What this program holds and may hold, in bytes, while a film is held to a
/// limit of memory (see [`when_limited`]).
pub fn memory_limit() -> Option<(u64, u64)> {
    LIMIT.get().and_then(|limit| limit())
}

pub(crate) fn piece() -> u64 {
    PIECE.load(Ordering::Relaxed)
}

/// So many bytes are taken.
pub(crate) fn taking(bytes: u64) {
    if TAKEN.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes) > piece() {
        look(bytes);
    }
}

pub(crate) fn look(next: u64) {
    TAKEN.store(0, Ordering::Relaxed);
    if let Some(look) = LOOK.get() {
        look(next);
    }
}

static PIXELS: AtomicU64 = AtomicU64::new(0);

/// A picture of so many pixels is drawn.
pub fn drawing(pixels: u64) {
    PIXELS.fetch_max(pixels, Ordering::Relaxed);
}

/// The pixels of the largest picture drawn since this was last asked `anew`.
pub fn largest_drawn(anew: bool) -> u64 {
    match anew {
        true => PIXELS.swap(0, Ordering::Relaxed),
        false => PIXELS.load(Ordering::Relaxed),
    }
}

/// Nothing more is given to what is being drawn, because of `why`: what asks
/// for memory or a kernel fails with it, until [`go_on`].
pub fn halt(why: &str) {
    *halt_reason() = Some(why.to_string());
    HALTED.store(true, Ordering::SeqCst);
}

/// What is drawn next gets what it asks for again.
pub fn go_on() {
    HALTED.store(false, Ordering::SeqCst);
    *halt_reason() = None;
}

/// Why nothing more is given (see [`halt`]).
pub fn halted() -> Option<String> {
    if !HALTED.load(Ordering::SeqCst) {
        return None;
    }
    halt_reason().clone()
}

/// An error if nothing more is given (see [`halt`]). Asked by whatever makes a
/// lot out of little, again and again while it does.
pub fn may_go_on() -> Result<(), crate::GpuError> {
    if ASKED.load(Ordering::Relaxed) && stops_here() {
        return Err(crate::GpuError::Halted(LEFT_ROOM.into()));
    }
    if STOPPING.load(Ordering::Relaxed) {
        wait_while_one_lets_go();
    }
    match halted() {
        Some(why) => Err(crate::GpuError::Halted(why)),
        None => Ok(()),
    }
}

thread_local! {
    /// This thread draws for one of several workers (see [`one_of_several`]).
    static ONE_OF_SEVERAL: Cell<bool> = const { Cell::new(false) };
}

/// How many threads draw for one of several workers.
static SEVERAL: AtomicUsize = AtomicUsize::new(0);
/// One of them was asked to stop, and none has yet.
static ASKED: AtomicBool = AtomicBool::new(false);
/// One of them stopped, and lets go of what it held (see [`let_go_of`]).
static STOPPING: AtomicBool = AtomicBool::new(false);

/// Why one of several workers stopped (see [`stop_one`]).
pub const LEFT_ROOM: &str =
    "one worker stopped to leave the others room: a film with packs had taken nearly all the memory it may";

/// This thread draws, from here on, for one of several workers that share the
/// work (or no longer): one of them may be told to stop alone while the others
/// go on (see [`stop_one`]).
pub fn one_of_several(on: bool) {
    ONE_OF_SEVERAL.with(|c| match (c.replace(on), on) {
        (false, true) => {
            SEVERAL.fetch_add(1, Ordering::SeqCst);
        }
        (true, false) => {
            SEVERAL.fetch_sub(1, Ordering::SeqCst);
        }
        _ => {}
    });
}

/// How many threads draw for one of several workers.
pub fn several() -> usize {
    SEVERAL.load(Ordering::SeqCst)
}

/// One of the workers (whichever asks first for memory, or whether to go on)
/// stops with [`LEFT_ROOM`] and lets go of what it holds, and the others go on.
/// False when fewer than two draw, or one was asked already and has not stopped.
pub fn stop_one() -> bool {
    several() > 1
        && ASKED
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
}

/// Whether one was asked to stop and has not yet.
pub fn stop_asked() -> bool {
    ASKED.load(Ordering::SeqCst)
}

/// Whether this thread is the one that stops. (Never the last that draws: then
/// the asking is let go of.)
fn stops_here() -> bool {
    if !ONE_OF_SEVERAL.with(Cell::get) {
        return false;
    }
    if several() < 2 {
        ASKED.store(false, Ordering::SeqCst);
        return false;
    }
    let taken = ASKED
        .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok();
    if taken {
        STOPPING.store(true, Ordering::SeqCst);
        one_of_several(false);
    }
    taken
}

/// The worker that stopped has let go of what it held: the others go on.
pub fn let_go_of() {
    STOPPING.store(false, Ordering::SeqCst);
}

/// The other workers take nothing more meanwhile, so what is let go of is
/// room (two seconds at most: then they go on anyway).
fn wait_while_one_lets_go() {
    if !ONE_OF_SEVERAL.with(Cell::get) {
        return;
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while STOPPING.load(Ordering::SeqCst) {
        if std::time::Instant::now() > until {
            STOPPING.store(false, Ordering::SeqCst);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

fn halt_reason() -> MutexGuard<'static, Option<String>> {
    HALT.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_of_several_stops_and_the_others_go_on() {
        let (go, gone) = (std::sync::Barrier::new(3), std::sync::Barrier::new(3));
        let answers = std::thread::scope(|s| {
            let worker = || {
                one_of_several(true);
                go.wait();
                gone.wait();
                // (Each asks again and again, as a worker does while it draws.)
                let stopped = (0..1000).any(|_| may_go_on().is_err());
                let still = ONE_OF_SEVERAL.with(Cell::get);
                if stopped {
                    // (The other waited for this meanwhile.)
                    let_go_of();
                }
                one_of_several(false);
                (stopped, still)
            };
            let all = [s.spawn(worker), s.spawn(worker)];
            go.wait();
            assert_eq!(several(), 2);
            assert!(stop_one() && stop_asked());
            assert!(!stop_one(), "one at a time");
            gone.wait();
            all.map(|t| t.join().unwrap())
        });
        // The one that stopped is no longer one of several; the other is till it ends.
        let mut answers = answers.to_vec();
        answers.sort();
        assert_eq!(answers, [(false, true), (true, false)]);
        assert!(!stop_asked() && several() == 0);
        // Alone, or not a worker: nothing stops.
        assert!(!stop_one());
        one_of_several(true);
        assert!(!stop_one() && may_go_on().is_ok());
        one_of_several(false);
        assert!(may_go_on().is_ok());
        assert!(LEFT_ROOM.contains("stopped"));
    }

    #[test]
    fn a_containers_limit_is_the_limit() {
        let root = std::env::temp_dir().join(format!("ultrafast-host-{}", std::process::id()));
        let write = |at: &str, text: &str| {
            let p = root.join(at);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        write(
            "proc/meminfo",
            "MemTotal:       64000000 kB\nMemFree:  1 kB\nMemAvailable:   32000000 kB\nSwapFree:  8000000 kB\n",
        );
        let whole = HostMemory {
            total: 64_000_000 << 10,
            free: 32_000_000 << 10,
            swap: 8_000_000 << 10,
        };
        assert_eq!(host_memory_in(&root), Some(whole));
        // What someone said it may use is all there is.
        let some = whole.within(5_000_000_000, 2_000_000_000);
        assert_eq!((some.total, some.free, some.swap), (5_000_000_000, 3_000_000_000, 0));
        assert_eq!(whole.within(u64::MAX, 1), HostMemory { swap: 0, ..whole });
        assert_eq!(whole.within(1_000, 2_000).free, 0);
        // A group inside one with a limit, part of which is only cached files.
        write("proc/self/cgroup", "0::/a.slice/b.service\n");
        write("sys/fs/cgroup/a.slice/b.service/memory.max", "max\n");
        write("sys/fs/cgroup/a.slice/b.service/memory.current", "5000\n");
        write("sys/fs/cgroup/a.slice/memory.max", "1000000\n");
        write("sys/fs/cgroup/a.slice/memory.current", "900000\n");
        write(
            "sys/fs/cgroup/a.slice/memory.stat",
            "anon 5\nactive_file 100000\ninactive_file 50000\n",
        );
        write("sys/fs/cgroup/a.slice/b.service/memory.swap.max", "max\n");
        write("sys/fs/cgroup/a.slice/memory.swap.max", "700000\n");
        write("sys/fs/cgroup/a.slice/memory.swap.current", "100000\n");
        let m = host_memory_in(&root).unwrap();
        assert_eq!((m.total, m.free, m.swap), (1_000_000, 250_000, 600_000));
        // A container of the older kind.
        std::fs::remove_dir_all(root.join("sys")).unwrap();
        write("proc/self/cgroup", "9:memory:/docker/abc\n0::/system.slice\n");
        write("sys/fs/cgroup/memory/memory.limit_in_bytes", "2000000\n");
        write("sys/fs/cgroup/memory/memory.usage_in_bytes", "1500000\n");
        write(
            "sys/fs/cgroup/memory/memory.stat",
            "total_inactive_file 300000\ntotal_active_file 100000\n",
        );
        let m = host_memory_in(&root).unwrap();
        assert_eq!((m.total, m.free), (2_000_000, 900_000));
        write("sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n");
        assert_eq!(host_memory_in(&root), Some(whole), "no limit");
        std::fs::remove_dir_all(&root).unwrap();
        #[cfg(target_os = "linux")]
        {
            let m = host_memory().unwrap();
            assert!(m.total > 0 && m.free <= m.total);
            assert!(held_memory().unwrap() > 1 << 20);
        }
    }
}
