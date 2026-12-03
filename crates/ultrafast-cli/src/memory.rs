//! Stops the program before it takes too much of the computer's memory while
//! it works with packs: a stranger's pack may ask for more than there is, and
//! a computer whose memory is full stands still and ends other programs first.
//! Films without packs run as they always have: nothing is watched.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};
use std::time::Duration;
use ultrafast_gpu::HostMemory;
use ultrafast_graph::pack;

/// Less than this share of the memory left is too little.
const LEFT: u64 = 16;
/// What this program must hold of it, at least, to be the one to stop then.
const OWN: u64 = 8;
/// What it may always take.
const ENOUGH: u64 = 768 << 20;
/// What it may take, in megabytes, said by whoever runs it.
const MOST_VAR: &str = "ULTRAFAST_PACK_MEMORY_MB";

/// What it may hold while it works with packs.
static MOST: AtomicU64 = AtomicU64::new(u64::MAX);

/// Watches this program's memory whenever it works with packs.
pub fn for_packs() {
    pack::when_used(watch);
}

/// It begins to work with packs.
fn watch() {
    let Some(m) = ultrafast_gpu::host_memory() else { return };
    let own = ultrafast_gpu::held_memory().unwrap_or(0);
    let said = std::env::var(MOST_VAR).ok().and_then(|v| v.trim().parse().ok());
    // (What it held before it ever did: what it has taken since is no reason
    // to let it take more.)
    static FIRST: OnceLock<u64> = OnceLock::new();
    let first = *FIRST.get_or_init(|| own);
    MOST.store(most(m, own, first, said), Ordering::Relaxed);
    look();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("memory".into()).spawn(watching);
    });
}

/// What it may hold: what was said, or what it held at `first` and half of
/// what is free but for what it has taken since.
fn most(m: HostMemory, own: u64, first: u64, said: Option<u64>) -> u64 {
    match said {
        Some(mb) => mb << 20,
        None => first + ((m.free + own.saturating_sub(first)) / 2).max(ENOUGH),
    }
}

fn watching() {
    while let Some(close) = look() {
        // (Memory fills by a few GB a second at most.)
        std::thread::sleep(Duration::from_millis(if close { 20 } else { 100 }));
    }
}

/// Stops if it must. Whether it is near that (None: not known here).
fn look() -> Option<bool> {
    if !pack::any_in_use() {
        return Some(false);
    }
    let m = ultrafast_gpu::host_memory()?;
    let own = ultrafast_gpu::held_memory().unwrap_or(0);
    let most = MOST.load(Ordering::Relaxed);
    if let Some(why) = too_much(m, own, most)
        && pack::any_in_use()
    {
        stop(&why);
    }
    Some(own > most / 4 || m.free < m.total / 4)
}

/// Why a program that holds `own` should stop.
fn too_much(m: HostMemory, own: u64, most: u64) -> Option<String> {
    let gb = |b: u64| format!("{:.1} GB", b as f64 / (1u64 << 30) as f64);
    if own > most {
        return Some(format!(
            "this program holds {}, and while a film uses packs it may hold {} (what it held and half of what was free when it began; {MOST_VAR} \
             says how many megabytes, if the film is meant to be this large)",
            gb(own),
            gb(most)
        ));
    }
    (m.free < m.total / LEFT && own > m.total / OWN).then(|| {
        format!(
            "this program holds {}, and only {} of the computer's {} are left",
            gb(own),
            gb(m.free),
            gb(m.total)
        )
    })
}

fn stop(why: &str) -> ! {
    let said = format!(
        "stopped before the computer runs out of memory: {why}. A pack's part can be larger than it looks: draw smaller (--size), with fewer \
         --workers, or leave parts out to find the one. Nothing half-written is left behind"
    );
    // Programs this one started (ffmpeg) end with it: on their own they would
    // make a file of what they were given.
    end(&children());
    ultrafast_live::unfinished::take_away_then(|| {
        end(&children());
        eprintln!("\nError: {said}");
        ultrafast_mcp::rpc::fail_running(&said);
        // (At once: other threads are still asking for memory.)
        #[cfg(unix)]
        unsafe {
            libc::_exit(1)
        }
        #[cfg(not(unix))]
        std::process::exit(1)
    })
}

/// The programs this one started (Linux, the only place that is watched).
fn children() -> Vec<i32> {
    let own = std::process::id().to_string();
    let parent = |dir: &std::path::Path| {
        let stat = std::fs::read_to_string(dir.join("stat")).ok()?;
        // (Its name, in brackets, may hold anything.)
        Some(stat.rsplit(')').next()?.split_whitespace().nth(1)?.to_string())
    };
    let all = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    let id = |f: &std::fs::DirEntry| f.file_name().to_string_lossy().parse::<i32>().ok();
    all.filter_map(|f| id(&f).filter(|_| parent(&f.path()).as_deref() == Some(&own))).collect()
}

/// Ends them, and waits (not long) until they are gone.
#[cfg(unix)]
fn end(programs: &[i32]) {
    for id in programs {
        // SAFETY: a signal to a child of this process.
        unsafe { libc::kill(*id, libc::SIGKILL) };
    }
    // SAFETY: a wait for a child of this process, which may be gone already.
    let gone = |id: &i32| unsafe { libc::waitpid(*id, std::ptr::null_mut(), libc::WNOHANG) } != 0;
    for _ in 0..100 {
        if programs.iter().all(gone) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(not(unix))]
fn end(_: &[i32]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn what_it_started_ends_with_it() {
        let mut child = std::process::Command::new("sleep").arg("60").spawn().unwrap();
        let id = child.id() as i32;
        assert!(children().contains(&id));
        end(&[id]);
        assert!(!children().contains(&id));
        let _ = child.wait();
    }

    /// The program itself, which keeps what it took each time.
    #[cfg(target_os = "linux")]
    #[test]
    fn beginning_again_and_again_allows_no_more() {
        let room = || ultrafast_gpu::host_memory().unwrap().free + ultrafast_gpu::held_memory().unwrap();
        // What it may hold, and what there is but for other programs: they take
        // and give back meanwhile, so just before and just after.
        let begin = || {
            let before = room();
            watch();
            let after = room();
            (MOST.load(Ordering::Relaxed), before.min(after), before.max(after))
        };
        let (most, least, _) = begin();
        let mut kept = Vec::new();
        for n in 1..=8 {
            kept.push(vec![1u8; 24 << 20]);
            let (now, _, room) = begin();
            let others = room.saturating_sub(least) / 2;
            assert!(now <= most + others + (40 << 20), "{n}: {now} after {most}, {others} of it from other programs");
        }
    }

    #[test]
    fn it_takes_half_of_what_is_free_and_leaves_the_computer_some() {
        let gb = |n: u64| n << 30;
        let m = |free: u64| HostMemory { total: gb(48), free };
        // What it holds and half of what is free, or what was said.
        assert_eq!(most(m(gb(30)), gb(1), gb(1), None), gb(16));
        assert_eq!(most(m(0), gb(1), gb(1), None), gb(1) + ENOUGH);
        assert_eq!(most(m(gb(30)), gb(1), gb(1), Some(200)), 200 << 20);
        // What it has taken since the first time raises nothing, however
        // often it begins anew; what others give back does.
        for kept in [0, 4, 8, 14] {
            assert_eq!(most(m(gb(30 - kept)), gb(1 + kept), gb(1), None), gb(16), "{kept}");
        }
        assert_eq!(most(m(gb(40)), gb(1), gb(1), None), gb(21));
        assert_eq!(most(m(gb(30)), gb(1) / 2, gb(1), None), gb(16), "it holds less than at first");
        let stops = |free: u64, own: u64, most: u64| too_much(m(free), own, most);
        assert_eq!(stops(gb(20), gb(15), gb(16)), None);
        assert!(stops(gb(19), gb(17), gb(16)).unwrap().contains("it may hold 16.0 GB"));
        // Others may have filled the rest since: it stops if it holds much.
        assert!(stops(gb(2), gb(15), gb(16)).unwrap().contains("only 2.0 GB"));
        assert_eq!(stops(gb(2), gb(3), gb(16)), None, "another program filled it");
        // A small computer, or a container.
        let small = HostMemory { total: gb(4), free: gb(4) / 20 };
        assert!(too_much(small, gb(3), gb(8)).is_some() && too_much(small, gb(4) / 10, gb(8)).is_none());
    }
}
