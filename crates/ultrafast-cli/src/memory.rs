//! Stops the program before the computer runs out of memory while it works
//! with packs: a stranger's pack may ask for more than there is, and a
//! computer whose memory is full stands still and ends other programs first.
//! Films without packs run as they always have: nothing is watched.

use std::sync::Once;
use std::time::Duration;
use ultrafast_gpu::HostMemory;
use ultrafast_graph::pack;

/// Less than this share of the memory left is too little.
const LEFT: u64 = 16;
/// What this program must hold of it, at least, to be the one to stop.
const OWN: u64 = 8;

/// Watches the computer's memory whenever the program works with packs.
pub fn for_packs() {
    pack::when_used(watch);
}

fn watch() {
    if ultrafast_gpu::host_memory().is_none() || std::env::var_os("ULTRAFAST_NO_MEMORY_WATCH").is_some() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("memory".into()).spawn(watching);
    });
}

fn watching() {
    loop {
        // (Memory fills by a few GB a second at most.)
        let mut pause = 200;
        if pack::any_in_use() {
            let Some(m) = ultrafast_gpu::host_memory() else { return };
            let own = ultrafast_gpu::held_memory().unwrap_or(0);
            if too_full(m, own) && pack::any_in_use() {
                stop(m, own);
            }
            if m.free < m.total / 4 {
                pause = 25;
            }
        }
        std::thread::sleep(Duration::from_millis(pause));
    }
}

/// Whether so little is left that a program holding `own` should stop.
fn too_full(m: HostMemory, own: u64) -> bool {
    m.free < m.total / LEFT && own > m.total / OWN
}

fn stop(m: HostMemory, own: u64) -> ! {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let said = format!(
        "stopped before the computer runs out of memory: this program holds {:.1} GB, and {:.1} of {:.1} GB are left. \
         The film uses packs, and a pack's part can be larger than it looks: draw smaller (--size), with fewer --workers, \
         or leave parts out to find the one. Nothing half-written is left behind",
        gb(own),
        gb(m.free),
        gb(m.total)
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

    #[test]
    fn only_a_large_program_stops_and_only_when_little_is_left() {
        let gb = |n: u64| n << 30;
        let m = |free: u64| HostMemory { total: gb(48), free };
        assert!(too_full(m(gb(1)), gb(20)));
        assert!(!too_full(m(gb(1)), gb(2)), "another program filled it");
        assert!(!too_full(m(gb(4)), gb(40)), "there is room");
        // A small computer, or a container.
        let small = HostMemory { total: gb(4), free: gb(4) / 20 };
        assert!(too_full(small, gb(3)) && !too_full(small, gb(4) / 10));
    }
}
