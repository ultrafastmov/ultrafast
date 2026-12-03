//! Stops the program before the computer runs out of memory while it works
//! with packs: a stranger's pack may ask for more than there is, and a
//! computer whose memory is full stands still and ends other programs first.
//! Films without packs run as they always have: nothing is watched.

use std::sync::Once;
use std::time::Duration;
use ultrafast_gpu::HostMemory;
use ultrafast_graph::pack;

/// Less than this share of the memory left is too little.
const LEFT: u64 = 24;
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
    ultrafast_live::unfinished::take_away_then(|| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_large_program_stops_and_only_when_little_is_left() {
        let gb = |n: u64| n << 30;
        let m = |free: u64| HostMemory { total: gb(48), free };
        assert!(too_full(m(gb(1)), gb(20)));
        assert!(!too_full(m(gb(1)), gb(2)), "another program filled it");
        assert!(!too_full(m(gb(4)), gb(40)), "there is room");
        // A small computer, or a container.
        let small = HostMemory { total: gb(4), free: gb(4) / 30 };
        assert!(too_full(small, gb(3)) && !too_full(small, gb(4) / 10));
    }
}
