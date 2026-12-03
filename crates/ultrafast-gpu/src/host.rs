//! The computer's own memory: what a driver that runs on the CPU draws in,
//! and what a program should stop before it has used up.

/// Memory in bytes: all there is to this process, and what is free of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    pub total: u64,
    pub free: u64,
}

/// The computer's memory as this process may use it (a container's limit is
/// its limit). None where this isn't known (other systems than Linux).
pub fn host_memory() -> Option<HostMemory> {
    let root = std::path::Path::new("/");
    host_memory_in(root)
}

fn host_memory_in(root: &std::path::Path) -> Option<HostMemory> {
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok();
    let info = read(root.join("proc/meminfo"))?;
    let mut m = HostMemory {
        total: kilobytes(&info, "MemTotal:")?,
        free: kilobytes(&info, "MemAvailable:")?,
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
                let cached = ["active_file", "inactive_file"].map(|k| plain(&stat, k)).iter().sum::<u64>();
                m.total = m.total.min(max);
                m.free = m.free.min(max.saturating_sub(used.saturating_sub(cached)));
            }
            if !dir.pop() {
                break;
            }
        }
    }
    Some(m)
}

/// What this process holds in memory (None where this isn't known).
pub fn held_memory() -> Option<u64> {
    kilobytes(&std::fs::read_to_string("/proc/self/status").ok()?, "VmRSS:")
}

/// `KEY   123 kB`, in bytes.
fn kilobytes(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix(key))?;
    line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok().map(|n| n << 10)
}

/// `key 123`.
fn plain(text: &str, key: &str) -> u64 {
    let line = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(' '));
    line.and_then(|n| n.trim().parse().ok()).unwrap_or(0)
}

/// What a driver that runs on the CPU may take for pictures when nothing
/// says otherwise: half of what is free, as they are in the computer's own
/// memory and another program may want some of it. 0: not known.
pub fn cpu_driver_limit() -> u64 {
    host_memory().map_or(0, |m| (m.free / 2).max(256 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_containers_limit_is_the_limit() {
        let root = std::env::temp_dir().join(format!("ultrafast-host-{}", std::process::id()));
        let write = |at: &str, text: &str| {
            let p = root.join(at);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        write("proc/meminfo", "MemTotal:       64000000 kB\nMemFree:  1 kB\nMemAvailable:   32000000 kB\n");
        let whole = HostMemory {
            total: 64_000_000 << 10,
            free: 32_000_000 << 10,
        };
        assert_eq!(host_memory_in(&root), Some(whole));
        // A group inside one with a limit, part of which is only cached files.
        write("proc/self/cgroup", "0::/a.slice/b.service\n");
        write("sys/fs/cgroup/a.slice/b.service/memory.max", "max\n");
        write("sys/fs/cgroup/a.slice/b.service/memory.current", "5000\n");
        write("sys/fs/cgroup/a.slice/memory.max", "1000000\n");
        write("sys/fs/cgroup/a.slice/memory.current", "900000\n");
        write("sys/fs/cgroup/a.slice/memory.stat", "anon 5\nactive_file 100000\ninactive_file 50000\n");
        let m = host_memory_in(&root).unwrap();
        assert_eq!((m.total, m.free), (1_000_000, 250_000));
        std::fs::remove_dir_all(&root).unwrap();
        #[cfg(target_os = "linux")]
        {
            let m = host_memory().unwrap();
            assert!(m.total > 0 && m.free <= m.total);
            assert!(held_memory().unwrap() > 1 << 20);
            assert!(cpu_driver_limit() >= 256 << 20);
        }
    }
}
