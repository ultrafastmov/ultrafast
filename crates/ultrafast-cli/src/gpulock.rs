//! One `ultrafast` at a time on a GPU, when asked: `--wait`, or
//! `ULTRAFAST_GPU_LOCK=path` (`1`: the default path). Commands that render
//! take the lock before they touch the GPU and hold it until they exit.
//!
//! It is a lock on a file (flock), so scripts that run jobs under
//! `flock path command` share it; a command started that way already holds
//! it and doesn't wait for itself. Those that wait here are served in the
//! order they came: each holds a ticket in `path.queue`, waits for the
//! ticket before its own, then for the lock.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

/// Held until the process exits (the OS lets go of it however it does).
pub struct GpuLock {
    _file: Option<File>,
}

/// Where the lock is, if one was asked for.
pub fn path(wait: bool) -> Option<PathBuf> {
    let named = std::env::var_os("ULTRAFAST_GPU_LOCK").filter(|v| !v.is_empty() && v != "0");
    match named {
        Some(v) if v != "1" => Some(v.into()),
        Some(_) => Some(default_path()),
        None if wait => Some(default_path()),
        None => None,
    }
}

fn default_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("ultrafast-gpu.lock")
}

/// Takes the lock at `path`, after whoever came first; `note` is told when
/// there is someone to wait for.
pub fn take(path: &Path, note: impl Fn(&str)) -> std::io::Result<GpuLock> {
    let open = || File::options().create(true).append(true).open(path);
    let queue = path.with_extension(match path.extension() {
        Some(e) => format!("{}.queue", e.to_string_lossy()),
        None => "queue".into(),
    });
    let file = open()?;
    if !anyone_waits(&queue) {
        match file.try_lock() {
            Ok(()) => return Ok(GpuLock { _file: Some(file) }),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(e)) => return Err(e),
        }
    }
    if inherited(path) {
        return Ok(GpuLock { _file: None });
    }
    let t0 = Instant::now();
    let ticket = Ticket::draw(&queue)?;
    let ahead = ticket.ahead()?;
    note(&match ahead.len() {
        0 => format!("waiting for the GPU: another job has it ({})", path.display()),
        n => format!("waiting for the GPU: {} jobs are ahead ({})", n + 1, path.display()),
    });
    // The one before, whichever is left of them, until none is.
    while let Some(before) = ticket.ahead()?.pop() {
        if let Ok(f) = File::open(&before) {
            f.lock_shared()?;
            // It went without taking its ticket away.
            let _ = std::fs::remove_file(&before);
        }
    }
    file.lock()?;
    drop(ticket);
    note(&format!("got the GPU after {:.0} s", t0.elapsed().as_secs_f64()));
    Ok(GpuLock { _file: Some(file) })
}

/// A place in the queue: a file locked for as long as its process waits.
struct Ticket {
    path: PathBuf,
    _file: File,
}

impl Ticket {
    fn draw(queue: &Path) -> std::io::Result<Ticket> {
        std::fs::create_dir_all(queue)?;
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let name =
            format!("{now:030}-{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], "");
        // Locked before anyone can see it: an unlocked ticket is a dead one.
        let hidden = queue.join(format!(".{name}"));
        let file = File::create(&hidden)?;
        file.lock()?;
        let path = queue.join(name);
        std::fs::rename(&hidden, &path)?;
        Ok(Ticket { path, _file: file })
    }

    /// The tickets drawn before this one, oldest first.
    fn ahead(&self) -> std::io::Result<Vec<PathBuf>> {
        let mut all = tickets(self.path.parent().unwrap_or(Path::new(".")));
        all.retain(|t| t.file_name() < self.path.file_name());
        Ok(all)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The tickets in the queue whose processes are still there, oldest first;
/// the others are taken away.
fn tickets(queue: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(queue)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
        .collect();
    out.retain(|p| match File::open(p).map(|f| f.try_lock_shared().is_err()) {
        Ok(true) => true,
        Ok(false) => {
            let _ = std::fs::remove_file(p);
            false
        }
        Err(_) => false,
    });
    out.sort();
    out
}

fn anyone_waits(queue: &Path) -> bool {
    !tickets(queue).is_empty()
}

/// Whether this process was started holding the lock (`flock path uf ...`):
/// one of the files it inherited is the lock, and the one that holds it.
#[cfg(target_os = "linux")]
fn inherited(path: &Path) -> bool {
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::MetadataExt;
    let Ok(lock) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else {
        return false;
    };
    for e in fds.flatten() {
        let Some(fd) = e.file_name().to_str().and_then(|n| n.parse::<i32>().ok()) else {
            continue;
        };
        if std::fs::metadata(e.path()).is_ok_and(|m| (m.dev(), m.ino()) == (lock.dev(), lock.ino())) {
            // SAFETY: borrowed for one call; never closed here.
            let f = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
            // Locking again what one already holds succeeds at once.
            if f.try_lock().is_ok() {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn inherited(_path: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ultrafast-lock-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn jobs_run_one_at_a_time_in_the_order_they_came() {
        let dir = scratch("order");
        let path = dir.join("gpu.lock");
        let order = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(Mutex::new(()));
        let first = take(&path, |_| panic!("nobody to wait for")).unwrap();
        let mut threads = Vec::new();
        for i in 0..6 {
            let (path, order, running) = (path.clone(), order.clone(), running.clone());
            threads.push(std::thread::spawn(move || {
                let lock = take(&path, |_| {}).unwrap();
                let alone = running.try_lock().expect("two jobs at once");
                order.lock().unwrap().push(i);
                std::thread::sleep(Duration::from_millis(5));
                drop(alone);
                drop(lock);
            }));
            std::thread::sleep(Duration::from_millis(60));
        }
        drop(first);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), [0, 1, 2, 3, 4, 5]);
        assert!(tickets(&dir.join("gpu.lock.queue")).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tickets_left_behind_hold_nobody_up() {
        let dir = scratch("dead");
        let path = dir.join("gpu.lock");
        let queue = dir.join("gpu.lock.queue");
        std::fs::create_dir_all(&queue).unwrap();
        std::fs::write(queue.join("000000000000000000000000000001-1-x"), "").unwrap();
        take(&path, |_| panic!("the ticket is a dead process's")).unwrap();
        assert!(std::fs::read_dir(&queue).unwrap().next().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
