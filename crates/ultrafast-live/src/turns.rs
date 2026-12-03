//! Looks go first. A look at a frame needs the GPU for a moment, and an
//! export on the same GPU lets it pass before its own next frame, so that a
//! look comes back nearly as fast as alone. The export waits while the GPU
//! draws the look and no longer, and all its waits together are a small
//! share of its time, however many looks there are.
//!
//! It is a lock on a file, which a look holds while the GPU draws it.

use std::fs::{File, TryLockError};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How much of its time an export waits at most, what it may wait before it
/// has had much, and at once.
const SHARE: f64 = 0.02;
const AT_FIRST: Duration = Duration::from_millis(150);
const AT_ONCE: Duration = Duration::from_millis(500);

/// How long a look waits for the one before it.
const PATIENCE: Duration = Duration::from_secs(2);

/// `ULTRAFAST_LOOK_LOCK`, or a file of this user's (`0`: looks and exports
/// don't mind each other).
fn path() -> Option<PathBuf> {
    match std::env::var_os("ULTRAFAST_LOOK_LOCK").filter(|v| !v.is_empty()) {
        Some(v) if v == "0" => None,
        Some(v) => Some(v.into()),
        None => {
            let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
            Some(dir.unwrap_or_else(std::env::temp_dir).join("ultrafast-look.lock"))
        }
    }
}

fn open() -> Option<File> {
    let path = path()?;
    // (Another user's can be locked all the same.)
    File::open(&path)
        .or_else(|_| File::options().create(true).append(true).open(&path))
        .ok()
}

/// The GPU, for a look: exports wait until this is dropped.
pub struct Turn {
    _file: Option<File>,
}

/// Takes it, after the look that has it.
pub fn take() -> Turn {
    let Some(file) = open() else {
        return Turn { _file: None };
    };
    let t0 = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Turn { _file: Some(file) },
            Err(TryLockError::WouldBlock) if t0.elapsed() < PATIENCE => {
                std::thread::sleep(Duration::from_millis(1));
            }
            // One that hangs, or no locks here: without it.
            Err(_) => return Turn { _file: None },
        }
    }
}

/// Whether no look has the GPU.
fn free(file: &File) -> bool {
    match file.try_lock_shared() {
        Ok(()) => {
            let _ = file.unlock();
            true
        }
        Err(TryLockError::WouldBlock) => false,
        Err(TryLockError::Error(_)) => true,
    }
}

/// What an export has waited.
struct Waits {
    since: Instant,
    waited: Duration,
}

impl Waits {
    /// How long it may wait at `now`.
    fn may(&self, now: Instant) -> Duration {
        let earned = AT_FIRST + (now - self.since).mul_f64(SHARE);
        earned.saturating_sub(self.waited).min(AT_ONCE)
    }
}

/// Before an export's next frame: waits while a look is drawn.
pub fn give_way() {
    static LOCK: OnceLock<(Option<File>, Instant)> = OnceLock::new();
    static WAITS: Mutex<Duration> = Mutex::new(Duration::ZERO);
    let (file, since) = LOCK.get_or_init(|| (open(), Instant::now()));
    let Some(file) = file else { return };
    if free(file) {
        return;
    }
    // (Workers wait together: it counts once.)
    let mut waited = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = Instant::now();
    let waits = Waits {
        since: *since,
        waited: *waited,
    };
    let may = waits.may(t0);
    while !free(file) && t0.elapsed() < may {
        std::thread::sleep(Duration::from_millis(1));
    }
    *waited += t0.elapsed();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_are_a_small_share_of_the_time() {
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let mut w = Waits {
            since: t0,
            waited: Duration::ZERO,
        };
        assert_eq!(w.may(t0), AT_FIRST);
        // Looks all the time: a minute has waits of a little over a second.
        let mut now = 0.0;
        while now < 60.0 {
            let may = w.may(at(now));
            w.waited += may;
            now += may.as_secs_f64() + 0.1;
        }
        let share = w.waited.as_secs_f64() / now;
        assert!((0.015..0.03).contains(&share), "{share}");
        // After a long time without looks, no longer at once than that.
        assert_eq!(w.may(at(1000.0)), AT_ONCE);
    }

    #[test]
    fn a_look_is_seen_while_it_is_drawn() {
        let path = std::env::temp_dir().join(format!("ultrafast-look-{}", std::process::id()));
        let open = || File::options().create(true).append(true).open(&path).unwrap();
        let (look, export) = (open(), open());
        assert!(free(&export));
        look.lock().unwrap();
        assert!(!free(&export));
        drop(look);
        assert!(free(&export));
        // Asking whether it is free doesn't keep it.
        let look = open();
        assert!(look.try_lock().is_ok());
        drop(look);
        let _ = std::fs::remove_file(&path);
    }
}
