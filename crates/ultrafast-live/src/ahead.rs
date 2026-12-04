//! The encoder of the next piece is opened while the one before it is still
//! encoded, where frames come so fast that they would wait for it: opening
//! one and closing the one before takes 36 ms, as long as 60 light frames.
//!
//! An export then has one or two more of the encoders the GPU allows than it
//! needs, and they are for all programs together: only one export of this
//! user's has them at a time (a lock on a file), and the others close theirs
//! first.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long before a piece starts its encoder is opened: a few times what
/// that takes, as other programs may be opening theirs.
const EARLY: Duration = Duration::from_millis(150);

/// Pieces that take longer don't need it: what they wait for an encoder is
/// under 2% of them.
const WORTH: Duration = Duration::from_secs(2);

/// The GPU memory an encoder takes for a pixel of the film.
const BYTES_A_PIXEL: u64 = 56;

/// Whether the GPU has room for an encoder of `width` x `height`, and then
/// some: heavier frames may come.
pub fn room(m: &ultrafast_gpu::MemoryState, width: u32, height: u32) -> bool {
    m.free() > width as u64 * height as u64 * BYTES_A_PIXEL + m.total / 16
}

/// When to open encoders ahead, in one run of an export's frames.
pub struct Ahead<'a> {
    /// Where pieces start, counted from the run's first frame.
    starts: &'a [u64],
    /// The piece it is in: its first frame, and when that came.
    first: u64,
    since: Instant,
    /// How long a frame takes (None: not known yet).
    pace: Option<f64>,
    hold: Option<Hold>,
}

impl<'a> Ahead<'a> {
    pub fn new(starts: &'a [u64]) -> Self {
        Ahead {
            starts,
            first: 0,
            since: Instant::now(),
            pace: None,
            hold: None,
        }
    }

    /// The piece that starts with `frame` begins at `now`.
    pub fn begin(&mut self, frame: u64, now: Instant) {
        (self.first, self.since) = (frame, now);
    }

    /// Whether the next piece's encoder is to be opened now that `frame` has
    /// come, at `now`.
    pub fn soon(&mut self, frame: u64, now: Instant) -> bool {
        let Some(&next) = self.starts.get(self.starts.partition_point(|s| *s <= frame)) else {
            return false;
        };
        let done = frame.saturating_sub(self.first);
        if done > 0 {
            self.pace = Some((now - self.since).as_secs_f64() / done as f64);
        }
        let Some(pace) = self.pace else { return false };
        let takes = |frames: u64| pace * frames as f64;
        takes(next - self.first) <= WORTH.as_secs_f64() && takes(next - frame) <= EARLY.as_secs_f64()
    }

    /// Whether this export may have one more encoder than it needs.
    pub fn may(&mut self) -> bool {
        if self.hold.is_none() {
            self.hold = Hold::take();
        }
        self.hold.is_some()
    }
}

/// This process's hold of the lock, as long as a run of its has one.
struct Hold;

static HELD: Mutex<(usize, Option<File>)> = Mutex::new((0, None));

impl Hold {
    fn take() -> Option<Hold> {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        if held.0 == 0 {
            held.1 = Some(lock(&path()?)?);
        }
        held.0 += 1;
        Some(Hold)
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        held.0 -= 1;
        if held.0 == 0 {
            held.1 = None;
        }
    }
}

/// `ULTRAFAST_NVENC_AHEAD`, or a file of this user's (`0`: encoders are never
/// opened ahead).
fn path() -> Option<PathBuf> {
    match std::env::var_os("ULTRAFAST_NVENC_AHEAD").filter(|v| !v.is_empty()) {
        Some(v) if v == "0" => None,
        Some(v) => Some(v.into()),
        None => {
            let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
            Some(dir.unwrap_or_else(std::env::temp_dir).join("ultrafast-encoder.lock"))
        }
    }
}

/// The lock, unless another program has it.
fn lock(path: &std::path::Path) -> Option<File> {
    // (Another user's can be locked all the same.)
    let file = File::open(path)
        .or_else(|_| File::options().create(true).append(true).open(path))
        .ok()?;
    file.try_lock().ok()?;
    Some(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frames at which an encoder is asked for, when frames take `ms`.
    fn asked(starts: &[u64], frames: u64, ms: f64) -> Vec<u64> {
        let t0 = Instant::now();
        let mut ahead = Ahead::new(starts);
        ahead.begin(0, t0);
        let mut out = Vec::new();
        for f in 0..frames {
            let now = t0 + Duration::from_secs_f64(f as f64 * ms / 1000.0);
            if starts.contains(&f) {
                ahead.begin(f, now);
            }
            if ahead.soon(f, now) {
                out.push(f);
            }
        }
        out
    }

    #[test]
    fn encoders_are_opened_shortly_before_they_are_needed() {
        // Pieces of 250 frames that take half a millisecond: as soon as that
        // is known. After the last start, none follows.
        let light = asked(&[250, 500], 750, 0.5);
        assert_eq!((light[0], light.len()), (1, 499));
        // Of 4 ms: 37 frames before each starts.
        let light = asked(&[250, 500], 750, 4.0);
        assert_eq!((light[0], light[36], light[37], light.len()), (213, 249, 463, 74));
        // Short pieces: right at their start, as the pace is known.
        assert_eq!(asked(&[24, 48], 72, 0.5).len(), 47);
        // 10 ms a frame, 2.5 s a piece: it isn't worth an encoder.
        assert!(asked(&[250, 500], 750, 10.0).is_empty());
        // Short enough for a slow film too.
        assert_eq!(asked(&[60], 120, 32.0), [56, 57, 58, 59]);
        assert!(asked(&[], 750, 0.5).is_empty());
    }

    #[test]
    fn there_is_room_for_one_more() {
        let gb = 1 << 30;
        let m = |budget, used| ultrafast_gpu::MemoryState {
            total: 8 * gb,
            used,
            budget,
        };
        assert!(room(&m(7 * gb, gb), 1920, 1080));
        assert!(!room(&m(7 * gb, 7 * gb - gb / 2), 1920, 1080));
        // An encoder at 4K takes four times as much.
        let m = m(7 * gb, 6 * gb + gb / 4);
        assert!(room(&m, 1920, 1080) && !room(&m, 3840, 2160));
    }

    #[test]
    fn one_export_at_a_time_has_more_than_it_needs() {
        let path = std::env::temp_dir().join(format!("ultrafast-encoder-{}", std::process::id()));
        let one = lock(&path).unwrap();
        assert!(lock(&path).is_none());
        drop(one);
        // A program another test is starting holds the open file, and with it
        // the lock, until the program begins: give it that moment.
        let t0 = Instant::now();
        while lock(&path).is_none() {
            assert!(t0.elapsed() < Duration::from_secs(5), "the lock outlived its file");
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = std::fs::remove_file(&path);
    }
}
