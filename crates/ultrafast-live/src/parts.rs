//! The parts a long export is rendered in: contiguous runs of frames that
//! several workers take one after another. A worker that runs out of GPU
//! memory hands its part back and stops, and the others go on; only the
//! last one, alone with the GPU, fails the export.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Frames in a part of a long export: two of the encoder's key-frame
/// intervals, so parts cost next to no extra key frames.
pub const PART_FRAMES: u64 = 500;

/// `total` frames as even parts: one a worker for a short export, parts of
/// about [`PART_FRAMES`] for a long one.
pub fn split(total: u64, workers: u64) -> Vec<Range<u64>> {
    let n = total.div_ceil(PART_FRAMES).max(workers).clamp(1, total.max(1));
    (0..n).map(|i| total * i / n..total * (i + 1) / n).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Waiting,
    Taken,
    Done,
}

struct Inner {
    parts: Vec<State>,
    /// Workers rendering.
    active: usize,
    /// How many workers have stopped for lack of memory: what they held
    /// has come free.
    retired: usize,
    failed: Option<String>,
}

/// Which parts are waiting, being rendered and done; shared by the workers.
pub struct Board {
    inner: Mutex<Inner>,
    /// Set when the export has failed or was given up: workers stop at
    /// their next frame.
    pub stop: AtomicBool,
}

/// A part a worker has taken, and how things stood when it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Taken {
    pub part: usize,
    alone: bool,
    retired: usize,
}

/// What a worker does after running out of memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Short {
    /// Others are still rendering: stop, and leave them the GPU. Holds how
    /// many are left.
    Stop(usize),
    /// The others stopped meanwhile: try again with the GPU to itself.
    Again,
    /// Alone already: the frame doesn't fit.
    Fail,
}

impl Board {
    /// `done`: parts that need no rendering.
    pub fn new(done: &[bool]) -> Board {
        let state = |d: &bool| if *d { State::Done } else { State::Waiting };
        Board {
            inner: Mutex::new(Inner {
                parts: done.iter().map(state).collect(),
                active: 0,
                retired: 0,
                failed: None,
            }),
            stop: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A worker starts.
    pub fn join(&self) {
        self.lock().active += 1;
    }

    /// A worker has nothing left to do.
    pub fn leave(&self) {
        self.lock().active -= 1;
    }

    pub fn active(&self) -> usize {
        self.lock().active
    }

    /// Parts nobody has taken yet.
    pub fn waiting(&self) -> usize {
        self.lock().parts.iter().filter(|s| **s == State::Waiting).count()
    }

    /// The next part for a worker whose last was `last`: the one after it,
    /// so its caches and simulations carry on; else from the longest run
    /// waiting, its middle where the worker before it will reach its start.
    pub fn take(&self, last: Option<usize>) -> Option<Taken> {
        let mut b = self.lock();
        if self.stop.load(Ordering::Relaxed) {
            return None;
        }
        let waits = |b: &Inner, i: usize| b.parts.get(i) == Some(&State::Waiting);
        let part = match last.map(|l| l + 1).filter(|&i| waits(&b, i)) {
            Some(i) => i,
            None => {
                let (mut at, mut best) = (0, 0..0);
                while at < b.parts.len() {
                    let end = (at..b.parts.len()).find(|&i| !waits(&b, i)).unwrap_or(b.parts.len());
                    if end - at > best.len() {
                        best = at..end;
                    }
                    at = end + 1;
                }
                if best.is_empty() {
                    return None;
                }
                let owned = best.start > 0 && b.parts[best.start - 1] == State::Taken;
                if owned { best.start + best.len() / 2 } else { best.start }
            }
        };
        b.parts[part] = State::Taken;
        Some(Taken {
            part,
            alone: b.active == 1,
            retired: b.retired,
        })
    }

    pub fn done(&self, part: usize) {
        self.lock().parts[part] = State::Done;
    }

    /// The worker rendering `taken` ran out of GPU memory. Its part waits
    /// again; unless it is told [`Short::Again`], the worker is no longer
    /// active.
    pub fn short_of_memory(&self, taken: Taken) -> Short {
        let mut b = self.lock();
        b.parts[taken.part] = State::Waiting;
        if b.active > 1 {
            b.active -= 1;
            b.retired += 1;
            return Short::Stop(b.active);
        }
        if taken.alone && taken.retired == b.retired {
            b.active -= 1;
            return Short::Fail;
        }
        Short::Again
    }

    /// The export has failed: the first reason is the one kept.
    pub fn fail(&self, why: String) {
        self.lock().failed.get_or_insert(why);
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn failed(&self) -> Option<String> {
        self.lock().failed.clone()
    }

    pub fn all_done(&self) -> bool {
        self.lock().parts.iter().all(|s| *s == State::Done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_every_frame_once() {
        for (total, workers, n) in [
            (1, 8, 1),
            (10, 4, 4),
            (348, 2, 2),
            (14_400, 4, 29),
            (499, 1, 1),
            (501, 1, 2),
        ] {
            let parts = split(total, workers);
            assert_eq!(parts.len(), n, "{total} frames, {workers} workers");
            assert_eq!((parts[0].start, parts[n - 1].end), (0, total));
            assert!(parts.windows(2).all(|w| w[0].end == w[1].start));
            assert!(parts.iter().all(|p| !p.is_empty()));
        }
    }

    #[test]
    fn workers_keep_to_runs_of_their_own() {
        let b = Board::new(&[false; 8]);
        b.join();
        b.join();
        let one = b.take(None).unwrap().part;
        let two = b.take(None).unwrap().part;
        // The second starts in the middle of what the first will reach.
        assert_eq!((one, two), (0, 4));
        b.done(0);
        assert_eq!(b.take(Some(0)).unwrap().part, 1);
        b.done(4);
        assert_eq!(b.take(Some(4)).unwrap().part, 5);
        // The first reaches the second's start: it helps with what is left.
        for p in [1, 2, 3] {
            b.done(p);
            if p < 3 {
                assert_eq!(b.take(Some(p)).unwrap().part, p + 1);
            }
        }
        // 6 and 7 wait, and the second (on 5) will reach 6: take the middle.
        assert_eq!(b.take(Some(3)).unwrap().part, 7);
    }

    #[test]
    fn parts_already_done_are_not_taken() {
        let b = Board::new(&[true, false, true, false]);
        b.join();
        assert_eq!(b.take(None).unwrap().part, 1);
        b.done(1);
        assert_eq!(b.take(Some(1)).unwrap().part, 3);
        b.done(3);
        assert!(b.take(Some(3)).is_none() && b.all_done());
    }

    #[test]
    fn running_out_of_memory_steps_the_workers_down_to_one() {
        let b = Board::new(&[false; 4]);
        for _ in 0..3 {
            b.join();
        }
        let t: Vec<Taken> = (0..3).map(|_| b.take(None).unwrap()).collect();
        assert_eq!(b.short_of_memory(t[0]), Short::Stop(2));
        assert_eq!(b.short_of_memory(t[1]), Short::Stop(1));
        // The last one failed while the others still held memory.
        assert_eq!(b.short_of_memory(t[2]), Short::Again);
        assert_eq!(b.waiting(), 4);
        let again = b.take(None).unwrap();
        assert_eq!(b.short_of_memory(again), Short::Fail);
        assert_eq!(b.active(), 0);
    }

    #[test]
    fn a_failed_export_hands_out_nothing_more() {
        let b = Board::new(&[false; 4]);
        b.join();
        b.fail("first".into());
        b.fail("second".into());
        assert!(b.take(None).is_none());
        assert_eq!(b.failed().as_deref(), Some("first"));
    }
}
