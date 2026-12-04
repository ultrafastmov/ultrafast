//! The parts a long export is rendered in: contiguous runs of frames that
//! several workers take one after another. A worker with nothing left takes
//! the second half of the part another is furthest from finishing (a film's
//! one heavy shot). A worker that runs out of GPU memory hands its part back
//! and stops, and the others go on; only the last one, alone with the GPU,
//! fails the export.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Frames in a part of a long export: two of the encoder's key-frame
/// intervals, so parts cost next to no extra key frames.
pub const PART_FRAMES: u64 = 500;

/// The fewest frames each half of a split part has.
pub const SPLIT_FRAMES: u64 = 30;

/// `total` frames as even parts: one a worker for a short export, parts of
/// about [`PART_FRAMES`] for a long one.
pub fn split(total: u64, workers: u64) -> Vec<Range<u64>> {
    let n = total.div_ceil(PART_FRAMES).max(workers).clamp(1, total.max(1));
    (0..n).map(|i| total * i / n..total * (i + 1) / n).collect()
}

/// Where a part that is being rendered may be split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Splits {
    /// Nowhere: starting in the middle means replaying a simulation.
    Never,
    Anywhere,
    /// At these frames, in order: the pieces of a film.
    At(Vec<u64>),
}

/// Like [`split`] for the frames `span`, with the ends of parts moved to a
/// cut near them (`cuts`, in order): a part then shows as few shots as it
/// can, so changing one changes few parts, and starts where a key frame
/// would come anyway.
pub fn split_at(span: &Range<u64>, workers: u64, cuts: &[u64]) -> Vec<Range<u64>> {
    let even = split(span.end - span.start, workers);
    let reach = even.first().map_or(0, |p| (p.end - p.start) / 3);
    let mut ends: Vec<u64> = Vec::new();
    for p in &even {
        let end = span.start + p.end;
        let near = cuts
            .iter()
            .copied()
            .filter(|c| c.abs_diff(end) <= reach && *c > ends.last().copied().unwrap_or(span.start) && *c < span.end)
            .min_by_key(|c| c.abs_diff(end));
        ends.push(if end == span.end { end } else { near.unwrap_or(end) });
    }
    let mut at = span.start;
    let mut out = Vec::new();
    for end in ends {
        if end > at {
            out.push(at..end);
            at = end;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Waiting,
    Taken,
    Done,
}

#[derive(Debug, Clone)]
struct Part {
    frames: Range<u64>,
    state: State,
    /// The frame its worker is on.
    at: u64,
}

impl Part {
    /// Where to split it so each half is long enough (None: too short).
    fn middle(&self, splits: &Splits) -> Option<u64> {
        let left = self.at.max(self.frames.start)..self.frames.end;
        let mid = left.start + left.end.saturating_sub(left.start) / 2;
        let fits = |m: &u64| *m >= left.start + SPLIT_FRAMES && *m + SPLIT_FRAMES <= left.end;
        if self.state != State::Taken {
            return None;
        }
        match splits {
            Splits::Never => None,
            Splits::Anywhere => Some(mid).filter(fits),
            Splits::At(frames) => frames.iter().copied().filter(fits).min_by_key(|m| m.abs_diff(mid)),
        }
    }
}

struct Inner {
    /// In the film's order.
    parts: Vec<Part>,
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
    splits: Splits,
    /// Set when the export has failed or was given up: workers stop at
    /// their next frame.
    pub stop: AtomicBool,
}

/// A part a worker has taken, and how things stood when it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Taken {
    /// Its frames. Its end may come closer while it is rendered (see
    /// [`Board::reach`]); its start is what it goes by.
    pub frames: Range<u64>,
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
    /// `done`: runs of frames that need no rendering, in order; `parts` the
    /// rest.
    pub fn new(parts: &[Range<u64>], done: &[Range<u64>], splits: Splits) -> Board {
        let part = |frames: &Range<u64>, state| Part {
            frames: frames.clone(),
            state,
            at: frames.start,
        };
        let mut all: Vec<Part> = parts.iter().map(|f| part(f, State::Waiting)).collect();
        all.extend(done.iter().map(|f| part(f, State::Done)));
        all.sort_by_key(|p| p.frames.start);
        Board {
            inner: Mutex::new(Inner {
                parts: all,
                active: 0,
                retired: 0,
                failed: None,
            }),
            splits,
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

    /// A worker stops, with parts left (its export has failed).
    pub fn leave(&self) {
        self.lock().active -= 1;
    }

    pub fn active(&self) -> usize {
        self.lock().active
    }

    /// Whether another worker would find something to render.
    pub fn has_work(&self) -> bool {
        let b = self.lock();
        b.parts
            .iter()
            .any(|p| p.state == State::Waiting || p.middle(&self.splits).is_some())
    }

    /// The next part for a worker that last did the one ending at `after`:
    /// the one that follows, so its caches and simulations carry on; else
    /// from the longest run waiting, its middle where the worker before it
    /// will reach its start; else half of what another worker has left.
    ///
    /// None: there is nothing for it, and it is no longer active. (Counted in
    /// one go: one that runs short just then keeps its part, as the last.)
    pub fn take(&self, after: Option<u64>) -> Option<Taken> {
        let mut b = self.lock();
        let taken = self.next(&mut b, after);
        if taken.is_none() {
            b.active -= 1;
        }
        taken
    }

    fn next(&self, b: &mut Inner, after: Option<u64>) -> Option<Taken> {
        if self.stop.load(Ordering::Relaxed) {
            return None;
        }
        let waits = |p: &Part| p.state == State::Waiting;
        let follows = b.parts.iter().position(|p| waits(p) && Some(p.frames.start) == after);
        let part = follows.or_else(|| {
            let (mut at, mut best) = (0, 0..0);
            while at < b.parts.len() {
                let end = (at..b.parts.len())
                    .find(|&i| !waits(&b.parts[i]))
                    .unwrap_or(b.parts.len());
                if end - at > best.len() {
                    best = at..end;
                }
                at = end + 1;
            }
            let owned = best.start > 0 && !best.is_empty() && b.parts[best.start - 1].state == State::Taken;
            match best.len() {
                0 => None,
                n if owned => Some(best.start + n / 2),
                _ => Some(best.start),
            }
        });
        let part = match part {
            Some(i) => i,
            None => {
                // The one with most left.
                let (i, mid) = b
                    .parts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| Some((i, p.middle(&self.splits)?)))
                    .max_by_key(|&(i, mid)| b.parts[i].frames.end - mid)?;
                let end = std::mem::replace(&mut b.parts[i].frames.end, mid);
                b.parts.insert(
                    i + 1,
                    Part {
                        frames: mid..end,
                        state: State::Waiting,
                        at: mid,
                    },
                );
                i + 1
            }
        };
        let p = &mut b.parts[part];
        p.state = State::Taken;
        p.at = p.frames.start;
        let frames = p.frames.clone();
        Some(Taken {
            frames,
            alone: b.active == 1,
            retired: b.retired,
        })
    }

    fn part(b: &mut Inner, start: u64) -> &mut Part {
        let i = b
            .parts
            .binary_search_by_key(&start, |p| p.frames.start)
            .expect("a part of this export");
        &mut b.parts[i]
    }

    /// The worker on the part starting at `start` is about to render its
    /// frame `frame` (of the export). False where the part now ends.
    pub fn reach(&self, start: u64, frame: u64) -> bool {
        let mut b = self.lock();
        let p = Board::part(&mut b, start);
        if frame >= p.frames.end {
            return false;
        }
        p.at = frame;
        true
    }

    /// The part starting at `start` is rendered; its frames, as it ended up.
    pub fn done(&self, start: u64) -> Range<u64> {
        let mut b = self.lock();
        let p = Board::part(&mut b, start);
        p.state = State::Done;
        p.frames.clone()
    }

    /// The worker rendering `taken` ran out of GPU memory. Its part waits
    /// again; unless it is told [`Short::Again`], the worker is no longer
    /// active.
    pub fn short_of_memory(&self, taken: &Taken) -> Short {
        let mut b = self.lock();
        Board::part(&mut b, taken.frames.start).state = State::Waiting;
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

    /// The runs of frames done, in the film's order.
    pub fn finished(&self) -> Vec<Range<u64>> {
        let b = self.lock();
        b.parts
            .iter()
            .filter(|p| p.state == State::Done)
            .map(|p| p.frames.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` parts of 100 frames.
    fn hundreds(n: u64) -> Vec<Range<u64>> {
        (0..n).map(|i| i * 100..(i + 1) * 100).collect()
    }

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
    fn parts_end_at_cuts_near_their_ends() {
        // 3 parts of 500: the cut at 480 is near the first end, 1200 is not
        // near the second's.
        assert_eq!(
            split_at(&(0..1500), 1, &[30, 480, 700, 1200]),
            [0..480, 480..1000, 1000..1500]
        );
        assert_eq!(split_at(&(2000..3500), 1, &[]), [2000..2500, 2500..3000, 3000..3500]);
        // Never empty, never out of order.
        let parts = split_at(&(0..10), 5, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!((parts[0].start, parts[parts.len() - 1].end), (0, 10));
        assert!(parts.windows(2).all(|w| w[0].end == w[1].start && !w[0].is_empty()));
    }

    #[test]
    fn workers_keep_to_runs_of_their_own() {
        let b = Board::new(&hundreds(8), &[], Splits::Never);
        b.join();
        b.join();
        // The second starts in the middle of what the first will reach.
        assert_eq!(b.take(None).unwrap().frames, 0..100);
        assert_eq!(b.take(None).unwrap().frames, 400..500);
        b.done(0);
        assert_eq!(b.take(Some(100)).unwrap().frames, 100..200);
        b.done(400);
        assert_eq!(b.take(Some(500)).unwrap().frames, 500..600);
        // The first reaches the second's start: it helps with what is left.
        for p in [100, 200, 300] {
            b.done(p);
            if p < 300 {
                assert_eq!(b.take(Some(p + 100)).unwrap().frames.start, p + 100);
            }
        }
        // 600 and 700 wait, and the second (on 500) will reach 600.
        assert_eq!(b.take(Some(400)).unwrap().frames, 700..800);
    }

    #[test]
    fn a_free_worker_takes_half_of_what_another_has_left() {
        let b = Board::new(&hundreds(2), &[], Splits::Anywhere);
        b.join();
        b.join();
        assert_eq!(b.take(None).unwrap().frames, 0..100);
        assert_eq!(b.take(None).unwrap().frames, 100..200);
        assert!(b.reach(100, 119));
        b.done(0);
        // The other is on frame 119 of 100..200.
        assert!(b.has_work());
        assert_eq!(b.take(Some(100)).unwrap().frames, 159..200);
        assert!(
            b.reach(100, 158) && !b.reach(100, 159),
            "it ends where the other starts"
        );
        assert_eq!(b.done(100), 100..159);
        // What is left is too short to share.
        assert!(b.reach(159, 170));
        assert!(!b.has_work() && b.take(Some(159)).is_none());
        assert_eq!(b.active(), 1, "the one that found nothing has left");
        b.done(159);
        assert_eq!(b.finished(), [0..100, 100..159, 159..200]);
    }

    #[test]
    fn a_film_in_pieces_is_split_between_them() {
        let b = Board::new(&hundreds(2), &[], Splits::At(vec![40, 100, 130, 170, 190]));
        b.join();
        b.join();
        assert_eq!(b.take(None).unwrap().frames, 0..100);
        assert_eq!(b.take(None).unwrap().frames, 100..200);
        assert!(b.reach(100, 119));
        b.done(0);
        // Half of what is left would be from 159 on: the piece nearest.
        assert_eq!(b.take(Some(100)).unwrap().frames, 170..200);
        assert!(b.reach(100, 169) && !b.reach(100, 170));
        // No piece starts where both halves are long enough.
        assert!(b.reach(170, 175) && !b.has_work());
    }

    #[test]
    fn parts_already_done_are_not_taken() {
        let b = Board::new(&[100..200, 300..400], &[0..100, 200..300], Splits::Anywhere);
        b.join();
        assert_eq!(b.take(None).unwrap().frames, 100..200);
        b.done(100);
        assert_eq!(b.take(Some(200)).unwrap().frames, 300..400);
        b.done(300);
        assert!(b.take(Some(400)).is_none());
        assert_eq!(b.finished(), hundreds(4));
    }

    #[test]
    fn running_out_of_memory_steps_the_workers_down_to_one() {
        let b = Board::new(&hundreds(4), &[], Splits::Anywhere);
        for _ in 0..3 {
            b.join();
        }
        let t: Vec<Taken> = (0..3).map(|_| b.take(None).unwrap()).collect();
        assert_eq!(b.short_of_memory(&t[0]), Short::Stop(2));
        assert_eq!(b.short_of_memory(&t[1]), Short::Stop(1));
        // The last one failed while the others still held memory.
        assert_eq!(b.short_of_memory(&t[2]), Short::Again);
        let again = b.take(None).unwrap();
        assert_eq!(b.short_of_memory(&again), Short::Fail);
        assert_eq!(b.active(), 0);
    }

    #[test]
    fn the_last_worker_keeps_the_part_it_ran_short_on() {
        let b = Board::new(&hundreds(1), &[], Splits::Never);
        b.join();
        b.join();
        let t = b.take(None).unwrap();
        // The other finds nothing, and is gone before the first runs short.
        assert!(b.take(None).is_none());
        assert_eq!(b.active(), 1);
        assert_eq!(b.short_of_memory(&t), Short::Again);
        assert_eq!(b.take(None).unwrap().frames, 0..100);
    }

    #[test]
    fn a_failed_export_hands_out_nothing_more() {
        let b = Board::new(&hundreds(4), &[], Splits::Anywhere);
        b.join();
        b.fail("first".into());
        b.fail("second".into());
        assert!(b.take(None).is_none());
        assert_eq!(b.failed().as_deref(), Some("first"));
    }
}
