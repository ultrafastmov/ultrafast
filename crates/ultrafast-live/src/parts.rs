//! The parts a long export is rendered in: contiguous runs of frames that
//! several workers take one after another. A worker with nothing left takes
//! the second half of the part another is furthest from finishing (a film's
//! one heavy shot). A worker that runs out of GPU memory hands back what it
//! has left of its part and stops, and the others go on; only the last one,
//! alone with the GPU and no frame further, fails the export.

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
    /// It waits for a worker that is on another part now.
    Kept,
    Taken,
    Done,
}

#[derive(Debug, Clone)]
struct Part {
    frames: Range<u64>,
    state: State,
    /// The frame its worker is on.
    at: u64,
    /// Where the part starts that is kept for its worker.
    then: Option<u64>,
}

impl Part {
    fn new(frames: Range<u64>, state: State) -> Part {
        Part {
            at: frames.start,
            frames,
            state,
            then: None,
        }
    }

    fn waiting(frames: Range<u64>) -> Part {
        Part::new(frames, State::Waiting)
    }

    fn is_there(&self) -> bool {
        matches!(self.state, State::Waiting | State::Kept)
    }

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

/// What a worker takes next.
enum Choice {
    /// This part.
    Whole(usize),
    /// What another has left of this one, from a frame on.
    Half(usize, u64),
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
    /// The others stopped meanwhile, or it got further than it was: try again
    /// with the GPU to itself.
    Again,
    /// Alone already, and no further: the frame doesn't fit.
    Fail,
}

impl Board {
    /// `done`: runs of frames that need no rendering, in order; `parts` the
    /// rest.
    pub fn new(parts: &[Range<u64>], done: &[Range<u64>], splits: Splits) -> Board {
        let mut all: Vec<Part> = parts.iter().cloned().map(Part::waiting).collect();
        all.extend(done.iter().map(|f| Part::new(f.clone(), State::Done)));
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

    /// A worker that was on no part stops, for lack of memory.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    pub fn leave_short(&self) {
        let mut b = self.lock();
        b.active -= 1;
        b.retired += 1;
    }

    pub fn active(&self) -> usize {
        self.lock().active
    }

    /// How many workers have stopped for lack of memory until now.
    pub fn stopped(&self) -> usize {
        self.lock().retired
    }

    /// Whether another worker would find something to render.
    pub fn has_work(&self) -> bool {
        let b = self.lock();
        b.parts.iter().any(|p| p.is_there() || p.middle(&self.splits).is_some())
    }

    /// Whether every part is done.
    pub fn is_done(&self) -> bool {
        self.lock().parts.iter().all(|p| p.state == State::Done)
    }

    /// The next part for a worker that last did the one ending at `after`:
    /// the one kept for it (see [`Board::keep_next`]); else the one that
    /// follows, so its caches and simulations carry on; else from the longest
    /// run waiting, its middle where the worker before it will reach its
    /// start; else what is most of one kept for another worker and half of
    /// what one has left.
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

    /// Keeps the part for the worker on the one starting at `start` that it
    /// takes next as things are now, unless others have nothing else to do.
    /// Where it will go on.
    pub fn keep_next(&self, start: u64) -> Option<u64> {
        let mut b = self.lock();
        let on = Board::index(&b, start);
        match self.choose(&b, Some(b.parts[on].frames.end))? {
            Choice::Whole(i) if b.parts[i].state == State::Waiting => {
                let next = &mut b.parts[i];
                next.state = State::Kept;
                let at = next.frames.start;
                b.parts[on].then = Some(at);
                Some(at)
            }
            Choice::Whole(i) => Some(b.parts[i].frames.start),
            Choice::Half(_, mid) => Some(mid),
        }
    }

    fn choose(&self, b: &Inner, after: Option<u64>) -> Option<Choice> {
        let waits = |p: &Part| p.state == State::Waiting;
        let follows = b.parts.iter().position(|p| waits(p) && Some(p.frames.start) == after);
        let waiting = follows.or_else(|| {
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
            let reached = |p: &Part| matches!(p.state, State::Taken | State::Kept);
            let owned = best.start > 0 && !best.is_empty() && reached(&b.parts[best.start - 1]);
            match best.len() {
                0 => None,
                n if owned => Some(best.start + n / 2),
                _ => Some(best.start),
            }
        });
        waiting.map(Choice::Whole).or_else(|| {
            let most = b.parts.iter().enumerate().filter_map(|(i, p)| match p.state {
                State::Kept => Some((p.frames.end - p.frames.start, Choice::Whole(i))),
                _ => p
                    .middle(&self.splits)
                    .map(|mid| (p.frames.end - mid, Choice::Half(i, mid))),
            });
            most.max_by_key(|(frames, _)| *frames).map(|(_, choice)| choice)
        })
    }

    fn next(&self, b: &mut Inner, after: Option<u64>) -> Option<Taken> {
        if self.stop.load(Ordering::Relaxed) {
            return None;
        }
        let last = b.parts.iter().find(|p| Some(p.frames.end) == after);
        let kept = last.and_then(|p| p.then);
        let kept = kept.and_then(|at| {
            let still = |p: &Part| p.frames.start == at && p.state == State::Kept;
            b.parts.iter().position(still)
        });
        let part = match kept.map(Choice::Whole).or_else(|| self.choose(b, after))? {
            Choice::Whole(i) => i,
            Choice::Half(i, mid) => {
                let end = std::mem::replace(&mut b.parts[i].frames.end, mid);
                b.parts.insert(i + 1, Part::waiting(mid..end));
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

    fn index(b: &Inner, start: u64) -> usize {
        b.parts
            .binary_search_by_key(&start, |p| p.frames.start)
            .expect("a part of this export")
    }

    fn part(b: &mut Inner, start: u64) -> &mut Part {
        let i = Board::index(b, start);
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

    /// Where the part starting at `start` ends now.
    pub fn end_of(&self, start: u64) -> u64 {
        Board::part(&mut self.lock(), start).frames.end
    }

    /// The part starting at `start` is rendered; its frames, as it ended up.
    pub fn done(&self, start: u64) -> Range<u64> {
        let mut b = self.lock();
        let p = Board::part(&mut b, start);
        p.state = State::Done;
        p.frames.clone()
    }

    /// The worker rendering `taken` ran out of GPU memory. Its frames before
    /// `until` are there, and the rest of its part waits again; unless it is
    /// told [`Short::Again`], the worker is no longer active.
    pub fn short_of_memory(&self, taken: &Taken, until: u64) -> Short {
        let mut b = self.lock();
        let i = Board::index(&b, taken.frames.start);
        // (What was kept for it is for all.)
        if let Some(at) = b.parts[i].then.take() {
            let kept = Board::part(&mut b, at);
            if kept.state == State::Kept {
                kept.state = State::Waiting;
            }
        }
        let p = &mut b.parts[i];
        let until = until.clamp(p.frames.start, p.frames.end);
        let (got_on, rest) = (until > p.frames.start, until..p.frames.end);
        if got_on {
            (p.frames.end, p.state) = (until, State::Done);
        }
        match got_on {
            false => p.state = State::Waiting,
            true if rest.is_empty() => {}
            true => b.parts.insert(i + 1, Part::waiting(rest)),
        }
        if b.active > 1 {
            b.active -= 1;
            b.retired += 1;
            return Short::Stop(b.active);
        }
        if taken.alone && taken.retired == b.retired && !got_on {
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

    /// A worker knows where it goes on while it is still on another part, and
    /// finds it there unless others had nothing else to do.
    #[test]
    fn the_next_part_is_kept_for_a_worker() {
        let b = Board::new(&hundreds(7), &[], Splits::Anywhere);
        (0..3).for_each(|_| b.join());
        let next = |after| b.take(after).unwrap().frames;
        assert_eq!([next(None), next(None)], [0..100, 400..500]);
        assert_eq!([b.keep_next(0), b.keep_next(400)], [Some(100), Some(500)]);
        // Of 200, 300 and 600, which are left, the first will reach 200.
        assert_eq!(next(None), 300..400);
        assert_eq!(b.keep_next(300), Some(200));
        b.done(0);
        assert_eq!(next(Some(100)), 100..200);
        assert_eq!(b.keep_next(100), Some(600));
        b.done(300);
        assert_eq!(next(Some(400)), 200..300);
        // Now there is only what is kept for others.
        assert_eq!(b.keep_next(200), Some(600));
        b.done(200);
        assert!(b.has_work());
        assert_eq!(next(Some(300)), 600..700);
        b.done(100);
        assert_eq!(next(Some(200)), 500..600, "its own is gone");
        // And then half of what one has.
        b.done(400);
        assert_eq!(next(Some(500)), 650..700);
        // One that runs short of memory leaves it to all.
        let b = Board::new(&hundreds(3), &[], Splits::Never);
        (0..2).for_each(|_| b.join());
        let short = b.take(None).unwrap();
        assert_eq!(b.keep_next(0), Some(100));
        assert_eq!(b.short_of_memory(&short, 100), Short::Stop(1));
        assert_eq!(b.take(None).unwrap().frames, 100..200);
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
        assert_eq!(b.short_of_memory(&t[0], 0), Short::Stop(2));
        assert_eq!(b.short_of_memory(&t[1], 0), Short::Stop(1));
        // The last one failed while the others still held memory.
        assert_eq!(b.short_of_memory(&t[2], 200), Short::Again);
        let again = b.take(None).unwrap();
        assert_eq!(b.short_of_memory(&again, again.frames.start), Short::Fail);
        assert_eq!(b.active(), 0);
    }

    #[test]
    fn what_a_worker_has_when_it_runs_short_stays_done() {
        let b = Board::new(&hundreds(2), &[], Splits::Anywhere);
        b.join();
        b.join();
        let t: Vec<Taken> = (0..2).map(|_| b.take(None).unwrap()).collect();
        assert_eq!(b.short_of_memory(&t[0], 40), Short::Stop(1));
        assert_eq!(b.finished(), [0..40]);
        // The last one goes on from where it was as long as it gets further,
        // and fails where it doesn't.
        assert_eq!(b.short_of_memory(&t[1], 170), Short::Again);
        let rest = b.take(None).unwrap();
        assert_eq!(rest.frames, 40..100);
        assert_eq!(b.short_of_memory(&rest, 41), Short::Again);
        let rest = b.take(None).unwrap();
        assert_eq!(rest.frames, 41..100);
        // (All of it is there, or more than it has.)
        assert_eq!(b.short_of_memory(&rest, 200), Short::Again);
        let last = b.take(None).unwrap();
        assert_eq!(last.frames, 170..200);
        assert_eq!(b.finished(), [0..40, 40..41, 41..100, 100..170]);
        assert_eq!(b.short_of_memory(&last, 170), Short::Fail);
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
        assert_eq!(b.short_of_memory(&t, 0), Short::Again);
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
