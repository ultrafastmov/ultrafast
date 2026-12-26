//! The frames of a run of an export on their way from who draws them to the
//! encoder: begun in turn, by the run's own worker and by others that have
//! nothing left to take, and encoded in the film's order. (A film is done
//! when its last run is, which one worker alone may be long at.)

use std::collections::BTreeSet;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// The fewest frames that are worth it: who comes to help has the run's shots
/// to draw first.
const WORTH: u64 = 8;

/// The frames of a run.
pub struct Frames {
    /// How many are under way at most, from when they are begun until they
    /// are encoded.
    places: u64,
    /// The most who help.
    helpers: usize,
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    /// The next that nobody has begun, and where they end.
    next: u64,
    end: u64,
    /// Those somebody draws now.
    drawing: BTreeSet<u64>,
    /// Those that are drawn, for the encoder.
    drawn: BTreeSet<u64>,
    /// Those a helper began and did not finish.
    left: BTreeSet<u64>,
    /// The first the encoder is not done with.
    encoded: u64,
    helpers: usize,
    /// Nobody begins another.
    over: bool,
}

/// What the worker of a run does next.
pub enum Next<'a> {
    Draw(Begun<'a>),
    /// There is no place for one more, or none left but those that are drawn
    /// now.
    Wait,
    /// None is left.
    Done,
}

/// A frame that is being drawn. If it is dropped before it is drawn, the run's
/// worker begins it again.
pub struct Begun<'a> {
    frames: &'a Frames,
    pub frame: u64,
}

impl Begun<'_> {
    /// It is drawn.
    pub fn drawn(self) {
        let mut s = self.frames.lock();
        s.drawing.remove(&self.frame);
        s.drawn.insert(self.frame);
    }
}

impl Drop for Begun<'_> {
    fn drop(&mut self) {
        let mut s = self.frames.lock();
        if s.drawing.remove(&self.frame) && self.frame < s.end {
            s.left.insert(self.frame);
        }
        drop(s);
        self.frames.changed.notify_all();
    }
}

/// Somebody who helps with a run, until this is dropped.
pub struct Helper<'a>(&'a Frames);

impl Drop for Helper<'_> {
    fn drop(&mut self) {
        self.0.lock().helpers -= 1;
    }
}

impl Frames {
    /// For a run of `count` frames, `places` of them under way at a time, that
    /// so many may help with.
    pub fn new(count: u64, places: usize, helpers: usize) -> Frames {
        Frames {
            places: places as u64,
            helpers,
            state: Mutex::new(State {
                next: 0,
                end: count,
                drawing: BTreeSet::new(),
                drawn: BTreeSet::new(),
                left: BTreeSet::new(),
                encoded: 0,
                helpers: 0,
                over: false,
            }),
            changed: Condvar::new(),
        }
    }

    /// (Whoever failed while it held them left nothing half done in it.)
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, s: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait(s).unwrap_or_else(PoisonError::into_inner)
    }

    fn begin(&self, s: &mut State) -> Option<Begun<'_>> {
        if s.next >= s.end || s.next >= s.encoded + self.places {
            return None;
        }
        let frame = s.next;
        s.next += 1;
        s.drawing.insert(frame);
        Some(Begun { frames: self, frame })
    }

    /// What the run's worker does next. If it `waits`, that is a frame or
    /// nothing at all; it has to have none under way then.
    pub fn next(&self, waits: bool) -> Next<'_> {
        let mut s = self.lock();
        loop {
            if s.over {
                return Next::Done;
            }
            if let Some(frame) = s.left.pop_first() {
                s.drawing.insert(frame);
                return Next::Draw(Begun { frames: self, frame });
            }
            if let Some(begun) = self.begin(&mut s) {
                return Next::Draw(begun);
            }
            if s.next >= s.end && s.drawing.is_empty() {
                return Next::Done;
            }
            if !waits {
                return Next::Wait;
            }
            s = self.wait(s);
        }
    }

    /// The run has so many frames only: others draw the rest.
    pub fn ends_at(&self, count: u64) {
        let mut s = self.lock();
        if count < s.end {
            s.end = count;
            drop(s);
            self.changed.notify_all();
        }
    }

    /// The frames nobody has begun, and how many draw them now: None if there is
    /// no room for one more, or it isn't worth coming.
    pub fn room(&self) -> Option<(u64, usize)> {
        let s = self.lock();
        let left = s.end.saturating_sub(s.next);
        let more = !s.over && s.helpers < self.helpers && left >= WORTH;
        more.then_some((left, s.helpers + 1))
    }

    /// Whether others draw some of them.
    pub fn helped(&self) -> bool {
        self.lock().helpers > 0
    }

    /// Frames one more helper would have to itself, if it is worth coming.
    pub fn share(&self) -> Option<f64> {
        self.room().map(|(left, draw)| left as f64 / (draw + 1) as f64)
    }

    /// Frames that were begun.
    pub fn begun(&self) -> u64 {
        self.lock().next
    }

    /// One comes to help, unless there are enough.
    pub fn join(&self) -> Option<Helper<'_>> {
        let mut s = self.lock();
        (s.helpers < self.helpers).then(|| {
            s.helpers += 1;
            Helper(self)
        })
    }

    /// Waits for the encoder: `frame` is drawn. (False: it won't be.)
    pub fn take(&self, frame: u64) -> bool {
        let mut s = self.lock();
        loop {
            if s.drawn.remove(&frame) {
                return true;
            }
            if frame >= s.end || s.over && !s.drawing.contains(&frame) {
                return false;
            }
            s = self.wait(s);
        }
    }

    /// The encoder is done with `frame`: its place is free.
    pub fn encoded(&self, frame: u64) {
        self.lock().encoded = frame + 1;
        self.changed.notify_all();
    }

    /// Nobody begins another: the run, or its encoder, has ended.
    pub fn over(&self) {
        self.lock().over = true;
        self.changed.notify_all();
    }
}

impl Helper<'_> {
    /// Waits for the next frame to draw. (None: there is no more for it.)
    pub fn next(&self) -> Option<Begun<'_>> {
        let mut s = self.0.lock();
        loop {
            if s.over || s.next >= s.end {
                return None;
            }
            if let Some(begun) = self.0.begin(&mut s) {
                return Some(begun);
            }
            s = self.0.wait(s);
        }
    }
}

/// The seconds a frame of a run takes, by the last few: those of one who draws
/// it, on the processor, and the GPU's.
pub struct Pace {
    cpu: f64,
    gpu: f64,
    /// Whether they were measured.
    known: (bool, bool),
}

impl Pace {
    /// Before any is drawn: so long on the processor.
    pub fn guess(cpu: f64) -> Pace {
        Pace {
            cpu,
            gpu: 0.0,
            known: (false, false),
        }
    }

    fn add(to: &mut f64, known: &mut bool, seconds: f64) {
        *to = match std::mem::replace(known, true) {
            true => *to + (seconds - *to) / 8.0,
            false => seconds,
        };
    }

    /// One took this long on the processor.
    pub fn cpu(&mut self, seconds: f64) {
        Pace::add(&mut self.cpu, &mut self.known.0, seconds);
    }

    /// One took the GPU this long.
    pub fn gpu(&mut self, seconds: f64) {
        Pace::add(&mut self.gpu, &mut self.known.1, seconds);
    }

    /// How many seconds sooner `left` frames are drawn if one more joins those
    /// who `draw` them. (They take turns at the GPU.)
    pub fn sooner(&self, left: u64, draw: usize) -> f64 {
        let each = |n: usize| (self.cpu / n as f64).max(self.gpu);
        left as f64 * (each(draw) - each(draw + 1))
    }
}

/// Ends a run's frames ([`Frames::over`]) however who made this ends.
pub struct Ends<'a>(pub &'a Frames);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.over();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    /// Draws all frames of a run as its worker does, some at a time.
    fn work(frames: &Frames, at_once: usize, mut draw: impl FnMut(u64)) {
        let _ends = Ends(frames);
        let mut under_way = std::collections::VecDeque::new();
        loop {
            while under_way.len() >= at_once {
                under_way.pop_front().map(Begun::drawn);
            }
            match frames.next(under_way.is_empty()) {
                Next::Draw(begun) => {
                    draw(begun.frame);
                    under_way.push_back(begun);
                }
                Next::Wait => {
                    under_way.pop_front().map(Begun::drawn);
                }
                Next::Done => break,
            }
        }
        under_way.into_iter().for_each(Begun::drawn);
    }

    fn encode(frames: &Frames) -> Vec<u64> {
        let _ends = Ends(frames);
        let taken = (0..).take_while(|f| frames.take(*f));
        taken.inspect(|f| frames.encoded(*f)).collect()
    }

    /// Whoever draws them, the encoder gets all of them in order, and no more
    /// are under way than there are places for.
    #[test]
    fn all_are_drawn_once_and_encoded_in_order() {
        for (helpers, at_once) in [(0, 3), (0, 9), (1, 1), (3, 1), (3, 3)] {
            let frames = Frames::new(300, 6, 3);
            let times: Vec<AtomicU64> = (0..300).map(|_| AtomicU64::new(0)).collect();
            let draw = |f: u64| {
                assert!(f < frames.lock().encoded + 6);
                times[f as usize].fetch_add(1, Ordering::Relaxed);
                if f % 7 == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            };
            std::thread::scope(|s| {
                for _ in 0..helpers {
                    s.spawn(|| {
                        let helper = frames.join().unwrap();
                        while let Some(begun) = helper.next() {
                            draw(begun.frame);
                            begun.drawn();
                        }
                    });
                }
                let encoded = s.spawn(|| encode(&frames));
                work(&frames, at_once, draw);
                assert_eq!(encoded.join().unwrap(), (0..300).collect::<Vec<_>>());
            });
            assert!(times.iter().all(|t| t.load(Ordering::Relaxed) == 1));
            assert!(!frames.helped());
        }
    }

    /// One more is of use as long as the processor is what a frame waits for.
    #[test]
    fn one_more_helps_where_the_processor_is_slow() {
        let mut pace = Pace::guess(0.5);
        assert_eq!(pace.sooner(100, 1), 25.0);
        // What is measured counts, by the last few.
        pace.cpu(0.2);
        pace.gpu(0.05);
        assert_eq!([1, 2].map(|n| pace.sooner(60, n).round()), [6.0, 2.0]);
        assert!(pace.sooner(1000, 4) < 1e-9);
        (0..80).for_each(|_| pace.cpu(0.04));
        assert!(pace.sooner(1000, 1) < 0.1);
        (0..80).for_each(|_| pace.gpu(0.01));
        assert_eq!(pace.sooner(1000, 1).round(), 20.0);
    }

    /// What a helper leaves, the run's worker draws: also the last frame.
    #[test]
    fn what_a_helper_leaves_is_drawn() {
        let frames = Frames::new(10, 6, 3);
        let helper = frames.join().unwrap();
        std::thread::scope(|s| {
            let encoded = s.spawn(|| encode(&frames));
            let [first, second] = [helper.next(), helper.next()].map(Option::unwrap);
            assert_eq!((first.frame, second.frame), (0, 1));
            let mut drawn = Vec::new();
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                first.drawn();
                std::thread::sleep(Duration::from_millis(5));
                drop(second);
            });
            work(&frames, 3, |f| drawn.push(f));
            drawn.sort_unstable();
            assert_eq!(drawn, (1..10).collect::<Vec<_>>());
            assert_eq!(encoded.join().unwrap().len(), 10);
        });
    }

    /// Others may take the end of a run while it is drawn, and it may stop.
    #[test]
    fn a_run_may_end_early() {
        let frames = Frames::new(100, 6, 3);
        std::thread::scope(|s| {
            let encoded = s.spawn(|| encode(&frames));
            work(&frames, 3, |f| {
                if f == 20 {
                    frames.ends_at(50);
                }
            });
            assert_eq!(encoded.join().unwrap().len(), 50);
        });
        // One beyond its end is nobody's.
        let frames = Frames::new(100, 6, 3);
        let Next::Draw(begun) = frames.next(true) else { panic!() };
        frames.ends_at(0);
        drop(begun);
        assert!(matches!(frames.next(true), Next::Done) && !frames.take(0));
        // An encoder that has stopped is waited for by nobody, and the other
        // way around.
        let frames = Frames::new(100, 2, 3);
        let helper = frames.join().unwrap();
        drop(Ends(&frames));
        assert!(helper.next().is_none() && matches!(frames.next(true), Next::Done) && !frames.take(0));
    }

    /// Only so many come, and only where they are worth it.
    #[test]
    fn a_few_help_where_it_is_worth_it() {
        let frames = Frames::new(100, 6, 3);
        assert_eq!((frames.share(), frames.room()), (Some(50.0), Some((100, 1))));
        let all: Vec<_> = (0..3).map(|_| frames.join().unwrap()).collect();
        assert!(frames.helped() && frames.join().is_none() && frames.share().is_none());
        drop(all);
        assert!(!frames.helped());
        frames.ends_at(WORTH - 1);
        assert_eq!(frames.share(), None);
    }
}
