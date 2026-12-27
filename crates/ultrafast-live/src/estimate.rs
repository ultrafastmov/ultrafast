//! What a render will cost before it runs: rendered minutes from the
//! document's format alone (and their price, where a service sets one), and
//! GPU seconds measured by rendering a sample of its frames (nothing is
//! encoded) on the renderer's own GPU, scaled to the whole range.
//!
//! `uf estimate` prints it; a render service answers `POST /v1/estimate`
//! with it, on the GPU it would render on.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::{Range, RangeInclusive};
use std::time::Instant;
use ultrafast_graph::{Document, Format};
use ultrafast_render::{Keeps, Mode, Renderer, WINDOW};

/// How many rendered minutes one minute of output counts as at this size:
/// 720p and below half, up to 1080p one, 4K three (and larger frames in
/// proportion to 4K's pixels).
pub fn minute_weight(width: u32, height: u32) -> f64 {
    let px = width as f64 * height as f64;
    const P720: f64 = 1280.0 * 720.0;
    const P1080: f64 = 1920.0 * 1080.0;
    const P4K: f64 = 3840.0 * 2160.0;
    if px <= P720 {
        0.5
    } else if px <= P1080 {
        1.0
    } else if px <= P4K {
        3.0
    } else {
        3.0 * px / P4K
    }
}

/// Rendered minutes, from the format alone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Price {
    /// Rendered minutes (output minutes weighted by size).
    pub minutes: f64,
}

/// What rendering seconds `[from, to]` of a document of this format counts as.
pub fn price(format: &Format, from: f64, to: f64) -> Price {
    let seconds = (to.min(format.duration) - from.max(0.0)).max(0.0);
    Price {
        minutes: seconds / 60.0 * minute_weight(format.width, format.height),
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// Range in seconds (default: the whole document).
    pub from: Option<f64>,
    pub to: Option<f64>,
    /// Frames to time, spread evenly over the range (every frame of a
    /// range with fewer than twice as many; with `memory` two of every twelve
    /// at most).
    pub samples: u32,
    /// The price of a rendered minute, for a service that bills; `None`
    /// (the default) quotes no price.
    pub usd_per_minute: Option<f64>,
    /// What the export writes (size, frame rate, quality level): priced at
    /// its size, timed with its motion blur, its frames counted at its rate
    /// (default: the document's own).
    pub target: Option<crate::output::Target>,
    /// Also find the GPU memory a worker needs (see [`Memory`]): renders
    /// more frames, looking for the heaviest.
    pub memory: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            from: None,
            to: None,
            samples: 64,
            usd_per_minute: None,
            target: None,
            memory: false,
        }
    }
}

/// The GPU memory an export takes, measured on sampled frames at its size
/// with its motion blur, each drawn as an export draws it. Frames that were
/// not sampled can need more.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// What one worker takes at its most on this GPU, on the heaviest frame
    /// found, its encoder included: the frame, the frames still in flight,
    /// and what it keeps from earlier frames of its window while there is
    /// room (up to a third of the GPU).
    pub worker_bytes: u64,
    /// Of that, what the frame and the frames in flight take with nothing
    /// kept for later frames: what is left when the GPU runs short and the
    /// rest is given back.
    #[serde(default)]
    pub least_bytes: u64,
    /// When the heaviest frame is (seconds).
    pub at: f64,
    /// The layers holding most on that frame, and their bytes: what it
    /// draws, and what it holds as it begins (the layers of the frames just
    /// before it, which it may let go of).
    pub largest: Vec<(String, u64)>,
    /// The GPU's memory, and what is free of it for this export now.
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// How many workers fit in what is free now (0: not even one).
    pub workers: u32,
    pub measured_frames: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    /// Rendered minutes (1080p minutes; 720p counts half, 4K three).
    pub minutes: f64,
    /// At [`Options::usd_per_minute`]; `None` where nothing is billed.
    pub usd: Option<f64>,
    /// GPU time for every frame of the range, from the sampled frames.
    pub gpu_seconds: f64,
    /// Seconds from the request to the first frame: planning, kernel
    /// compiles that are not cached yet, opening media, the frame itself.
    pub first_byte_s: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Seconds of output.
    pub seconds: f64,
    pub frames: u64,
    /// The GPU the frames were timed on.
    pub device: String,
    pub sampled_frames: u32,
    /// With [`Options::memory`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<Memory>,
}

/// The most workers `uf estimate` suggests and `--workers auto` goes to.
pub const MAX_WORKERS: usize = 8;

/// How many workers fit in `free`, each taking `least` and keeping `kept`
/// more from frame to frame while there is room: workers side by side share
/// a third of the GPU for what they keep, and a sixteenth of it stays free
/// for peaks and other programs.
pub fn workers_that_fit(least: u64, kept: u64, free: u64, total: u64) -> u32 {
    let room = free.saturating_sub(total / 16);
    (1..=MAX_WORKERS as u64)
        .take_while(|&n| n.saturating_mul(least.max(1)) + n.saturating_mul(kept).min(total / 3) <= room)
        .last()
        .unwrap_or(0) as u32
}

/// What an encoder takes beside its worker's renderer: the frames handed to
/// it and its reference pictures (about two dozen NV12 frames), and its
/// session.
pub fn encoder_bytes(width: u32, height: u32) -> u64 {
    width as u64 * height as u64 * 3 / 2 * 24 + (64 << 20)
}

/// What a worker takes beside its frames: its queue's own buffers, and its
/// encoder where the export writes video.
pub fn own_bytes(target: &crate::output::Target) -> u64 {
    let encoder = match target.video {
        Some(_) => encoder_bytes(target.width, target.height),
        None => 0,
    };
    (96 << 20) + encoder
}

/// So many frames are in flight at once in an export: what a frame lets go of
/// lives on until its slot in the ring comes round again.
const RING: u64 = ultrafast_gpu::FRAMES_IN_FLIGHT as u64;

/// Draws frames of an export as it draws them, and sees what memory they take.
struct Probe<'a> {
    renderer: &'a mut Renderer,
    doc: &'a Document,
    fps: f64,
    /// The frames of the export.
    all: Range<u64>,
    /// The film is drawn from windows of it (see [`WINDOW`]).
    windowed: bool,
    /// The last frame drawn, and what it peaked at.
    last: Option<(u64, u64)>,
    /// The places the export was followed to.
    places: BTreeMap<u64, Place>,
    /// The frames whose memory was measured.
    measured: BTreeSet<u64>,
    /// Frames submitted and not yet waited for, as many as an export keeps
    /// (a GPU waited on frame by frame clocks down), and whether each is
    /// timed.
    inflight: VecDeque<(ultrafast_gpu::Submitted, bool)>,
    /// GPU milliseconds of the frames timed, and how many.
    gpu_ms: f64,
    timed: u32,
}

/// Device memory at a frame's peak, and what was kept from earlier frames.
#[derive(Clone, Copy)]
struct Place {
    peak: u64,
    keeps: Keeps,
}

/// The heaviest frame around the place `by`: what it peaks at in the export, and
/// what it takes keeping as little as it can, with the layers it holds then.
struct Heaviest {
    at: u64,
    peak: u64,
    by: Place,
    least: u64,
    layers: Vec<(String, u64)>,
}

impl Heaviest {
    fn new(at: u64, peak: u64, by: Place) -> Self {
        Self {
            at,
            peak,
            by,
            least: 0,
            layers: Vec::new(),
        }
    }
}

impl Probe<'_> {
    /// The frames drawn from the same window of the film as `f`: each window
    /// holds what it alone holds.
    fn window(&self, f: u64) -> Range<u64> {
        if !self.windowed {
            return self.all.clone();
        }
        let of = |f: u64| (f as f64 / self.fps / WINDOW) as u64;
        let starts = |w: u64| {
            let near = (w as f64 * WINDOW * self.fps) as u64;
            (near.saturating_sub(1)..).find(|f| of(*f) >= w).unwrap_or(near)
        };
        starts(of(f)).max(self.all.start)..starts(of(f) + 1).min(self.all.end)
    }

    /// Draws frame `f` after whatever was drawn last, and returns the device
    /// memory it peaked at; `time`: its GPU time counts.
    fn draw(&mut self, f: u64, time: bool) -> Result<u64, String> {
        let device = self.renderer.device().clone();
        device.take_frame_peak();
        let drawn = self.renderer.submit_frame(self.doc, f as f64 / self.fps, false);
        let (sub, _) = drawn.map_err(|e| e.to_string())?;
        let peak = device.take_frame_peak();
        self.last = Some((f, peak));
        self.inflight.push_back((sub, time));
        while self.inflight.len() as u64 >= RING {
            self.take()?;
        }
        Ok(peak)
    }

    /// Waits for the oldest frame in flight.
    fn take(&mut self) -> Result<(), String> {
        if let Some((sub, timed)) = self.inflight.pop_front() {
            let ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
            if timed {
                self.gpu_ms += ms;
                self.timed += 1;
            }
        }
        Ok(())
    }

    fn note(&mut self, f: u64, peak: u64) {
        let keeps = self.renderer.keeps();
        self.places.insert(f, Place { peak, keeps });
        self.measured.insert(f);
    }

    /// Follows the export to frame `f`: drawn after the frames before it that are
    /// in flight then. Times it and the one before it, if that comes after its own.
    fn come_to(&mut self, f: u64) -> Result<(), String> {
        let next = self.last.map_or(0, |(at, _)| at + 1);
        let from = f.saturating_sub(RING - 1).max(self.window(f).start).max(next).min(f);
        let mut peak = 0;
        for k in from..=f {
            peak = self.draw(k, k + 1 >= f && (k > from || k == next))?;
        }
        self.note(f, peak);
        Ok(())
    }

    /// Follows it to frame `f` without the frames before it: those in flight are
    /// others of the film. If it is heavier than they are and may be among the
    /// heaviest, the next ones up to `end` too, until all in flight are of its own.
    fn glance(&mut self, f: u64, end: u64) -> Result<(), String> {
        let window = self.window(f);
        let before = self.last.filter(|(at, _)| window.contains(at));
        let before = before.map_or(0, |(_, peak)| peak);
        let most = self.places.values().map(|p| p.peak).max().unwrap_or(0);
        let (mut at, mut peak) = (f, self.draw(f, false)?);
        if peak > before / 10 * 11 && peak > most / 10 * 7 {
            for k in f + 1..end.min(f + RING) {
                let next = self.draw(k, false)?;
                if next > peak {
                    (at, peak) = (k, next);
                }
            }
        }
        self.note(at, peak);
        Ok(())
    }

    /// Goes back to the place `by`: on the way the export took, if what it held
    /// there is gone since (its window's last few places before it).
    fn back_to(&mut self, by: u64) -> Result<(), String> {
        const WAY: usize = 8;
        let window = self.window(by);
        if self.last.is_some_and(|(at, _)| window.contains(&at)) {
            return Ok(());
        }
        let way: Vec<u64> = self
            .places
            .range(window.start..by)
            .rev()
            .take(WAY)
            .map(|(f, _)| *f)
            .collect();
        for f in way.into_iter().rev() {
            self.draw(f, false)?;
        }
        Ok(())
    }

    /// The heaviest of the frames `all` near a place, drawn one after another (after
    /// those before them that are in flight then), and what it peaks at in an export
    /// that comes to that place with `keeps`.
    fn run(&mut self, all: RangeInclusive<u64>, keeps: Keeps) -> Result<(u64, u64), String> {
        let from = all.start().saturating_sub(RING).max(self.window(*all.start()).start);
        let mut heaviest = (*all.start(), 0);
        let mut had = self.renderer.keeps().work;
        for f in from..=*all.end() {
            let peak = self.draw(f, false)?;
            if !all.contains(&f) {
                had = self.renderer.keeps().work;
                continue;
            }
            self.measured.insert(f);
            let now = self.renderer.keeps();
            // (What grows here grows there as well.)
            let work = match now.work > had {
                true => now.work.max(keeps.work),
                false => keeps.work,
            };
            let peak = (peak + keeps.unused + work).saturating_sub(now.unused + now.work);
            if peak > heaviest.1 {
                heaviest = (f, peak);
            }
        }
        Ok(heaviest)
    }

    /// Draws `h` again keeping no more than the next frame reuses.
    fn least(&mut self, h: &mut Heaviest) -> Result<(), String> {
        self.renderer.set_frugal();
        let keeps = Keeps {
            unused: 0,
            ..h.by.keeps
        };
        // A frame's peak can be as it begins, holding the layers of the frame
        // before it (and what that one still held of the one before), before it
        // lets go of the ones it doesn't draw.
        if h.at > self.window(h.at).start {
            self.run(h.at - 1..=h.at - 1, keeps)?;
            held_by_layer(&mut h.layers, self.renderer.memory_by_layer());
        }
        let peak = self.draw(h.at, false)?;
        let now = self.renderer.keeps();
        h.least = (peak + keeps.work).saturating_sub(now.unused + now.work);
        held_by_layer(&mut h.layers, self.renderer.memory_by_layer());
        h.layers.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
        Ok(())
    }

    /// The place followed to that is heaviest, of those outside `looked`.
    fn heaviest(&self, looked: &[RangeInclusive<u64>]) -> Option<(u64, u64)> {
        let left = |f: &u64| !looked.iter().any(|r| r.contains(f));
        let all = self.places.iter().filter(|(f, _)| left(f));
        all.max_by_key(|(f, p)| (p.peak, std::cmp::Reverse(**f)))
            .map(|(f, p)| (*f, p.peak))
    }

    /// Looks for the heaviest frame around the place `by`, between the places on
    /// either side of it in its window: closer and closer, and at last at all of
    /// them one after another. `None` where that is not worth the search: it comes
    /// to less than `worth` without what was in flight as the export was followed
    /// to it.
    fn around(&mut self, by: u64, worth: u64) -> Result<Option<Heaviest>, String> {
        /// So near nothing is left out.
        const NEAR: u64 = 4;
        /// What is no more than this lighter is as heavy.
        const SAME: f64 = 0.98;
        self.back_to(by)?;
        let place = self.places[&by];
        let (_, own) = self.run(by..=by, place.keeps)?;
        if own < worth {
            return Ok(None);
        }
        let within = self.window(by);
        let below = self.places.range(within.start..by).next_back();
        let above = self.places.range(by + 1..within.end).next();
        let ends = (
            below.map_or(within.start, |(f, _)| *f),
            above.map_or(within.end - 1, |(f, _)| *f),
        );
        let mut seen = BTreeMap::from([(by, own)]);
        let mut best = by;
        let all = loop {
            let below = seen.range(..best).next_back().map_or(ends.0, |(f, _)| *f);
            let above = seen.range(best + 1..).next().map_or(ends.1, |(f, _)| *f);
            let halfway = [best - (best - below) / 2, best + (above - best) / 2];
            let far = halfway.into_iter().filter(|f| f.abs_diff(best) > NEAR);
            let far: Vec<u64> = far.collect();
            if far.is_empty() {
                break (below + 1).min(best)..=(above.saturating_sub(1)).max(best);
            }
            for f in &far {
                let (_, peak) = self.run(*f..=*f, place.keeps)?;
                seen.insert(*f, peak);
            }
            let was = best;
            let heavier = |f: &u64| (seen[f], std::cmp::Reverse(*f));
            best = far.iter().copied().chain([best]).max_by_key(heavier).unwrap_or(best);
            // (Wherever it is looked at it is the same.)
            let same = |f: &u64| seen[f] as f64 >= SAME * seen[&best] as f64;
            if same(&was) && far.iter().all(same) {
                break best..=best;
            }
        };
        let (at, peak) = self.run(all, place.keeps)?;
        // (Nor is it lighter than the place was as the export was followed there.)
        let (peak, at) = (peak, at).max((place.peak, by));
        Ok(Some(Heaviest::new(at, peak, place)))
    }

    /// From the place `by` on both ways as far as places get lighter: none of these
    /// is the heaviest of those around it.
    fn hill(&self, by: u64) -> RangeInclusive<u64> {
        const SAME: f64 = 0.98;
        let falls = |side: &mut dyn Iterator<Item = (&u64, &Place)>| {
            let mut least = self.places[&by].peak;
            let falls = side.take_while(|(_, p)| {
                let goes_on = p.peak as f64 * SAME <= least as f64;
                least = least.min(p.peak);
                goes_on
            });
            falls.last().map_or(by, |(f, _)| *f)
        };
        falls(&mut self.places.range(..by).rev())..=falls(&mut self.places.range(by + 1..))
    }
}

/// Adds to `seen` what each layer holds after a frame (`now`, from
/// [`Renderer::memory_by_layer`]): its textures together, at the most it
/// held after any of the frames, in the order first seen.
fn held_by_layer(seen: &mut Vec<(String, u64)>, now: Vec<(String, u64)>) {
    let mut index: std::collections::HashMap<String, usize> = seen
        .iter()
        .enumerate()
        .map(|(i, (what, _))| (what.clone(), i))
        .collect();
    let mut frame: Vec<u64> = vec![0; seen.len()];
    for (what, bytes) in now {
        let i = *index.entry(what).or_insert_with_key(|what| {
            seen.push((what.clone(), 0));
            frame.push(0);
            seen.len() - 1
        });
        frame[i] += bytes;
    }
    for (l, b) in seen.iter_mut().zip(frame) {
        l.1 = l.1.max(b);
    }
}

/// The frames in `first..last` where a node's window opens or closes, in
/// order.
pub(crate) fn cuts(doc: &Document, fps: f64, first: u64, last: u64) -> Vec<u64> {
    let mut at: Vec<u64> = doc
        .nodes
        .values()
        .filter_map(|n| n.timing.as_ref())
        .flat_map(|t| [t.in_point, t.out_point])
        .flatten()
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map(|s| (s * fps).round() as u64)
        .filter(|f| (first..last).contains(f))
        .collect();
    at.sort_unstable();
    at.dedup();
    at
}

/// The stretches of `first..last` between two times where a node's window opens
/// or closes, or a shot of the film's sequences starts or ends, a long one in
/// parts of about [`LONG`] seconds when the budget allows. Prefer the longest
/// part of each shot, then the longest remaining parts, up to `most` in all.
fn between_cuts(doc: &Document, fps: f64, first: u64, last: u64, most: usize) -> Vec<(u64, u64)> {
    let mut at = cuts(doc, fps, first, last);
    let shots = doc.shot_times().into_iter().flat_map(|(a, b)| [a, b]);
    let mut shots: Vec<u64> = shots
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map(|s| (s * fps).round() as u64)
        .filter(|f| (first..last).contains(f))
        .collect();
    at.extend(&shots);
    at.extend([first, last]);
    at.sort_unstable();
    at.dedup();
    shots.sort_unstable();
    // (So that those of a very long film go to all of it.)
    let long = ((LONG * fps) as u64).max((last - first) / most.max(1) as u64).max(1);
    let parts = |a: u64, b: u64| {
        let n = (b - a).div_ceil(long);
        (0..n).map(move |k| (a + (b - a) * k / n, a + (b - a) * (k + 1) / n))
    };
    let spans = at.windows(2).flat_map(|w| parts(w[0], w[1]));
    let mut spans: Vec<((u64, u64), bool)> = spans.map(|s| (s, false)).collect();
    let length = |(a, b): (u64, u64)| b - a;
    // Spans are in time order. Mark one per shot without searching every
    // shot again for each span. In a tie keep the first.
    for shot in spans.chunk_by_mut(|_, (s, _)| shots.binary_search(&s.0).is_err()) {
        if let Some((_, first)) = shot.iter_mut().rev().max_by_key(|(s, _)| length(*s)) {
            *first = true;
        }
    }
    spans.sort_by_key(|(s, of_shot)| std::cmp::Reverse((*of_shot, length(*s))));
    spans.truncate(most);
    let mut spans: Vec<(u64, u64)> = spans.into_iter().map(|(s, _)| s).collect();
    spans.sort_unstable();
    spans
}

/// Target spacing in seconds, subject to the sample budget.
const LONG: f64 = 4.0;
/// A film of no more frames is followed from the first to the last: a search
/// would hardly take fewer.
const WHOLE: u64 = 120;
/// A short film has one place of the evenly spread ones for so many frames.
const EVERY: u64 = 12;
/// Around so many of the heaviest places a heavier frame is looked for, if they are
/// no lighter than this part of the heaviest.
const TOPS: usize = 3;
const NEARLY: f64 = 0.85;

/// Finds the heaviest of frames `first..last` in an export and what it
/// takes: follows the export to evenly spread places and prioritizes one per shot,
/// in order, keeping what an export keeps (so what it holds from earlier frames
/// of their window builds up as it does), then looks closer and closer around the
/// heaviest of them. The evenly spread ones are timed as well (GPU milliseconds a
/// frame, frames timed). However long the film is, that comes to a few hundred
/// frames; a short one is drawn whole. `empty`: what the GPU held before the first
/// frame.
fn measure_memory(
    renderer: &mut Renderer,
    doc: &Document,
    target: &crate::output::Target,
    (first, last): (u64, u64),
    samples: u64,
    empty: u64,
    comes_to: &dyn Fn(f64, Option<f64>),
) -> Result<(Memory, (f64, u32)), String> {
    let device = renderer.device().clone();
    let budget = renderer.slot_budget();
    // As an export: nothing kept for seeking back.
    renderer.set_sequential(true);
    let total = last - first;
    let n = samples.clamp(1, total);
    let fps = target.fps.max(1.0);
    let mut p = Probe {
        renderer,
        doc,
        fps,
        all: first..last,
        windowed: !doc.shot_times().is_empty(),
        last: None,
        places: Default::default(),
        measured: Default::default(),
        inflight: Default::default(),
        gpu_ms: 0.0,
        timed: 0,
    };
    let measured = (|| -> Result<Heaviest, String> {
        // Evenly spread places, two frames timed in each, and a glance at the
        // middle of every stretch between two cuts (however short; of a long one,
        // of every part) that has no such place, in order.
        let whole = total <= WHOLE;
        let places = match whole {
            true => total,
            false => n.div_ceil(2).min(total.div_ceil(EVERY)),
        };
        let evenly = (0..places).map(|k| first + total * (2 * k + 1) / (2 * places));
        let mut order: Vec<(u64, Option<u64>)> = evenly.map(|f| (f, None)).collect();
        for (a, b) in between_cuts(doc, fps, first, last, 4 * n as usize) {
            if !order.iter().any(|(f, end)| end.is_none() && (a..b).contains(f)) {
                order.push(((a + b) / 2, Some(b)));
            }
        }
        order.sort_unstable();
        for (f, end) in order {
            // (From the last window it goes back to the heaviest.)
            let back = p.heaviest(&[]).filter(|_| p.window(f).end == last);
            comes_to(f as f64 / fps, back.map(|(f, _)| f as f64 / fps));
            match end {
                None => p.come_to(f)?,
                Some(end) => p.glance(f, end)?,
            }
        }
        // Closer and closer around the heaviest, and around the next that are
        // elsewhere and nearly as heavy.
        let most = p.heaviest(&[]).map_or(0, |(_, peak)| peak);
        let nearly = |peak: u64| (peak as f64 * NEARLY) as u64;
        let mut looked = Vec::new();
        let mut found: Vec<Heaviest> = Vec::new();
        if let (true, Some((at, peak))) = (whole, p.heaviest(&[])) {
            found.push(Heaviest::new(at, peak, p.places[&at]));
        }
        while !whole
            && found.len() < TOPS
            && looked.len() < 2 * TOPS
            && let Some((by, _)) = p.heaviest(&looked).filter(|(_, peak)| *peak >= nearly(most))
        {
            let own = found.iter().map(|h| h.peak).max().unwrap_or(0);
            match p.around(by, nearly(own))? {
                Some(h) => {
                    looked.push(p.hill(by));
                    found.push(h);
                }
                None => looked.push(by..=by),
            }
        }
        let heavier = |h: &Heaviest| (h.peak, std::cmp::Reverse(h.at));
        let mut h = found.into_iter().max_by_key(heavier).ok_or("no frame to measure")?;
        p.least(&mut h)?;
        while !p.inflight.is_empty() {
            p.take()?;
        }
        Ok(h)
    })();
    let measured_frames = p.measured.len() as u32;
    let (gpu_ms, timed) = (p.gpu_ms, p.timed);
    for (sub, _) in p.inflight {
        let _ = sub.wait();
    }
    renderer.set_sequential(false);
    renderer.set_slot_budget(budget);
    renderer.release_gpu();
    let mut h = measured?;
    h.layers.truncate(5);
    // Each worker's queue has buffers of its own, as this renderer's has.
    let own = own_bytes(target);
    let least_bytes = h.least.saturating_sub(empty) + own;
    let worker_bytes = h.peak.max(h.least).saturating_sub(empty) + own;
    let m = device.memory_state();
    let free = m.free() + device.memory_live();
    let memory = Memory {
        worker_bytes,
        least_bytes,
        at: h.at as f64 / fps,
        largest: h.layers,
        total_bytes: m.total,
        free_bytes: free,
        workers: workers_that_fit(least_bytes, worker_bytes - least_bytes, free, m.total),
        measured_frames,
    };
    Ok((memory, (gpu_ms / timed.max(1) as f64, timed)))
}

/// Draws the frame `first`: it pays for planning, compiles and opening media,
/// what a caller waits before the first byte (seconds). And warms the GPU up.
fn first_frame(renderer: &mut Renderer, doc: &Document, fps: f64, first: u64, total: u64) -> Result<f64, String> {
    let mut draw = |f: u64| {
        renderer
            .submit_frame(doc, f as f64 / fps, false)
            .and_then(|(sub, _)| sub.wait().map_err(Into::into))
            .map_err(|e| e.to_string())
    };
    let t0 = Instant::now();
    draw(first)?;
    let first_byte = t0.elapsed().as_secs_f64();
    // A GPU that was idle runs its first frames at low clocks: warm it
    // up (untimed) for a moment first, as an export's first frames do.
    let warm = Instant::now();
    let mut frame = first;
    while warm.elapsed().as_secs_f64() < 0.2 && frame < first + 30.min(total) {
        draw(frame)?;
        frame += 1;
    }
    Ok(first_byte)
}

/// GPU milliseconds a frame of `first..last` takes, and of how many frames
/// that is.
fn time_frames(
    renderer: &mut Renderer,
    doc: &Document,
    fps: f64,
    (first, last): (u64, u64),
    samples: u64,
    comes_to: &dyn Fn(f64, Option<f64>),
) -> Result<(f64, u32), String> {
    // The frames to time: all of them for a short range, otherwise one
    // in the middle of each of `samples` equal spans (a film's cost
    // swings frame to frame: motion blur takes more samples on fast
    // moves, layers come and go). Each timed frame follows its own
    // previous frame, untimed, so it costs what it does in an export
    // (layers that held still are reused, a simulation has caught up).
    let total = last - first;
    let samples = samples.min(total);
    let plan: Vec<(u64, bool)> = if total <= samples * 2 {
        (first..last).map(|f| (f, true)).collect()
    } else {
        (0..samples)
            .flat_map(|k| {
                let f = first + ((k as f64 + 0.5) * total as f64 / samples as f64) as u64;
                let f = f.clamp(first + 1, last - 1);
                [(f - 1, false), (f, true)]
            })
            .collect()
    };
    // A few frames in flight, as an export keeps them: a GPU waited on
    // frame by frame clocks down.
    const IN_FLIGHT: usize = 3;
    let mut gpu_ms = 0.0;
    let mut timed = 0u32;
    let mut inflight = VecDeque::new();
    let mut take = |sub: ultrafast_gpu::Submitted, timed_frame: bool| -> Result<(), String> {
        let ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
        if timed_frame {
            gpu_ms += ms;
            timed += 1;
        }
        Ok(())
    };
    for (frame, timed_frame) in plan {
        let t = frame as f64 / fps;
        comes_to(t, None);
        renderer.set_run_up(!timed_frame);
        let (sub, _) = renderer.submit_frame(doc, t, false).map_err(|e| e.to_string())?;
        inflight.push_back((sub, timed_frame));
        while inflight.len() >= IN_FLIGHT {
            let (sub, timed_frame) = inflight.pop_front().unwrap();
            take(sub, timed_frame)?;
        }
    }
    for (sub, timed_frame) in inflight {
        take(sub, timed_frame)?;
    }
    drop(take);
    if timed == 0 {
        // A one-frame range: its only frame was the seek.
        let (sub, _) = renderer
            .submit_frame(doc, first as f64 / fps, false)
            .map_err(|e| e.to_string())?;
        gpu_ms += sub.wait().map_err(|e| e.to_string())?.gpu_ms;
        timed = 1;
    }
    Ok((gpu_ms / timed as f64, timed))
}

/// Estimates a render of `doc` on `renderer` (whose base directory is set
/// for the document's files). Leaves the renderer in the mode and at the
/// size it found it.
pub fn estimate(renderer: &mut Renderer, doc: &Document, opts: &Options) -> Result<Estimate, String> {
    let fmt = doc.format;
    let target = opts.target.unwrap_or_else(|| crate::output::Target::of(&fmt));
    // The quality level's motion blur, as the export renders it.
    let tuned;
    let mb = target.quality.motion_blur(fmt.motion_blur);
    let doc = if mb != fmt.motion_blur.filter(|m| m.samples > 1) {
        tuned = doc.with_blur(mb);
        &tuned
    } else {
        doc
    };
    let from = opts.from.unwrap_or(0.0).clamp(0.0, fmt.duration);
    let to = opts.to.unwrap_or(fmt.duration).clamp(from, fmt.duration);
    let fps = target.fps.max(1.0);
    let first = (from * fps).round() as u64;
    let last = ((to * fps).round() as u64).max(first + 1);
    let total = last - first;
    let time_of = |f: u64| f as f64 / fps;
    // Priced at the size written; sound alone as the smallest.
    let (w, h) = match target.video {
        Some(_) => (target.width, target.height),
        None => (1, 1),
    };
    let price = price(
        &Format {
            width: w,
            height: h,
            ..fmt
        },
        from,
        to,
    );

    let prev_mode = renderer.mode();
    renderer.set_mode(Mode::Exact);
    // Timed at the size the export draws (4K costs what 4K costs).
    let own_size = renderer.output_size();
    if target.video.is_some() && !target.native_size(&fmt) {
        renderer.set_output_size(Some((target.width, target.height)));
    }
    // (What comes next is laid out meanwhile, as in an export.)
    let measured = renderer.while_laid_out(doc, |renderer, layouts, beside| {
        let comes_to =
            |t: f64, then: Option<f64>| layouts.on_the_way(t, (t + beside as f64 * WINDOW).min(time_of(last)), then);
        comes_to(time_of(first), None);
        if opts.memory {
            renderer.release_gpu();
        }
        let empty = renderer.device().memory_live();
        let first_byte = first_frame(renderer, doc, fps, first, total)?;
        let samples = opts.samples.max(1) as u64;
        if opts.memory {
            // (Timed as the memory is measured, in order as an export goes.)
            let (memory, timed) = measure_memory(renderer, doc, &target, (first, last), samples, empty, &comes_to)?;
            return Ok((first_byte, timed, Some(memory)));
        }
        let timed = time_frames(renderer, doc, fps, (first, last), samples, &comes_to)?;
        Ok::<_, String>((first_byte, timed, None))
    });
    renderer.set_run_up(false);
    renderer.set_mode(prev_mode);
    renderer.set_output_size(own_size);
    let (first_byte_s, (ms_per_frame, sampled_frames), memory) = measured?;
    Ok(Estimate {
        minutes: price.minutes,
        usd: opts.usd_per_minute.map(|rate| price.minutes * rate),
        gpu_seconds: ms_per_frame * total as f64 / 1000.0,
        first_byte_s,
        width: target.width,
        height: target.height,
        fps: target.fps,
        seconds: to - from,
        frames: total,
        device: renderer.device().name().to_string(),
        sampled_frames,
        memory,
    })
}

/// Rounds for display: `0.2`, `0.06`, `1.25`, `12`.
fn short(x: f64) -> String {
    let s = if x >= 10.0 {
        format!("{x:.1}")
    } else if x >= 0.1 {
        format!("{x:.2}")
    } else {
        format!("{x:.3}")
    };
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    };
    if s.is_empty() || s == "0" && x > 0.0 {
        format!("{x:.1e}")
    } else {
        s
    }
}

/// Dollars for display: `$0.006`, `$0.30`, `$12.40`.
/// Rounded up, so a bill never comes to more than the quote shown.
pub fn usd_text(usd: f64) -> String {
    let up = |x: f64, scale: f64| (x * scale - 1e-9).ceil().max(0.0) / scale;
    if usd < 0.1 {
        format!("${:.3}", up(usd, 1000.0))
    } else {
        format!("${:.2}", up(usd, 100.0))
    }
}

impl Memory {
    /// What `uf estimate --memory` adds.
    pub fn text(&self) -> String {
        use ultrafast_gpu::human_bytes as b;
        let fit = match self.workers {
            0 => "not even one worker fits now".to_string(),
            1 => "1 worker fits now".to_string(),
            n if n as usize == MAX_WORKERS => format!("{n} workers or more fit now"),
            n => format!("{n} workers fit now"),
        };
        let layers: Vec<String> = self
            .largest
            .iter()
            .map(|(what, n)| format!("{what} {}", b(*n)))
            .collect();
        format!(
            "gpu memory {} a worker at its most ({} keeping nothing for later frames), at {:.2} s ({} frames measured) · {} free of {}: {fit}\nlargest there: {}",
            b(self.worker_bytes),
            b(self.least_bytes),
            self.at,
            self.measured_frames,
            b(self.free_bytes),
            b(self.total_bytes),
            if layers.is_empty() {
                "nothing".into()
            } else {
                layers.join(", ")
            },
        )
    }
}

impl Estimate {
    /// The three lines `uf estimate` prints, after the document's name.
    pub fn text(&self, name: &str) -> String {
        let price = self.usd.map(|usd| format!(" · {}", usd_text(usd))).unwrap_or_default();
        let memory = self
            .memory
            .as_ref()
            .map(|m| format!("\n{}", m.text()))
            .unwrap_or_default();
        format!(
            "{name} · {}×{} · {} fps · {:.1} s\n{} rendered minutes{price}\ngpu {} s on {} · about {} s to the first byte{memory}",
            self.width,
            self.height,
            short(self.fps),
            self.seconds,
            short(self.minutes),
            short(self.gpu_seconds),
            self.device,
            short(self.first_byte_s.max(0.1)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(w: u32, h: u32, d: f64) -> Format {
        Format {
            width: w,
            height: h,
            fps: 30.0,
            duration: d,
            motion_blur: None,
        }
    }

    #[test]
    fn every_shot_is_sampled() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":20},"output":"b","nodes":{
            "a":{"op":"solid","params":{},"timing":{"in":2,"out":4}},
            "b":{"op":"over","inputs":{"fg":"a","bg":"a"},"timing":{"in":13,"out":13.1}}}}"#,
        )
        .unwrap();
        // (A long stretch in parts of four seconds at most.)
        let first = [(0, 60), (60, 120), (120, 210), (210, 300), (300, 390)];
        let all = [&first[..], &[(390, 393), (393, 496), (496, 600)]].concat();
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 100), all);
        // The longest, when there are too many.
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 2), [(120, 390), (393, 600)]);
        assert_eq!(between_cuts(&doc, 30.0, 100, 110, 100), [(100, 110)]);
        // The shots of the film's sequence too.
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":20},"output":"g","nodes":{
            "a":{"op":"solid","params":{}},
            "s":{"op":"sequence","items":[{"source":"a","duration":2},{"source":"a","duration":8},{"source":"a"}]},
            "w":{"op":"solid","params":{},"timing":{"in":4,"out":7}},
            "o":{"op":"over","inputs":{"fg":"w","bg":"s"}},
            "g":{"op":"grain","inputs":{"source":"o"}}}}"#,
        )
        .unwrap();
        let last = [(300, 400), (400, 500), (500, 600)];
        let all = [&[(0, 60), (60, 120), (120, 210), (210, 300)], &last[..]].concat();
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 100), all);
        // The longest of each shot first, however short they are.
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 3), [(0, 60), (120, 210), (300, 450)]);
    }

    #[test]
    fn workers_leave_room_for_peaks() {
        const GB: u64 = 1 << 30;
        // 2 GB of a 32 GB card stay free.
        assert_eq!(workers_that_fit(8 * GB, 0, 32 * GB, 32 * GB), 3);
        assert_eq!(workers_that_fit(8 * GB, 0, 9 * GB, 32 * GB), 0);
        assert_eq!(workers_that_fit(GB / 2, 0, 30 * GB, 32 * GB), MAX_WORKERS as u32);
        assert_eq!(workers_that_fit(GB, 0, GB, 32 * GB), 0);
        // What workers keep while there is room comes out of one third of
        // the GPU, however many there are.
        assert_eq!(workers_that_fit(8 * GB, 6 * GB, 32 * GB, 32 * GB), 2);
        assert_eq!(workers_that_fit(4 * GB, 10 * GB, 32 * GB, 32 * GB), 4);
        assert_eq!(workers_that_fit(4 * GB, 10 * GB, 15 * GB, 32 * GB), 0);
        assert_eq!(workers_that_fit(4 * GB, 10 * GB, 16 * GB, 32 * GB), 1);
    }

    #[test]
    fn prices_by_size() {
        // 12 s of 1080x1920 is 0.2 minutes.
        let p = price(&fmt(1080, 1920, 12.0), 0.0, 12.0);
        assert!((p.minutes - 0.2).abs() < 1e-9);
        assert_eq!(usd_text(p.minutes * 0.03), "$0.006");
        assert_eq!(short(p.minutes), "0.2");
        assert_eq!(minute_weight(1280, 720), 0.5);
        assert_eq!(minute_weight(1080, 1080), 1.0);
        assert_eq!(minute_weight(3840, 2160), 3.0);
        assert_eq!(minute_weight(2160, 3840), 3.0);
        // A range prices only its seconds.
        let p = price(&fmt(1920, 1080, 60.0), 30.0, 90.0);
        assert!((p.minutes - 0.5).abs() < 1e-9);
        assert_eq!(usd_text(0.3), "$0.30");
        assert_eq!(usd_text(0.0075), "$0.008");
        assert_eq!(usd_text(0.0001), "$0.001");
    }
}
