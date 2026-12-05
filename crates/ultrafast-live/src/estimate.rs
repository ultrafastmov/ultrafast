//! What a render will cost before it runs: rendered minutes from the
//! document's format alone (and their price, where a service sets one), and
//! GPU seconds measured by rendering a sample of its frames (nothing is
//! encoded) on the renderer's own GPU, scaled to the whole range.
//!
//! `uf estimate` prints it; a render service answers `POST /v1/estimate`
//! with it, on the GPU it would render on.

use serde::{Deserialize, Serialize};
use std::time::Instant;
use ultrafast_graph::{Document, Format};
use ultrafast_render::{Mode, Renderer};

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
    /// range with fewer than twice as many).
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
/// with its motion blur. Frames that were not sampled can need more.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// What one worker needs on the heaviest frame found, its encoder
    /// included. It keeps more than this from frame to frame while there
    /// is room.
    pub worker_bytes: u64,
    /// When the heaviest frame is (seconds).
    pub at: f64,
    /// The layers holding most on that frame, and their bytes.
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

/// How many workers of `each` bytes fit in `free`, leaving a sixteenth of
/// the GPU for peaks and other programs.
pub fn workers_that_fit(each: u64, free: u64, total: u64) -> u32 {
    (free.saturating_sub(total / 16) / each.max(1)).min(MAX_WORKERS as u64) as u32
}

/// What an encoder takes beside its worker's renderer: the frames handed to
/// it and its reference pictures (about two dozen NV12 frames), and its
/// session.
pub fn encoder_bytes(width: u32, height: u32) -> u64 {
    width as u64 * height as u64 * 3 / 2 * 24 + (64 << 20)
}

/// The frames whose memory has been measured.
struct Probe<'a> {
    renderer: &'a mut Renderer,
    doc: &'a Document,
    fps: f64,
    first: u64,
    /// Device memory each frame peaked at.
    peaks: std::collections::BTreeMap<u64, u64>,
    heaviest: u64,
    largest: Vec<(String, u64)>,
}

impl Probe<'_> {
    /// Renders frame `f` after the one before it (what is kept from that
    /// one is part of the peak).
    fn frame(&mut self, f: u64) -> Result<(), String> {
        if self.peaks.contains_key(&f) {
            return Ok(());
        }
        let device = self.renderer.device().clone();
        self.renderer.drop_kept();
        for k in f.saturating_sub(1).max(self.first)..=f {
            device.take_frame_peak();
            let (sub, _) = self
                .renderer
                .submit_frame(self.doc, k as f64 / self.fps, false)
                .map_err(|e| e.to_string())?;
            sub.wait().map_err(|e| e.to_string())?;
            let peak = device.take_frame_peak();
            let seen = self.peaks.entry(k).or_default();
            *seen = peak.max(*seen);
            if peak > self.heaviest {
                self.heaviest = peak;
                self.largest = self.renderer.memory_by_layer();
                self.largest.truncate(5);
            }
        }
        Ok(())
    }

    /// The frames measured heaviest.
    fn top(&self, n: usize) -> Vec<u64> {
        let mut v: Vec<(&u64, &u64)> = self.peaks.iter().collect();
        v.sort_by_key(|(_, peak)| std::cmp::Reverse(**peak));
        v.into_iter().take(n).map(|(f, _)| *f).collect()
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

/// The middle frame of every stretch of `first..last` between two times
/// where a node's window opens or closes, or a shot of the film's
/// sequences starts or ends (the longest `most` of them).
fn between_cuts(doc: &Document, fps: f64, first: u64, last: u64, most: u64) -> Vec<u64> {
    let mut at = cuts(doc, fps, first, last);
    let shots = doc.shot_times().into_iter().flat_map(|(a, b)| [a, b]);
    at.extend(
        shots
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(|s| (s * fps).round() as u64)
            .filter(|f| (first..last).contains(f)),
    );
    at.extend([first, last]);
    at.sort_unstable();
    at.dedup();
    let mut spans: Vec<(u64, u64)> = at.windows(2).map(|w| (w[0], w[1])).collect();
    spans.sort_by_key(|(a, b)| std::cmp::Reverse(b - a));
    spans.truncate(most as usize);
    let mut frames: Vec<u64> = spans.into_iter().map(|(a, b)| (a + b) / 2).collect();
    frames.sort_unstable();
    frames
}

/// Finds the heaviest of frames `first..last` and what it needs: evenly
/// spread samples and one in every shot, then closer and closer around the
/// heaviest of them.
fn measure_memory(
    renderer: &mut Renderer,
    doc: &Document,
    target: &crate::output::Target,
    first: u64,
    last: u64,
    samples: u64,
) -> Result<Memory, String> {
    renderer.release_gpu();
    let device = renderer.device().clone();
    let empty = device.memory_live();
    let budget = renderer.slot_budget();
    renderer.set_frugal();
    let total = last - first;
    let n = samples.clamp(1, total);
    let mut p = Probe {
        renderer,
        doc,
        fps: target.fps.max(1.0),
        first,
        peaks: Default::default(),
        heaviest: 0,
        largest: Vec::new(),
    };
    let measured = (|| -> Result<(), String> {
        for k in 0..n {
            p.frame(first + total * (2 * k + 1) / (2 * n))?;
        }
        // The middle of every stretch between two cuts, however short.
        for f in between_cuts(doc, p.fps, first, last, 4 * n) {
            p.frame(f)?;
        }
        let mut step = total / n / 2;
        while step >= 1 {
            for f in p.top(3) {
                p.frame(f.saturating_sub(step).max(first))?;
                p.frame((f + step).min(last - 1))?;
            }
            step /= 2;
        }
        Ok(())
    })();
    let at = p.top(1).first().map_or(0.0, |f| *f as f64 / p.fps);
    let (heaviest, largest, measured_frames) = (p.heaviest, p.largest, p.peaks.len() as u32);
    renderer.set_slot_budget(budget);
    renderer.release_gpu();
    measured?;
    // Each worker's queue has buffers of its own, as this renderer's has.
    let encoder = match target.video {
        Some(_) => encoder_bytes(target.width, target.height),
        None => 0,
    };
    let worker_bytes = heaviest.saturating_sub(empty) + (96 << 20) + encoder;
    let m = device.memory_state();
    let free = m.free() + device.memory_live();
    Ok(Memory {
        worker_bytes,
        at,
        largest,
        total_bytes: m.total,
        free_bytes: free,
        workers: workers_that_fit(worker_bytes, free, m.total),
        measured_frames,
    })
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
        let mut d = doc.fork();
        d.format.motion_blur = mb;
        tuned = d;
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
    let result = (|| -> Result<(f64, f64, u32), String> {
        // The first frame pays for planning, compiles and opening media:
        // what a caller waits before the first byte.
        let t0 = Instant::now();
        renderer
            .submit_frame(doc, time_of(first), false)
            .and_then(|(sub, _)| sub.wait().map_err(Into::into))
            .map_err(|e| e.to_string())?;
        let first_byte = t0.elapsed().as_secs_f64();
        // A GPU that was idle runs its first frames at low clocks: warm it
        // up (untimed) for a moment first, as an export's first frames do.
        let warm = Instant::now();
        let mut frame = first;
        while warm.elapsed().as_secs_f64() < 0.2 && frame < first + 30.min(total) {
            let (sub, _) = renderer
                .submit_frame(doc, time_of(frame), false)
                .map_err(|e| e.to_string())?;
            sub.wait().map_err(|e| e.to_string())?;
            frame += 1;
        }

        // The frames to time: all of them for a short range, otherwise one
        // in the middle of each of `samples` equal spans (a film's cost
        // swings frame to frame: motion blur takes more samples on fast
        // moves, layers come and go). Each timed frame follows its own
        // previous frame, untimed, so it costs what it does in an export
        // (layers that held still are reused, a simulation has caught up).
        let samples = (opts.samples.max(1) as u64).min(total);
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
        let mut inflight = std::collections::VecDeque::new();
        let mut take = |sub: ultrafast_gpu::Submitted, timed_frame: bool| -> Result<(), String> {
            let ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
            if timed_frame {
                gpu_ms += ms;
                timed += 1;
            }
            Ok(())
        };
        for (frame, timed_frame) in plan {
            let (sub, _) = renderer
                .submit_frame(doc, time_of(frame), false)
                .map_err(|e| e.to_string())?;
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
                .submit_frame(doc, time_of(first), false)
                .map_err(|e| e.to_string())?;
            gpu_ms += sub.wait().map_err(|e| e.to_string())?.gpu_ms;
            timed = 1;
        }
        Ok((first_byte, gpu_ms / timed as f64, timed))
    })();
    let memory = match (&result, opts.memory) {
        (Ok(_), true) => Some(measure_memory(
            renderer,
            doc,
            &target,
            first,
            last,
            opts.samples.max(1) as u64,
        )),
        _ => None,
    };
    renderer.set_mode(prev_mode);
    renderer.set_output_size(own_size);
    let (first_byte_s, ms_per_frame, sampled_frames) = result?;
    let memory = memory.transpose()?;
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
            "gpu memory {} a worker, at its most at {:.2} s ({} frames measured) · {} free of {}: {fit}\nlargest there: {}",
            b(self.worker_bytes),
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
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 100), [30, 90, 255, 391, 496]);
        // The longest, when there are too many.
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 2), [255, 496]);
        assert_eq!(between_cuts(&doc, 30.0, 100, 110, 100), [105]);
        // The shots of the film's sequence too.
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":20},"output":"g","nodes":{
            "a":{"op":"solid","params":{}},
            "s":{"op":"sequence","items":[{"source":"a","duration":2},{"source":"a","duration":8},{"source":"a"}]},
            "g":{"op":"grain","inputs":{"source":"s"}}}}"#,
        )
        .unwrap();
        assert_eq!(between_cuts(&doc, 30.0, 0, 600, 100), [30, 180, 450]);
    }

    #[test]
    fn workers_leave_room_for_peaks() {
        const GB: u64 = 1 << 30;
        // 2 GB of a 32 GB card stay free.
        assert_eq!(workers_that_fit(8 * GB, 32 * GB, 32 * GB), 3);
        assert_eq!(workers_that_fit(8 * GB, 9 * GB, 32 * GB), 0);
        assert_eq!(workers_that_fit(GB / 2, 30 * GB, 32 * GB), MAX_WORKERS as u32);
        assert_eq!(workers_that_fit(GB, GB, 32 * GB), 0);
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
