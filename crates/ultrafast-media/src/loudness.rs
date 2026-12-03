//! How loud sound is, as broadcasters measure it (ITU-R BS.1770-4), and a
//! limiter that keeps its peaks under a ceiling. Interleaved stereo at 48 kHz.

use crate::audio::{CHANNELS, RATE};

const _: () = assert!(CHANNELS == 2 && RATE == 48_000);

/// Decibels as a factor.
pub fn db(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

/// Two second-order filters in a row: the weighting of BS.1770 (a head's
/// shadow, then less of the lows) at 48 kHz.
#[derive(Clone, Copy, Default)]
struct Weighting {
    a: [f64; 2],
    b: [f64; 2],
}

impl Weighting {
    fn run(&mut self, x: f64) -> f64 {
        let w = x + 1.690_659_293_182_41 * self.a[0] - 0.732_480_774_215_85 * self.a[1];
        let y = 1.535_124_859_586_97 * w - 2.691_696_189_406_38 * self.a[0] + 1.198_392_810_852_85 * self.a[1];
        self.a = [w, self.a[0]];
        let w = y + 1.990_047_454_833_98 * self.b[0] - 0.990_072_250_366_21 * self.b[1];
        let z = w - 2.0 * self.b[0] + self.b[1];
        self.b = [w, self.b[0]];
        z
    }
}

/// Frames of a step between gating blocks (100 ms), and steps to a block.
const STEP: usize = RATE as usize / 10;
const STEPS: usize = 4;

/// Measures integrated loudness (LUFS), fed in order.
#[derive(Default)]
pub struct Meter {
    filters: [Weighting; CHANNELS],
    /// Energy of the step being filled, and frames in it.
    sum: f64,
    frames: usize,
    /// Mean square of every whole step.
    steps: Vec<f64>,
}

impl Meter {
    pub fn add(&mut self, samples: &[f32]) {
        for f in samples.chunks_exact(CHANNELS) {
            for (x, w) in f.iter().zip(&mut self.filters) {
                let y = w.run(*x as f64);
                self.sum += y * y;
            }
            self.frames += 1;
            if self.frames == STEP {
                self.steps.push(self.sum / STEP as f64);
                (self.sum, self.frames) = (0.0, 0);
            }
        }
    }

    /// Integrated loudness of what was fed (None: silence, or too short).
    pub fn integrated(&self) -> Option<f64> {
        let lufs = |power: f64| -0.691 + 10.0 * power.log10();
        let blocks: Vec<f64> = self
            .steps
            .windows(STEPS)
            .map(|w| w.iter().sum::<f64>() / STEPS as f64)
            .filter(|p| lufs(*p) > -70.0)
            .collect();
        let mean = |b: &[f64]| b.iter().sum::<f64>() / b.len() as f64;
        if blocks.is_empty() {
            return None;
        }
        let gate = lufs(mean(&blocks)) - 10.0;
        let loud: Vec<f64> = blocks.into_iter().filter(|p| lufs(*p) > gate).collect();
        (!loud.is_empty()).then(|| lufs(mean(&loud)))
    }
}

/// Values between samples, and the samples each is worked out from.
const BETWEEN: usize = 4;
const TAPS: usize = 24;

/// A windowed sinc for each place between two samples.
fn kernel() -> [[f64; TAPS]; BETWEEN] {
    std::array::from_fn(|k| {
        let at = k as f64 / BETWEEN as f64;
        let mut row: [f64; TAPS] = std::array::from_fn(|i| {
            // (The value lies `at` past the middle tap.)
            let x = i as f64 - (TAPS / 2 - 1) as f64 - at;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let w = (std::f64::consts::PI * x / TAPS as f64).cos();
            sinc * w * w
        });
        let sum: f64 = row.iter().sum();
        row.iter_mut().for_each(|v| *v /= sum);
        row
    })
}

/// Follows the true peak: the highest the wave gets between samples too.
pub struct Peaks {
    kernel: [[f64; TAPS]; BETWEEN],
    past: [[f64; TAPS]; CHANNELS],
}

impl Default for Peaks {
    fn default() -> Self {
        Peaks {
            kernel: kernel(),
            past: [[0.0; TAPS]; CHANNELS],
        }
    }
}

impl Peaks {
    /// Samples it looks ahead: the peak given for a frame is that of the wave
    /// this many frames before it.
    pub const DELAY: usize = TAPS / 2;

    /// The peak over all channels from the frame [`Peaks::DELAY`] back to
    /// the one after it, once `frame` is heard.
    pub fn next(&mut self, frame: &[f32]) -> f64 {
        let mut top: f64 = 0.0;
        for (x, past) in frame.iter().zip(&mut self.past) {
            past.copy_within(1.., 0);
            past[TAPS - 1] = *x as f64;
            for row in &self.kernel {
                let v: f64 = row.iter().zip(past.iter()).map(|(a, b)| a * b).sum();
                top = top.max(v.abs());
            }
        }
        top
    }
}

/// The true peak of `samples` (1 is full scale).
pub fn true_peak(samples: &[f32]) -> f64 {
    let mut p = Peaks::default();
    let end = [0.0f32; CHANNELS];
    let mut top: f64 = 0.0;
    for f in samples
        .chunks_exact(CHANNELS)
        .chain(std::iter::repeat_n(&end[..], Peaks::DELAY))
    {
        top = top.max(p.next(f));
    }
    top
}

/// Frames a limiter's gain is worked out for at once (1 ms).
pub const HOP: usize = RATE as usize / 1000;
/// It starts turning down this long before a peak, and comes back by a
/// factor of e in this many hops after one.
const AHEAD: usize = 5;
const BACK: f64 = 80.0;

/// The gain at every hop's edge (and between them, along straight lines)
/// that keeps peaks under `ceiling`. `peaks`: the true peak of each hop.
pub fn limiter(peaks: &[f32], ceiling: f64) -> Vec<f32> {
    let need = |k: usize| match peaks.get(k) {
        Some(p) if *p as f64 > ceiling => ceiling / *p as f64,
        _ => 1.0,
    };
    // An edge belongs to the hops on both sides of it.
    let mut gain: Vec<f64> = (0..=peaks.len())
        .map(|k| {
            let before = if k > 0 { need(k - 1) } else { 1.0 };
            before.min(need(k))
        })
        .collect();
    // Down in time for each peak, and slowly back after it.
    let step = 1.0 / AHEAD as f64;
    for k in (0..gain.len().saturating_sub(1)).rev() {
        let next = gain[k + 1];
        // (Steeper for a deep one, so it is always reached.)
        gain[k] = gain[k].min(next + (1.0 - next) * step);
    }
    let back = 1.0 - (-1.0 / BACK).exp();
    for k in 1..gain.len() {
        let was = gain[k - 1];
        gain[k] = gain[k].min(was + (1.0 - was) * back);
    }
    gain.into_iter().map(|g| g as f32).collect()
}

/// `gain` (a value every `hop` frames, straight between) at `frame`.
pub fn gain_at(gain: &[f32], hop: usize, frame: usize) -> f32 {
    let k = frame / hop;
    let u = (frame % hop) as f32 / hop as f32;
    match (gain.get(k), gain.get(k + 1)) {
        (Some(a), Some(b)) => a + (b - a) * u,
        (Some(a), None) => *a,
        _ => gain.last().copied().unwrap_or(1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, amp: f64, secs: f64, phase: f64) -> Vec<f32> {
        (0..(secs * RATE as f64) as usize)
            .flat_map(|i| {
                let v = amp * (std::f64::consts::TAU * hz * i as f64 / RATE as f64 + phase).sin();
                [v as f32; 2]
            })
            .collect()
    }

    fn lufs(samples: &[f32]) -> Option<f64> {
        let mut m = Meter::default();
        m.add(samples);
        m.integrated()
    }

    #[test]
    fn the_standards_own_examples() {
        // EBU Tech 3341, cases 1 and 2: a 1 kHz stereo tone at -23 dBFS is
        // -23 LUFS, at -33 dBFS -33 LUFS.
        for level in [-23.0, -33.0] {
            let got = lufs(&tone(1000.0, db(level), 20.0, 0.0)).unwrap();
            assert!((got - level).abs() < 0.1, "{level}: {got}");
        }
        // Case 3: quiet stretches around a loud one don't count.
        let mut s = tone(1000.0, db(-36.0), 10.0, 0.0);
        s.extend(tone(1000.0, db(-23.0), 60.0, 0.0));
        s.extend(tone(1000.0, db(-36.0), 10.0, 0.0));
        assert!((lufs(&s).unwrap() + 23.0).abs() < 0.1);
        assert_eq!(lufs(&vec![0.0; 96_000]), None);
        // Fed in pieces it is the same.
        let s = tone(440.0, 0.3, 3.0, 0.0);
        let mut m = Meter::default();
        s.chunks(1234).for_each(|c| m.add(c));
        assert_eq!(m.integrated(), lufs(&s));
    }

    #[test]
    fn peaks_between_samples_are_found() {
        // A quarter of the rate, 45 degrees off: samples at 0.707, peaks at 1.
        let s = tone(12_000.0, 1.0, 0.5, std::f64::consts::FRAC_PI_4);
        let sample = s.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!((sample - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        // (The middle, past where it starts at once.)
        let peak = true_peak(&s[4800..s.len() - 4800]);
        assert!((20.0 * peak.log10()).abs() < 0.4, "{peak}");
        let low = true_peak(&tone(997.0, 0.5, 0.5, 0.0));
        assert!((low - 0.5).abs() < 0.01, "{low}");
    }

    #[test]
    fn a_limiter_keeps_peaks_under_and_leaves_the_rest() {
        let mut s = tone(220.0, 0.4, 2.0, 0.0);
        for v in &mut s[96_000..97_000] {
            *v *= 4.0;
        }
        let mut p = Peaks::default();
        let frames = s.len() / CHANNELS;
        let mut hops = vec![0.0f32; frames.div_ceil(HOP)];
        for (i, f) in s.chunks_exact(CHANNELS).enumerate() {
            let top = p.next(f) as f32;
            for at in [i.saturating_sub(Peaks::DELAY), i.saturating_sub(Peaks::DELAY) + 1] {
                hops[at / HOP] = hops[at / HOP].max(top);
            }
        }
        let ceiling = db(-1.2);
        let gain = limiter(&hops, ceiling);
        assert_eq!(gain[0], 1.0);
        let out: Vec<f32> = s
            .chunks_exact(CHANNELS)
            .enumerate()
            .flat_map(|(i, f)| {
                let g = gain_at(&gain, HOP, i);
                [f[0] * g, f[1] * g]
            })
            .collect();
        assert!(true_peak(&out) < db(-1.0), "{}", true_peak(&out));
        // Half a second before the loud part nothing changes.
        assert_eq!(out[..40_000], s[..40_000]);
        // And it comes back.
        assert!(gain[gain.len() - 200] > 0.99);
    }
}
