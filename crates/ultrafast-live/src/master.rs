//! The document's `mix`: each bus at its loudness, the ones that dip under
//! others, then the whole film at its loudness with its peaks held under a
//! ceiling. Everything is measured once over the whole film, in order, so a
//! part of it exported alone sounds as it does in the whole.

use crate::audio_mix::AudioMix;
use std::collections::BTreeMap;
use ultrafast_graph::Mix;
use ultrafast_media::audio::{CHANNELS, RATE};
use ultrafast_media::loudness::{self, HOP, Meter, Peaks, db};

/// What was measured of the finished film.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loudness {
    /// Integrated loudness, LUFS (None: it is silent).
    pub integrated: Option<f64>,
    /// The highest its wave gets, dBTP.
    pub true_peak: f64,
    /// How far the limiter turned it down at most, dB.
    pub limited: f64,
}

/// The gains that finish a mix.
#[derive(Debug, Clone, Default)]
pub struct Master {
    /// Each bus's gain, by name (a bus not here is as it is).
    buses: BTreeMap<String, f32>,
    /// Gains of the buses that dip, every [`DUCK_HOP`] frames.
    dips: BTreeMap<String, Vec<f32>>,
    /// The whole film's gain.
    gain: f32,
    /// The limiter's, every [`HOP`] frames.
    limit: Vec<f32>,
}

/// Frames a dip's gain is worked out for at once (5 ms).
const DUCK_HOP: usize = RATE as usize / 200;

/// Peaks are held this far under the ceiling (dB): a gain that changes
/// moves a peak between two samples a little.
const SPARE: f64 = 0.1;

/// Frames measured at once.
const CHUNK: usize = 1 << 16;

/// Rounds of setting the whole film's loudness: a limiter makes it softer.
const ROUNDS: usize = 3;

impl Master {
    /// The gain of bus `name` at `frame`.
    pub fn bus(&self, name: &str, frame: usize) -> f32 {
        let g = self.buses.get(name).copied().unwrap_or(1.0);
        match self.dips.get(name) {
            Some(d) => g * loudness::gain_at(d, DUCK_HOP, frame),
            None => g,
        }
    }

    /// The gain of the whole film at `frame`.
    pub fn film(&self, frame: usize) -> f32 {
        self.gain * loudness::gain_at(&self.limit, HOP, frame)
    }

    /// Measures `audio` (all of it, not a part) and works out its gains.
    pub fn of(mix: &Mix, audio: &AudioMix, frames: usize) -> (Master, Loudness) {
        let mut m = Master {
            gain: 1.0,
            ..Default::default()
        };
        let each = |mut f: Box<dyn FnMut(usize, usize) + '_>| {
            let mut at = 0;
            while at < frames {
                let n = CHUNK.min(frames - at);
                f(at, n);
                at += n;
            }
        };
        for (name, bus) in &mix.buses {
            let mut gain = db(bus.gain_db.unwrap_or(0.0));
            if let Some(target) = bus.loudness {
                let mut meter = Meter::default();
                let mut buf = vec![0.0f32; CHUNK * CHANNELS];
                each(Box::new(|at, n| {
                    let out = &mut buf[..n * CHANNELS];
                    out.fill(0.0);
                    audio.add_bus(Some(name), at, out, |_| 1.0);
                    meter.add(out);
                }));
                if let Some(l) = meter.integrated() {
                    gain *= db(target - l);
                }
            }
            m.buses.insert(name.clone(), gain as f32);
        }
        for (name, bus) in &mix.buses {
            let Some(d) = &bus.duck else { continue };
            let heard = levels(audio, &d.under, frames);
            m.dips.insert(name.clone(), dip(&heard, d));
        }
        // The film, before its own gain.
        let ceiling = db(mix.true_peak.unwrap_or(-1.0) - SPARE);
        let target = mix.loudness;
        let (meter, peaks) = m.measure(audio, frames);
        if let (Some(target), Some(l)) = (target, meter.integrated()) {
            m.gain = db(target - l) as f32;
        }
        for _ in 0..ROUNDS {
            let heard: Vec<f32> = peaks.iter().map(|p| p * m.gain).collect();
            m.limit = loudness::limiter(&heard, ceiling);
            let Some(target) = target else { break };
            let (meter, _) = m.measure_limited(audio, frames);
            match meter.integrated() {
                Some(l) if (target - l).abs() > 0.05 => m.gain *= db(target - l) as f32,
                _ => break,
            }
        }
        // (The gain moved after the limiter was last worked out.)
        let heard: Vec<f32> = peaks.iter().map(|p| p * m.gain).collect();
        m.limit = loudness::limiter(&heard, ceiling);
        let (meter, peak) = m.measure_limited(audio, frames);
        let deepest = m.limit.iter().copied().fold(1.0f32, f32::min) as f64;
        let found = Loudness {
            integrated: meter.integrated(),
            true_peak: 20.0 * peak.max(1e-9).log10(),
            limited: -20.0 * deepest.log10(),
        };
        (m, found)
    }

    /// The loudness of the buses together, and the true peak of every hop.
    fn measure(&self, audio: &AudioMix, frames: usize) -> (Meter, Vec<f32>) {
        let mut meter = Meter::default();
        let mut peaks = Peaks::default();
        let mut hops = vec![0.0f32; frames.div_ceil(HOP)];
        let mut buf = vec![0.0f32; CHUNK * CHANNELS];
        let mut heard = |frame: usize, f: &[f32], peaks: &mut Peaks| {
            let top = peaks.next(f) as f32;
            // (It is of the wave a little before.)
            let at = frame.saturating_sub(Peaks::DELAY);
            for at in [at, at + 1] {
                if let Some(h) = hops.get_mut(at / HOP) {
                    *h = h.max(top);
                }
            }
        };
        let mut at = 0;
        while at < frames {
            let n = CHUNK.min(frames - at);
            let out = &mut buf[..n * CHANNELS];
            out.fill(0.0);
            audio.add_all(self, at, out);
            meter.add(out);
            for (i, f) in out.chunks_exact(CHANNELS).enumerate() {
                heard(at + i, f, &mut peaks);
            }
            at += n;
        }
        for i in 0..Peaks::DELAY {
            heard(frames + i, &[0.0; CHANNELS], &mut peaks);
        }
        (meter, hops)
    }

    /// The loudness and true peak of the finished film.
    fn measure_limited(&self, audio: &AudioMix, frames: usize) -> (Meter, f64) {
        let mut meter = Meter::default();
        let mut peaks = Peaks::default();
        let mut top: f64 = 0.0;
        let mut buf = vec![0.0f32; CHUNK * CHANNELS];
        let mut at = 0;
        while at < frames {
            let n = CHUNK.min(frames - at);
            let out = &mut buf[..n * CHANNELS];
            out.fill(0.0);
            audio.add_all(self, at, out);
            for (i, f) in out.chunks_exact_mut(CHANNELS).enumerate() {
                let g = self.film(at + i);
                f.iter_mut().for_each(|v| *v *= g);
                top = top.max(peaks.next(f));
            }
            meter.add(out);
            at += n;
        }
        for _ in 0..Peaks::DELAY {
            top = top.max(peaks.next(&[0.0; CHANNELS]));
        }
        (meter, top)
    }
}

/// How loud a bus is (RMS) every [`DUCK_HOP`] frames.
fn levels(audio: &AudioMix, bus: &str, frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames.div_ceil(DUCK_HOP)];
    let mut buf = vec![0.0f32; DUCK_HOP * 64 * CHANNELS];
    let mut at = 0;
    while at < frames {
        let n = (DUCK_HOP * 64).min(frames - at);
        let b = &mut buf[..n * CHANNELS];
        b.fill(0.0);
        audio.add_bus(Some(bus), at, b, |_| 1.0);
        for (k, hop) in b.chunks(DUCK_HOP * CHANNELS).enumerate() {
            let sum: f32 = hop.iter().map(|v| v * v).sum();
            out[at / DUCK_HOP + k] = (sum / hop.len() as f32).sqrt();
        }
        at += n;
    }
    out
}

/// The gain, every hop, of a bus that dips while `heard` (the other's level)
/// is loud enough to be speech and not room tone.
fn dip(heard: &[f32], d: &ultrafast_graph::mix::Duck) -> Vec<f32> {
    // Follows the level: up over the attack, down over the release.
    let hop = DUCK_HOP as f64 / RATE as f64;
    let ease = |secs: f64| (-hop / secs.max(1e-4)).exp() as f32;
    let (up, down) = (ease(d.attack), ease(d.release));
    let mut e = 0.0f32;
    let followed: Vec<f32> = heard
        .iter()
        .map(|v| {
            let k = if *v > e { up } else { down };
            e = k * e + (1.0 - k) * v;
            e
        })
        .collect();
    // Half as loud as its usual level, it is fully heard.
    let mut spoken: Vec<f32> = followed.iter().copied().filter(|v| *v > 1e-4).collect();
    if spoken.is_empty() {
        return vec![1.0];
    }
    spoken.sort_by(f32::total_cmp);
    let usual = spoken[(spoken.len() - 1) * 3 / 5];
    followed
        .iter()
        .map(|v| db(-d.by * (v / (usual * 0.5)).clamp(0.0, 1.0) as f64) as f32)
        .collect()
}
