//! The document's `mix`, on sounds made here.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use ultrafast_graph::Document;
use ultrafast_live::audio_mix::AudioMix;
use ultrafast_media::audio::{CHANNELS, Pcm, RATE};
use ultrafast_media::loudness::{Meter, db, true_peak};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ultrafast-mix-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    /// A tone of `hz` at `amp`, heard from `a` to `b` of `secs` seconds.
    fn tone(&self, name: &str, hz: f64, amp: f64, secs: f64, heard: (f64, f64)) {
        let samples = (0..(secs * RATE as f64) as usize)
            .flat_map(|i| {
                let t = i as f64 / RATE as f64;
                let on = t >= heard.0 && t < heard.1;
                let v = if on {
                    amp * (std::f64::consts::TAU * hz * t).sin()
                } else {
                    0.0
                };
                [v as f32; CHANNELS]
            })
            .collect();
        ultrafast_media::audio::write_wav(&self.0.join(name), &Pcm { samples }).unwrap();
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn doc(duration: f64, mix: Option<Value>, nodes: Value) -> Document {
    let mut d = json!({"version": 1, "format": {"width": 16, "height": 16, "fps": 30, "duration": duration},
        "output": "s", "nodes": nodes});
    d["nodes"]["s"] = json!({"op": "solid"});
    if let Some(m) = mix {
        d["mix"] = m;
    }
    Document::from_json(&d.to_string()).unwrap()
}

fn mixed(d: &Document, dir: &Path) -> (AudioMix, Vec<f32>) {
    let m = AudioMix::from_doc(d, dir).unwrap().unwrap();
    let n = (d.format.duration * RATE as f64) as usize;
    let s = m.render(0, n);
    (m, s)
}

fn lufs(s: &[f32]) -> f64 {
    let mut m = Meter::default();
    m.add(s);
    m.integrated().unwrap()
}

fn part(s: &[f32], a: f64, b: f64) -> &[f32] {
    let at = |t: f64| (t * RATE as f64) as usize * CHANNELS;
    &s[at(a)..at(b)]
}

#[test]
fn the_film_reaches_its_loudness_under_its_ceiling() {
    let dir = Dir::new("film");
    dir.tone("voice.wav", 300.0, 0.05, 12.0, (0.0, 12.0));
    // A short loud hit: its peak would go far over.
    dir.tone("hit.wav", 90.0, 0.9, 0.2, (0.0, 0.2));
    let d = doc(
        12.0,
        Some(json!({"loudness": -14, "true_peak": -1, "voice": {"loudness": -16}, "sfx": {}})),
        json!({"v": {"op": "audio", "params": {"src": "voice.wav", "bus": "voice"}},
            "h": {"op": "audio", "params": {"src": "hit.wav", "bus": "sfx", "at": 6}}}),
    );
    let (m, s) = mixed(&d, &dir.0);
    let found = m.loudness.unwrap();
    assert!((lufs(&s) + 14.0).abs() < 0.2, "{}", lufs(&s));
    assert!((found.integrated.unwrap() - lufs(&s)).abs() < 0.1);
    assert!(true_peak(&s) <= db(-1.0) + 1e-3, "{}", 20.0 * true_peak(&s).log10());
    assert!(found.limited > 1.0, "{}", found.limited);
}

#[test]
fn each_bus_reaches_its_loudness() {
    let dir = Dir::new("bus");
    dir.tone("a.wav", 400.0, 0.5, 6.0, (0.0, 6.0));
    dir.tone("b.wav", 400.0, 0.02, 6.0, (0.0, 6.0));
    for (src, target) in [("a.wav", -16.0), ("b.wav", -22.0)] {
        let d = doc(
            6.0,
            Some(json!({"x": {"loudness": target}})),
            json!({"a": {"op": "audio", "params": {"src": src, "bus": "x"}}}),
        );
        let (_, s) = mixed(&d, &dir.0);
        assert!((lufs(&s) - target).abs() < 0.1, "{src}: {}", lufs(&s));
    }
}

#[test]
fn music_dips_under_the_voice_and_comes_back() {
    let dir = Dir::new("duck");
    dir.tone("voice.wav", 300.0, 0.3, 12.0, (4.0, 8.0));
    dir.tone("music.wav", 1000.0, 0.1, 12.0, (0.0, 12.0));
    let mix = |duck: Value| {
        doc(
            12.0,
            Some(json!({"voice": {"gain_db": -80}, "music": {"duck": duck}})),
            json!({"v": {"op": "audio", "params": {"src": "voice.wav", "bus": "voice"}},
                "m": {"op": "audio", "params": {"src": "music.wav", "bus": "music"}}}),
        )
    };
    // (The voice's bus is turned all but off after it is listened to: what
    // is left to hear is the music.)
    let (_, s) = mixed(&mix(json!({"under": "voice", "by": 12})), &dir.0);
    let level = |a: f64, b: f64| {
        let p = part(&s, a, b);
        10.0 * (p.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / p.len() as f64).log10()
    };
    let free = level(1.0, 3.5);
    assert!(
        (free - level(5.0, 7.5) - 12.0).abs() < 0.3,
        "{}",
        free - level(5.0, 7.5)
    );
    assert!((free - level(11.0, 12.0)).abs() < 0.5, "{}", free - level(11.0, 12.0));
}

#[test]
fn a_part_sounds_as_it_does_in_the_whole() {
    let dir = Dir::new("part");
    dir.tone("voice.wav", 300.0, 0.4, 12.0, (2.0, 7.0));
    dir.tone("music.wav", 700.0, 0.2, 12.0, (0.0, 12.0));
    let d = doc(
        12.0,
        Some(
            json!({"loudness": -14, "voice": {"loudness": -16}, "music": {"loudness": -20, "duck": {"under": "voice"}}}),
        ),
        json!({"v": {"op": "audio", "params": {"src": "voice.wav", "bus": "voice"}},
            "m": {"op": "audio", "params": {"src": "music.wav", "bus": "music", "fade_in": 1, "fade_out": 2}}}),
    );
    let (_, whole) = mixed(&d, &dir.0);
    let (a, b) = (RATE as usize * 5 + 77, RATE as usize * 8 + 33);
    let m = AudioMix::from_doc_range(&d, &dir.0, Some((a, b))).unwrap().unwrap();
    assert!(m.render(a, b - a) == whole[a * CHANNELS..b * CHANNELS]);
}

#[test]
fn fades_and_decibels() {
    let dir = Dir::new("fade");
    dir.tone("a.wav", 1000.0, 0.5, 4.0, (0.0, 4.0));
    let d = doc(
        6.0,
        None,
        json!({"a": {"op": "audio", "params": {"src": "a.wav", "at": 1, "gain_db": -6, "fade_in": 1, "fade_out": 1}}}),
    );
    let (_, s) = mixed(&d, &dir.0);
    let peak = |a: f64, b: f64| part(&s, a, b).iter().fold(0.0f32, |x, v| x.max(v.abs()));
    assert_eq!(peak(0.0, 1.0), 0.0);
    // 0.5 turned down 6 dB, halfway up its rise and down its fall.
    assert!((peak(2.5, 3.5) - 0.2506).abs() < 2e-3);
    assert!((peak(1.49, 1.51) - 0.125).abs() < 0.01, "{}", peak(1.49, 1.51));
    assert!((peak(4.49, 4.51) - 0.125).abs() < 0.01, "{}", peak(4.49, 4.51));
    assert!(peak(4.98, 5.0) < 0.002);
    assert_eq!(peak(5.01, 6.0), 0.0);
    // Cut short, it fades to where it is cut.
    let d = doc(
        6.0,
        None,
        json!({"a": {"op": "audio", "params": {"src": "a.wav", "duration": 2, "fade_out": 1}}}),
    );
    let (_, s) = mixed(&d, &dir.0);
    let peak = |a: f64, b: f64| part(&s, a, b).iter().fold(0.0f32, |x, v| x.max(v.abs()));
    assert!(peak(1.98, 2.0) < 0.002 && (peak(1.49, 1.51) - 0.25).abs() < 0.02);
}

#[test]
fn without_a_mix_nothing_is_leveled() {
    let dir = Dir::new("plain");
    dir.tone("a.wav", 500.0, 0.7, 2.0, (0.0, 2.0));
    let d = doc(
        2.0,
        None,
        json!({"a": {"op": "audio", "params": {"src": "a.wav", "gain": 0.5}}}),
    );
    let (m, s) = mixed(&d, &dir.0);
    assert!(m.loudness.is_none());
    let pcm = ultrafast_media::audio::decode(&dir.0.join("a.wav")).unwrap().unwrap();
    assert!(s.iter().zip(&pcm.samples).all(|(a, b)| *a == b * 0.5));
}

#[test]
fn a_bus_the_mix_does_not_have_is_an_error() {
    let dir = Dir::new("bad");
    dir.tone("a.wav", 500.0, 0.7, 1.0, (0.0, 1.0));
    let d = doc(
        1.0,
        Some(json!({"voice": {}})),
        json!({"a": {"op": "audio", "params": {"src": "a.wav", "bus": "vioce"}}}),
    );
    let e = AudioMix::from_doc(&d, &dir.0).err().unwrap();
    assert!(e.contains("`vioce`"), "{e}");
}

#[test]
fn sounds_of_a_shot_move_with_it() {
    let dir = Dir::new("shot");
    dir.tone("a.wav", 1000.0, 0.5, 0.5, (0.0, 0.5));
    let at = |start: f64| {
        doc(
            6.0,
            None,
            json!({"x": {"op": "solid"}, "door": {"op": "audio", "params": {"src": "a.wav", "at": 0.5}},
                "s": {"op": "solid"}, "film": {"op": "sequence", "items": [
                    {"source": "x"}, {"source": "x", "start": start, "sounds": ["door"]}]}}),
        )
    };
    for start in [1.0, 3.0] {
        let mut d = at(start);
        d.output = "film".into();
        let (_, s) = mixed(&d, &dir.0);
        let peak = |a: f64, b: f64| part(&s, a, b).iter().fold(0.0f32, |x, v| x.max(v.abs()));
        assert_eq!(peak(0.0, start + 0.499), 0.0, "{start}");
        assert!(peak(start + 0.5, start + 1.0) > 0.4, "{start}");
        assert_eq!(peak(start + 1.01, 6.0), 0.0, "{start}");
    }
}
