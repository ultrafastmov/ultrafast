//! A pose as something a figure does: `{"do": "bow", "at": 1, "until": 3}` is
//! in the pose of that name by then and leaves it after, as keys of the pose's
//! own setting say (`pose_bow`): whatever else of its art goes by that setting
//! goes along.

use super::acts::Does;
use super::{OF_POSES, number, text};
use crate::cues::{self, Time};
use crate::curve::{Ease, Key};
use crate::{Item, Param};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Seconds it takes into a pose, and out of it, unless it says.
const TAKES: f64 = 0.5;

/// The pose that an item says a figure does, which has such poses.
fn pose<'a>(i: &'a Item, has: &impl Fn(&str) -> bool) -> Option<&'a str> {
    text(&i.params, "do").filter(|does| Does::named(does).is_none() && has(does))
}

fn time(p: Option<&Param>) -> Option<Time> {
    match p? {
        Param::Text(s) if cues::is_cue(s) => Some(Time::Cue(s.clone())),
        p => p.eval(0.0)?.first().map(|t| Time::At(*t)),
    }
}

fn moved(t: &Time, by: f64) -> Time {
    match t {
        Time::At(t) => Time::At(t + by),
        Time::Cue(s) => Time::Cue(cues::moved(s, by)),
    }
}

/// How far something is that eases in and out, `x` of the way through its time.
fn eased(x: f64) -> f64 {
    0.5 - 0.5 * (PI * x.clamp(0.0, 1.0)).cos()
}

/// When it is that far.
fn when(eased: f64) -> f64 {
    (1.0 - 2.0 * eased.clamp(0.0, 1.0)).acos() / PI
}

/// One time that it is in a pose: from when, until when, how long it takes to
/// get in and out, and how far it is in it.
#[derive(Clone, Copy)]
struct Once {
    at: f64,
    until: f64,
    before: f64,
    after: f64,
    much: f64,
}

/// What comes between two times in one pose that are closer than it takes to
/// get out of it and in again: when it begins to leave the first, and where it
/// turns back halfway out, if it does. At each moment it is as far in it as
/// either has it (`base`: how far it is when nothing has it so).
fn between(a: Once, b: Once, base: f64) -> (f64, Option<(f64, f64)>) {
    let until = a.until.min(b.at);
    let (out, into) = ((a.much - base).abs(), (b.much - base).abs());
    let same = (a.much - base) * (b.much - base) >= 0.0;
    if same {
        // How long it takes from the one straight to the other.
        let takes = match into >= out {
            true => b.before * (1.0 - when(out / into.max(1e-9))),
            false => a.after * when(1.0 - into / out),
        };
        if b.at - takes <= until {
            return ((b.at - takes).max(a.at), None);
        }
    }
    let leaves = |t: f64| out * (1.0 - eased((t - until) / a.after.max(1e-9)));
    let comes = |t: f64| into * eased((t - b.at + b.before) / b.before.max(1e-9));
    let (mut early, mut late) = (until, b.at);
    for _ in 0..40 {
        let half = 0.5 * (early + late);
        match comes(half) < leaves(half) {
            true => early = half,
            false => late = half,
        }
    }
    let much = if same {
        leaves(early).copysign(a.much - base)
    } else {
        0.0
    };
    (until, Some((early, base + much)))
}

/// The keys by which a pose is `base` far, and as far as `items` say while
/// they do.
fn keys(items: &[&Item], base: f64) -> Vec<Key> {
    let mut out: Vec<(Time, f64)> = Vec::new();
    let mut last: Option<Once> = None;
    for i in items {
        let p = &i.params;
        let much = number(p, "size").unwrap_or(1.0);
        let takes = |k: &str| number(p, k).unwrap_or(TAKES).max(0.0);
        let (before, after) = (takes("before"), takes("after"));
        let at = time(p.get("at")).filter(|t| !matches!(t, Time::At(t) if *t <= 0.0));
        let until = time(p.get("until"));
        let seconds = |t: &Option<Time>, or: f64| match t {
            Some(Time::At(t)) => Some(*t),
            Some(Time::Cue(_)) => None,
            None => Some(or),
        };
        let once = seconds(&at, 0.0).zip(seconds(&until, f64::INFINITY));
        let once = once.map(|(at, until)| Once {
            at,
            until,
            before,
            after,
            much,
        });
        match (&at, once, last) {
            // (It does so from the start: it doesn't settle into it.)
            (None, ..) => out.push((Time::At(0.0), much)),
            (Some(at), Some(b), Some(a)) if b.at - b.before < a.until + a.after => {
                // (What had it out of the last one doesn't hold.)
                out.truncate(out.len() - if a.until.is_finite() { 2 } else { 0 });
                let (leaves, back) = between(a, b, base);
                out.push((Time::At(leaves), a.much));
                out.extend(back.map(|(t, much)| (Time::At(t), much)));
                out.push((at.clone(), much));
            }
            (Some(at), ..) => out.extend([(moved(at, -before), base), (at.clone(), much)]),
        }
        if let Some(until) = until {
            out.extend([(until.clone(), much), (moved(&until, after), base)]);
        }
        last = once;
    }
    let key = |(t, v): (Time, f64)| {
        let (t, cue) = match t {
            Time::At(t) => (t, None),
            Time::Cue(s) => (0.0, Some(s.into_boxed_str())),
        };
        Key {
            t,
            v: vec![v],
            ease: Ease::InOutSine,
            ease_in: Ease::Linear,
            cue,
        }
    };
    out.into_iter().map(key).collect()
}

/// What a figure is given, once what `items` have it do that is a pose of it
/// (`has`) is told by that pose's setting: its params, and the items that are
/// left, called as they were. None when no item does one.
pub fn posing(
    has: impl Fn(&str) -> bool,
    params: &BTreeMap<String, Param>,
    items: &[Item],
) -> Option<(BTreeMap<String, Param>, Vec<Item>)> {
    let setting = |name: &str| format!("{OF_POSES}{name}");
    // (Of a setting that moves already the item is left, to be told so.)
    let has = |name: &str| has(name) && !params.get(&setting(name)).is_some_and(Param::is_animated);
    let mut by: BTreeMap<&str, Vec<&Item>> = BTreeMap::new();
    for i in items {
        if let Some(name) = pose(i, &has) {
            by.entry(name).or_default().push(i);
        }
    }
    if by.is_empty() {
        return None;
    }
    let mut given = params.clone();
    for (name, mut items) in by {
        let at = |i: &&Item| number(&i.params, "at").unwrap_or(0.0);
        items.sort_by(|a, b| at(a).total_cmp(&at(b)));
        let base = number(params, &setting(name)).unwrap_or(0.0);
        let keys = Param::Animated {
            keys: keys(&items, base),
            repeat: None,
            interp: None,
            space: None,
        };
        given.insert(setting(name), keys);
    }
    let left = items.iter().enumerate().filter(|(_, i)| pose(i, &has).is_none());
    let left = left.map(|(k, i)| {
        let mut i = i.clone();
        i.id = Some(i.name(k));
        i
    });
    Some((given, left.collect()))
}

#[cfg(test)]
mod tests {
    use super::super::tests::person;
    use super::super::{PER_BONE, ROOT, Rig};
    use super::*;
    use crate::computed::Motion;

    /// The person of the rig's own tests, who has a pose `strike`, doing this.
    fn told(params: &str, does: &str) -> (Option<Rig>, Vec<String>) {
        let mut n = person(params);
        let does: Vec<Item> = serde_json::from_str(&format!("[{does}]")).unwrap();
        n.items.extend(does);
        let (rig, bad) = Rig::of(&n);
        (rig, bad.into_iter().map(|w| format!("{}: {}", w.at, w.why)).collect())
    }

    /// How far it is in that pose at `t`: by how far that turns its arm.
    fn much(params: &str, does: &str, t: f64) -> f64 {
        let (rig, bad) = told(params, does);
        assert!(bad.is_empty(), "{bad:?}");
        let arm = |r: Option<Rig>| {
            let r = r.unwrap();
            let arm = r.bones().position(|b| b.0 == "arm").unwrap();
            r.at(t)[ROOT + PER_BONE * arm + 2]
        };
        let (none, all) = (arm(told("", "").0), arm(told(r#""pose_strike":1"#, "").0));
        (arm(rig) - none) / (all - none)
    }

    #[test]
    fn it_gets_into_a_pose_it_does_and_out_of_it() {
        let once = r#"{"do":"strike","at":1,"until":2}"#;
        for (t, is) in [
            (0.0, 0.0),
            (0.5, 0.0),
            (0.75, 0.5),
            (1.0, 1.0),
            (2.0, 1.0),
            (2.25, 0.5),
            (2.5, 0.0),
        ] {
            assert!((much("", once, t) - is).abs() < 1e-9, "{t}: {}", much("", once, t));
        }
        // By its own times, and only so far.
        let slow = r#"{"do":"strike","at":2,"before":2,"until":3,"after":1,"size":0.4}"#;
        for (t, is) in [(0.0, 0.0), (1.0, 0.2), (2.0, 0.4), (3.0, 0.4), (3.5, 0.2), (4.0, 0.0)] {
            assert!((much("", slow, t) - is).abs() < 1e-9, "{t}: {}", much("", slow, t));
        }
        // From the start, for good; and from where the film has it.
        assert_eq!(much("", r#"{"do":"strike"}"#, 0.0), 1.0);
        let more = r#"{"do":"strike","at":1,"until":2}"#;
        assert!((much(r#""pose_strike":0.3"#, more, 0.0) - 0.3).abs() < 1e-9);
        assert!((much(r#""pose_strike":0.3"#, more, 1.5) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn one_pose_after_another_is_no_jump() {
        for (first, second) in [(0.6, 1.0), (1.0, 0.6), (1.0, 1.0), (0.2, 1.0)] {
            for next in [1.8, 2.0, 2.2, 2.6, 3.0, 4.0] {
                let does = format!(
                    r#"{{"do":"strike","at":{next},"size":{second}}},{{"do":"strike","at":1,"until":2,"size":{first}}}"#
                );
                let at = |t: f64| much("", &does, t);
                for k in 0..500 {
                    let t = k as f64 / 100.0;
                    assert!((at(t + 0.01) - at(t)).abs() < 0.05, "{first} {second} {next}: {t}");
                }
                assert!((at(1.4) - first).abs() < 1e-9, "{first} {second} {next}");
                assert!((at(next) - second).abs() < 1e-9 && (at(5.0) - second).abs() < 1e-9);
                // (Between two that are close it isn't out of it.)
                let least = (0..100).map(|k| at(1.5 + (next - 1.5) * k as f64 / 100.0));
                let least = least.fold(1.0, f64::min);
                assert_eq!(least < 1e-3, next >= 3.0, "{first} {second} {next}: {least}");
            }
        }
        // One that lasts is left for the next.
        let does = r#"{"do":"strike","size":0.3},{"do":"strike","at":2}"#;
        assert!((much("", does, 1.0) - 0.3).abs() < 1e-9 && (much("", does, 2.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_pose_goes_by_cues_and_beside_what_else_it_does() {
        let n = person("");
        let does: Vec<Item> = serde_json::from_str(
            r#"[{"do":"strike","at":"@one","until":"@two+0.2"},{"do":"crouch","at":1},{"id":"x","do":"dance","at":1}]"#,
        )
        .unwrap();
        let (params, left) = posing(|p| p == "strike", &n.params, &does).unwrap();
        let Some(Param::Animated { keys, .. }) = params.get("pose_strike") else {
            panic!("{params:?}")
        };
        let cues: Vec<&str> = keys.iter().filter_map(|k| k.cue.as_deref()).collect();
        assert_eq!(cues, ["@one-0.5", "@one", "@two+0.2", "@two+0.7"]);
        let left: Vec<String> = left.iter().enumerate().map(|(k, i)| i.name(k)).collect();
        assert_eq!(left, ["1", "x"]);
        assert!(posing(|_| false, &n.params, &does).is_none());
    }

    #[test]
    fn a_pose_that_has_keys_goes_by_those() {
        let (rig, said) = told(
            r#""pose_strike":{"keys":[[0,0],[1,1]]}"#,
            r#"{"id":"hit","do":"strike","at":3}"#,
        );
        assert!(rig.is_some() && said.len() == 1, "{said:?}");
        assert!(said[0].starts_with("hit: `pose_strike` has keys"), "{said:?}");
    }
}
