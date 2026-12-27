//! Arms that give: a shoulder goes along with its arm as that goes up, an arm
//! gets a little longer before the body leans, and an elbow goes to the side
//! that suits where the hand is, round toward us and not at once. A loose one
//! stays behind a hand that comes close to its shoulder.

use super::*;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

/// How the arms of a figure give.
#[derive(Debug, Clone, Default)]
pub(super) struct Supple {
    /// How much longer an arm gets, of its length, for what is out of reach.
    pub longer: f64,
    /// 0..1: how much a shoulder goes along with its arm.
    pub rise: f64,
    /// Whether an elbow goes to the side that suits where its hand is.
    pub free: bool,
    /// Whether it also stays behind a hand that is close below its shoulder,
    /// and that hand looks shorter as its forearm does.
    pub loose: bool,
    /// The side it is told to go to, by arm (near, far): 1 as it usually does,
    /// -1 the other, 0 toward us.
    pub told: [Option<Param>; 2],
}

/// Of an arm's length: how far a shoulder goes up with its arm, and out after a
/// hand that is out of reach.
const UP: f64 = 0.13;
const OUT: f64 = 0.06;
/// The last part of an arm's length, in which it gets longer so that it is
/// never quite straight, and stops at nothing.
const SOFT: f64 = 0.1;
/// How much more a hand ahead or below keeps its elbow on its usual side than
/// one behind (see [`Supple::side`]).
const USUAL: f64 = 0.57;
/// And one that is kept turned, for its elbow to be where its forearm points
/// as it does.
const KEPT: f64 = 0.6;
/// How near its shoulder a hand is, of the length of its arm, that has its arm
/// folded, and from where on it folds.
const FOLDED: f64 = 0.05;
const FOLDS: f64 = 0.45;
/// Of a loose arm, its hand below its shoulder: from where on it folds, how much
/// more that hand keeps its elbow on its usual side, and how far back that hangs
/// (radians) while the hand is behind, less and less until it is ahead by so
/// much. (An elbow that hangs straight down is where such a hand goes by it, and
/// would go from one side of that to the other at once. That place is behind the
/// back so, where no hand goes.)
const CLOSE: f64 = 0.6;
const LATER: f64 = 0.25;
const LEANS: f64 = FRAC_PI_4;
const AHEAD: (f64, f64) = (-0.1, 0.25);
/// How short its hand looks at least, of its length, and how short its forearm
/// with its hand is then, and where that begins.
const HAND: f64 = 0.5;
const SHORT: (f64, f64) = (0.1, 0.7);

/// Two bones from a joint to a place, as they are drawn.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bent {
    /// The way there, and those of the two bones.
    pub way: f64,
    pub top: f64,
    pub bottom: f64,
    /// Which side of the way there its elbow is on (see [`Supple::side`]).
    pub side: f64,
    /// How long each is drawn, of its length.
    pub looks: P,
    /// And where that has its end, from its start, before it is turned.
    pub ends: [P; 2],
    /// How long its hand is drawn.
    pub hand: f64,
    /// 0..1, how much it is folded that has its elbow on the other side: it counts as
    /// one that bends as it usually does from some of that on.
    pub other: f64,
}

/// The second bone of an arm.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lower {
    /// Its wrist from its elbow, and what goes there from its wrist, however
    /// long the bone is drawn.
    pub own: P,
    pub more: P,
    /// The way its hand is drawn from its wrist, and how much that looks shorter
    /// with it, 0..1.
    pub hand: (P, f64),
}

impl Bent {
    /// How much the second one is turned from how it was drawn.
    pub fn fore(&self) -> f64 {
        self.bottom - angle(self.ends[1])
    }
}

/// How long a bone with its end at `own` is drawn, of its length, for what is
/// fixed to its end (`more` from that) to be `long` from its start; and where
/// that is then. (Only one drawn down or up gets longer or shorter.)
pub(super) fn drawn(own: P, more: P, long: f64) -> (f64, P) {
    let whole = add(own, more);
    if own[1].abs() < 2.0 * own[0].abs() || own[1].abs() < 1e-6 {
        return (1.0, whole);
    }
    let y = (long * long - whole[0] * whole[0]).max(0.0).sqrt() * own[1].signum();
    let looks = ((y - more[1]) / own[1]).max(0.05);
    (looks, [whole[0], own[1] * looks + more[1]])
}

/// Where the elbow of a folded arm is, from its shoulder: straight down (as
/// `down` goes to 0 toward us, and up at -1), or `leans` back from there, its
/// upper bone, `a` long, turned toward us as far as its hand at `to` asks of its
/// lower one, `b` long.
fn folded(to: P, [a, b]: [f64; 2], down: f64, leans: f64) -> P {
    let way = down.signum();
    let long = |on: f64, off: f64| (on + (b * b - off * off).max(0.0).sqrt()).clamp(0.0, a * down.abs());
    if leans == 0.0 {
        return [0.0, way * long(to[1] * way, to[0])];
    }
    let hangs = turned([0.0, way], leans * way);
    let along = to[0] * hangs[0] + to[1] * hangs[1];
    let long = long(along, to[0] * hangs[1] - to[1] * hangs[0]);
    [hangs[0] * long, hangs[1] * long]
}

/// How much longer an arm of length `long` gets to be `far` long, at most
/// `most` times.
pub(super) fn gives(far: f64, long: f64, most: f64) -> f64 {
    let from = (1.0 - SOFT) * long;
    if most <= 1.0 || far <= from {
        return 1.0;
    }
    let soft = SOFT * long.max(1e-9);
    let bent = from + soft * (1.0 - (-(far - from) / soft).exp());
    (far / bent).min(most)
}

impl Supple {
    pub fn of(params: &BTreeMap<String, Param>) -> Supple {
        Supple {
            longer: (number(params, "stretch").unwrap_or(1.0) - 1.0).clamp(0.0, 0.5),
            rise: number(params, "rise").unwrap_or(0.0).clamp(0.0, 1.0),
            free: matches!(text(params, "elbows"), Some("free" | "loose")),
            loose: text(params, "elbows") == Some("loose"),
            told: ["elbow_near", "elbow_far"].map(|k| params.get(k).cloned()),
        }
    }

    /// How far below its shoulder a hand at `to` from it is, for its elbow to
    /// stay behind it, 0..1: only that of a loose arm does.
    fn below(&self, to: P, long: f64) -> f64 {
        match self.loose {
            true => smooth((to[1] / long.max(1e-9) + 0.15) / 0.3),
            false => 0.0,
        }
    }

    /// Which side of the way to its hand an elbow is on: 1 the one it `bend`s
    /// to, -1 the other, between them toward us; and which way it goes as the
    /// hand comes to its shoulder: 1 down, -1 up. `to`: its hand, from its
    /// shoulder; `long`: the length of the arm; `arm`: near or far; `kept`: the
    /// way that hand is kept pointing, and how much.
    fn side(&self, arm: usize, to: P, long: f64, bend: f64, kept: Option<(P, f64)>, t: f64) -> [f64; 2] {
        let usual = -bend.signum();
        let told = self.told.get(arm).and_then(|p| p.as_ref()?.eval(t)?.first().copied());
        if let Some(told) = told {
            let told = told.clamp(-1.0, 1.0);
            return [told, usual * told];
        }
        let far = length(to);
        if !self.free || far < 1e-9 {
            return [1.0, usual];
        }
        // (Below the way to a hand ahead, behind one that is below, before one
        // that is above: only a hand well behind has it on the other side. One
        // near its shoulder has it turn as it goes round that, not at once.)
        let (c, s) = (to[0] / far, to[1] / far);
        // (A hand kept with its fingers ahead has it behind longer.)
        let kept = kept.map_or(0.0, |([x, y], much)| KEPT * much * (s * x - c * y).max(0.0));
        let suits = c + (USUAL + LATER * self.below(to, long)) * s * s + kept;
        let near = far / long.max(1e-9);
        let soft = 0.4 + 0.6 * (1.0 - smooth(near / 0.5));
        [usual * ((suits / soft).clamp(-1.0, 1.0) * FRAC_PI_2).sin(), 1.0]
    }

    /// The two bones of an arm from its shoulder, `from`, to where its wrist or
    /// a point beyond that goes, `to`: how they go, and how long they are drawn.
    /// Its elbow is where that suits its hand at `by`. `upper`: its elbow
    /// from its shoulder at rest; `kept` as [`Supple::side`] has it.
    pub fn bent(
        &self,
        arm: usize,
        [from, to, by]: [P; 3],
        upper: P,
        lower: Lower,
        (bend, kept): (f64, Option<(P, f64)>),
        t: f64,
    ) -> Bent {
        let d = sub(to, from);
        let whole = add(lower.own, lower.more);
        let (a, b) = (length(upper), length(whole));
        let more = gives(length(d), a + b, 1.0 + self.longer);
        let long = [a * more, b * more];
        let [a, b] = long;
        let (way, top, bottom) = two_bones(from, to, a, b, bend);
        let [side, down] = self.side(arm, sub(by, from), a + b, bend, kept, t);
        // (The way to a hand that goes by its shoulder turns round at once: a
        // free elbow doesn't go with that, it hangs, as that of a folded arm.)
        let near = length(d) / (a + b).max(1e-9);
        let below = self.below(d, a + b);
        let folds = match self.free {
            true => 1.0 - smooth((near - FOLDED) / (FOLDS + (CLOSE - FOLDS) * below - FOLDED)),
            false => 0.0,
        };
        if more == 1.0 && side >= 1.0 && folds <= 0.0 {
            return Bent {
                way,
                top,
                bottom,
                side,
                looks: [1.0; 2],
                ends: [upper, whole],
                hand: 1.0,
                other: 0.0,
            };
        }
        // Where the elbow is, along the way there and beside it: turned round
        // that, it is less beside it as we see it, and each bone looks shorter;
        // toward us, each by as much.
        let off = top - way;
        let part = length(d).min(a + b) / (a + b).max(1e-9);
        let of = |own: f64, whole: f64| part * own + (whole - part * own) * side.abs();
        let (along, past) = (of(a, a * off.cos()), of(b, b * (bottom - way).cos()));
        let beside = a * off.sin() * side;
        let (mut way, mut top, mut bottom) = (way, way + beside.atan2(along), way + (-beside).atan2(past));
        let (mut a, mut b) = (along.hypot(beside), past.hypot(beside));
        // (A folded arm bends as it usually does, its hand before or behind.)
        let usual = -bend.signum() * down;
        let other = smooth(folds / 0.3) * smooth(-side * usual);
        let side = if folds > 0.3 { usual } else { side };
        if folds > 0.0 {
            let on = |way: f64, long: f64| [way.cos() * long, way.sin() * long];
            let ahead = smooth((d[0] / (long[0] + long[1]) - AHEAD.0) / (AHEAD.1 - AHEAD.0));
            let leans = LEANS * below * (1.0 - ahead) * down.max(0.0);
            let elbow = body::mid(on(top, a), folded(d, long, down, leans), folds);
            let fore = sub(body::mid(on(way, along + past), d, folds), elbow);
            (a, b) = (length(elbow), length(fore));
            let turned = |was: f64, now: P, long: f64| was + if long > 1e-9 { toward(was, angle(now)) } else { 0.0 };
            (top, bottom) = (turned(top, elbow, a), turned(bottom, fore, b));
        }
        // (A hand points to us as its forearm does.)
        let hand = match self.loose {
            true => {
                let short = smooth((b / long[1].max(1e-9) - SHORT.0) / (SHORT.1 - SHORT.0));
                1.0 - (1.0 - HAND) * (1.0 - short) * lower.hand.1
            }
            false => 1.0,
        };
        let way_on = lower.hand.0;
        let gone = (1.0 - hand) * (lower.more[0] * way_on[0] + lower.more[1] * way_on[1]);
        let more = sub(lower.more, [way_on[0] * gone, way_on[1] * gone]);
        let ((upper_looks, upper), (lower_looks, whole)) = (drawn(upper, [0.0; 2], a), drawn(lower.own, more, b));
        // (Drawn so short a bone may be longer than that.)
        let (u, l) = (length(upper), length(whole));
        if (u - a).abs() > 1e-6 || (l - b).abs() > 1e-6 {
            let bend = if (top - way).sin() < 0.0 { 1.0 } else { -1.0 };
            (way, top, bottom) = two_bones(from, to, u, l, bend);
        }
        Bent {
            way,
            top,
            bottom,
            side,
            looks: [upper_looks, lower_looks],
            ends: [upper, whole],
            hand,
            other,
        }
    }

    /// How far a shoulder goes along with an arm `long` whose hand is at `to`
    /// from it.
    pub fn along(&self, to: P, long: f64) -> P {
        let far = length(to);
        if self.rise <= 0.0 || far < 1e-9 {
            return [0.0; 2];
        }
        // (Near its shoulder a hand is on no side of it.)
        let up = UP * smooth((0.25 - to[1] / far.max(0.4 * long)) / 1.25);
        let out = OUT * smooth((far / long.max(1e-9) - 1.0) / 0.25);
        let much = self.rise * long;
        [much * out * to[0] / far, much * (out * to[1] / far - up)]
    }

    /// Whether the body leans less, as its arms give first.
    pub fn first(&self) -> bool {
        self.longer > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::acts::tests::jumps;
    use super::super::tests::{rig, spot};
    use super::*;

    const SUPPLE: &str = r#""stretch":1.15,"rise":1,"elbows":"free""#;
    const LOOSE: &str = r#""elbows":"loose""#;

    fn off(r: &Rig, to: P) -> f64 {
        length(sub(spot(r, "fore", [0.0, -90.0], 0.0), to))
    }

    #[test]
    fn a_hand_gets_there_wherever_its_elbow_is() {
        // (Its shoulder is at (0, -150); its arm is 30 and 30 px long.)
        for deg in (0..360).step_by(5) {
            for far in [8.0, 20.0, 40.0, 58.0, 63.0] {
                let a = (deg as f64).to_radians();
                let to = [far * a.cos(), -150.0 + far * a.sin()];
                let more = format!(r#"{SUPPLE},"lean":0,"reach_arm":[{},{}]"#, to[0], to[1]);
                let r = rig(&more);
                assert!(off(&r, to) < 0.6, "{deg} {far}: {}", off(&r, to));
                for side in [1.0, 0.4, 0.0, -1.0] {
                    let r = rig(&format!(r#"{more},"elbow_near":{side}"#));
                    assert!(off(&r, to) < 0.6, "{deg} {far} {side}: {}", off(&r, to));
                }
            }
        }
    }

    /// The elbow of a hand that is behind is on the other side of the way there. As that
    /// hand comes to its shoulder, brought only some of the way, its arm folds as it
    /// usually does without a leap.
    #[test]
    fn an_arm_folds_from_behind_without_a_leap() {
        for (elbows, mix) in [("free", 0.5), ("free", 0.8), ("loose", 0.3), ("loose", 0.8)] {
            for deg in (150..=210).step_by(15) {
                let a = f64::from(deg).to_radians();
                let at = |far: f64| format!("[{},{}]", far * a.cos(), -150.0 + far * a.sin());
                let r = rig(&format!(
                    r#""stretch":1.15,"rise":1,"elbows":"{elbows}","lean":0,"reach_mix_arm":{mix},
                    "reach_arm":{{"keys":[[0,{}],[1,{}]]}}"#,
                    at(56.0),
                    at(6.0)
                ));
                assert_eq!(jumps(&r, 0.0, 1.0), Vec::new(), "{elbows} {mix} {deg}");
            }
        }
    }

    #[test]
    fn its_palm_gets_there_however_its_bones_are_drawn() {
        // (Neither bone is drawn straight down, nor is its palm in line.)
        let of = |more: &str| {
            let n = format!(
                r#"{{"op":"rig","params":{{{SUPPLE},"lean":0,"rise":0,{more}}},"items":[
                {{"id":"hips","pivot":[0,-160]}},{{"id":"torso","parent":"hips","pivot":[0,-160]}},
                {{"id":"arm","parent":"torso","pivot":[16,-250],"source":"a"}},
                {{"id":"fore","parent":"arm","pivot":[21,-190],"source":"a"}},
                {{"id":"hand","parent":"fore","pivot":[18,-140],"tip":[29,-120],"source":"a"}}]}}"#
            );
            let (rig, bad) = Rig::of(&serde_json::from_str(&n).unwrap());
            assert!(bad.is_empty(), "{bad:?}");
            rig.unwrap()
        };
        let palm = |r: &Rig| spot(r, "hand", [29.0, -120.0], 0.0);
        for deg in (0..360).step_by(15) {
            for far in [35.0, 70.0, 110.0, 130.0, 137.0] {
                let a = (deg as f64).to_radians();
                let to = [16.0 + far * a.cos(), -250.0 + far * a.sin()];
                let reach = format!(r#""reach_arm":[{},{}]"#, to[0], to[1]);
                for side in ["", r#","elbow_near":0.3"#, r#","elbow_near":0"#, r#","elbow_near":-1"#] {
                    for turn in ["", r#","turn_hand":-40"#] {
                        let r = of(&format!("{reach}{side}{turn}"));
                        // (Without a point of its own, an arm brings its wrist.)
                        let wrist = spot(&r, "fore", [18.0, -140.0], 0.0);
                        assert!(
                            length(sub(wrist, to)) < 0.6 || far > 125.0,
                            "{deg} {far} {side}: {wrist:?}"
                        );
                        let r = of(&format!(r#"{reach}{side}{turn},"reach_at_hand":[29,-120]"#));
                        let off = length(sub(palm(&r), to));
                        assert!(off < 0.6, "{deg} {far} {side} {turn}: {off}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_hand_kept_level_has_its_palm_there_however_its_forearm_goes() {
        let of = |to: P, turn: i32| {
            let n = format!(
                r#"{{"op":"rig","params":{{{SUPPLE},"lean":0,"rise":0,"reach_arm":[{},{}],
                "reach_at_hand":[2,-126],"level_arm":[{turn},1]}},"items":[
                {{"id":"hips","pivot":[0,-160]}},{{"id":"torso","parent":"hips","pivot":[0,-160]}},
                {{"id":"arm","parent":"torso","pivot":[0,-250],"source":"a"}},
                {{"id":"fore","parent":"arm","pivot":[3,-196],"source":"a"}},
                {{"id":"hand","parent":"fore","pivot":[0,-144],"tip":[2,-126],"source":"a"}}]}}"#,
                to[0], to[1]
            );
            let (rig, bad) = Rig::of(&serde_json::from_str(&n).unwrap());
            assert!(bad.is_empty(), "{bad:?}");
            let r = rig.unwrap();
            let (wrist, palm) = (
                spot(&r, "hand", [0.0, -144.0], 0.0),
                spot(&r, "hand", [2.0, -126.0], 0.0),
            );
            (palm, spot(&r, "arm", [3.0, -196.0], 0.0), angle(sub(palm, wrist)))
        };
        // Right round its shoulder, 3 degrees at a time.
        for far in [25.0, 45.0, 70.0, 100.0, 118.0] {
            for turn in [-90, -150, 0, 60] {
                let mut last: Option<(P, f64)> = None;
                for deg in (-90..=270).step_by(3) {
                    let a = (deg as f64).to_radians();
                    let to = [far * a.cos(), -250.0 + far * a.sin()];
                    let (palm, elbow, points) = of(to, turn);
                    let off = length(sub(palm, to));
                    assert!(off < 0.6, "{turn} {far} {deg}: {off}");
                    // Its fingers ahead, ahead or below and a little behind it:
                    // neither its elbow nor its hand goes there at once.
                    if let Some((was, pointed)) = last.filter(|_| turn == -90 && far > 40.0 && deg <= 129) {
                        let (jump, by) = (length(sub(elbow, was)), toward(pointed, points).abs());
                        assert!(jump < 11.0 && by < 0.35, "{far} {deg}: {jump} {by}");
                    }
                    last = Some((elbow, points));
                }
            }
        }
        // (As far as its wrist lets it, they are ahead: below it, and beside
        // it, too.)
        for (to, off) in [([60.0, -200.0], 0.05), ([0.0, -180.0], 0.05), ([-20.0, -190.0], 0.3)] {
            let points = of(to, -90).2 - (angle([2.0, 18.0]) - FRAC_PI_2);
            assert!(points.abs() < off, "{to:?}: {points}");
        }
    }

    #[test]
    fn an_elbow_hangs_down_and_never_jumps() {
        let elbow = |more: &str, to: P| {
            let r = rig(&format!(r#"{more},"lean":0,"reach_arm":[{},{}]"#, to[0], to[1]));
            spot(&r, "arm", [0.0, -120.0], 0.0)
        };
        // Ahead: below the way there. Behind it, the other side is below.
        for x in [40.0, -40.0] {
            assert!(elbow(SUPPLE, [x, -150.0])[1] > -140.0, "{x}");
        }
        // Told: on the other side.
        assert!(elbow(&format!(r#"{SUPPLE},"elbow_near":-1"#), [40.0, -150.0])[1] < -160.0);
        assert!(elbow(r#""elbow_near":-1"#, [40.0, -150.0])[1] < -160.0);
        // A hand all the way round its shoulder, near and far, a degree at a
        // time.
        for far in [6.0, 15.0, 30.0, 50.0] {
            let at = |deg: usize| {
                let a = (deg as f64).to_radians();
                elbow(SUPPLE, [far * a.cos(), -150.0 + far * a.sin()])
            };
            for deg in 0..360 {
                let jump = length(sub(at(deg), at(deg + 1)));
                assert!(jump < 6.0, "{far} px at {deg}: {jump}");
            }
        }
    }

    #[test]
    fn a_hand_that_goes_by_its_shoulder_leaves_its_elbow_there() {
        // Up and down past its shoulder, before and behind it and right over
        // it, and across, a pixel at a time.
        for more in ["", r#","elbow_near":1"#, r#","elbow_near":-1"#, r#","elbow_near":0.5"#] {
            for by in [-9.0, -4.0, -1.0, 0.0, 0.5, 2.0, 6.0, 12.0] {
                for across in [false, true] {
                    let at = |k: i32| {
                        let k = k as f64;
                        let to = if across { [k, by - 150.0] } else { [by, k - 150.0] };
                        let r = rig(&format!(r#"{SUPPLE}{more},"lean":0,"reach_arm":[{},{}]"#, to[0], to[1]));
                        (spot(&r, "arm", [0.0, -120.0], 0.0), off(&r, to))
                    };
                    for k in -40..40 {
                        let ((a, off), (b, _)) = (at(k), at(k + 1));
                        let jump = length(sub(a, b));
                        assert!(jump < 7.0 && off < 0.6, "{more} {by} {across} at {k}: {jump} {off}");
                    }
                }
            }
        }
        // At its shoulder its elbow hangs, its upper arm as long as ever.
        let r = rig(r#""elbows":"free","reach_arm":[1,-151]"#);
        let elbow = spot(&r, "arm", [0.0, -120.0], 0.0);
        assert!(length(sub(elbow, [0.0, -120.0])) < 2.0, "{elbow:?}");
    }

    /// How far a palm led to `to` from its shoulder is from there, where its elbow
    /// is, and how long its forearm and its hand look: an arm 60 and 50 px long,
    /// that hangs, its palm 18 px from its wrist.
    fn led(params: &str, to: P) -> (f64, P, [f64; 2]) {
        let n = format!(
            r#"{{"op":"rig","params":{{"stretch":1.15,"rise":1,"lean":0,{params},
            "reach_arm":[{},{}],"reach_at_hand":[25.8,-123.7]}},"items":[
            {{"id":"hips","pivot":[0,-180]}},{{"id":"torso","parent":"hips","pivot":[0,-180]}},
            {{"id":"arm","parent":"torso","pivot":[16.6,-250.8],"source":"a"}},
            {{"id":"fore","parent":"arm","pivot":[18.3,-190.3],"source":"a"}},
            {{"id":"hand","parent":"fore","pivot":[21.1,-140.8],"tip":[25.8,-123.7],"source":"a"}}]}}"#,
            16.6 + to[0],
            -250.8 + to[1]
        );
        let (rig, bad) = Rig::of(&serde_json::from_str(&n).unwrap());
        assert!(bad.is_empty(), "{bad:?}");
        let r = rig.unwrap();
        let palm = sub(spot(&r, "hand", [25.8, -123.7], 0.0), [16.6, -250.8]);
        let long = |id: &str| r.at(0.0)[ROOT + PER_BONE * r.bone(id).unwrap() + 4];
        (
            length(sub(palm, to)),
            sub(spot(&r, "arm", [18.3, -190.3], 0.0), [16.6, -250.8]),
            [long("fore"), long("hand")],
        )
    }

    #[test]
    fn a_loose_elbow_stays_behind_a_hand_close_below_its_shoulder() {
        // Behind it and back, down past it and up, half a pixel at a time.
        let most = |elbows: &str| {
            let mut most = 0.0f64;
            for down in [27.0, 30.0, 33.0, 36.0, 40.0] {
                let at = |k: i32| led(elbows, [-18.0 + 0.5 * k as f64, down]).1;
                most = (0..80).fold(most, |m, k| m.max(length(sub(at(k), at(k + 1)))));
            }
            for behind in [-18.0, -14.0, -10.0, -5.0, 0.0, 8.0] {
                let at = |k: i32| led(elbows, [behind, 10.0 + 0.5 * k as f64]).1;
                most = (0..100).fold(most, |m, k| m.max(length(sub(at(k), at(k + 1)))));
            }
            most
        };
        let (loose, free) = (most(LOOSE), most(r#""elbows":"free""#));
        assert!(loose < 4.0 && free > 20.0, "{loose} {free}");
        // It is behind that hand, below the shoulder.
        for to in [[-10.0, 32.0], [0.0, 30.0], [10.0, 35.0]] {
            let (_, elbow, _) = led(LOOSE, to);
            assert!(elbow[0] < to[0] - 8.0 && elbow[1] > 15.0, "{to:?}: {elbow:?}");
        }
    }

    #[test]
    fn a_hand_points_to_us_as_its_forearm_does() {
        let (mut off, mut least) = (0.0f64, [1.0f64; 2]);
        for x in (-40..=110).step_by(5) {
            for y in (-90..=100).step_by(5) {
                let (miss, _, long) = led(LOOSE, [x as f64, y as f64]);
                // (It gets there, both as short as they look.)
                off = off.max(miss * f64::from(length([x as f64, y as f64]) < 125.0));
                least = [least[0].min(long[0]), least[1].min(long[1])];
                // As much of it shows as of its forearm, or more.
                assert!(
                    long[1] <= 1.0 && long[1] >= HAND.min(long[0]) - 1e-9,
                    "{x} {y}: {long:?}"
                );
                assert!(long[0] < 0.75 || long[1] > 0.99, "{x} {y}: {long:?}");
            }
        }
        assert!(off < 0.6 && least[0] < 0.3 && least[1] < 0.65, "{off} {least:?}");
        // One that has something, or is kept turned, looks as it is drawn, or
        // half as much shorter as much as it is.
        let hand = |more: &str| led(&format!("{LOOSE}{more}"), [-12.0, 30.0]).2[1];
        assert_eq!([hand(r#","holds_arm":1"#), hand(r#","level_arm":[0,1]"#)], [1.0; 2]);
        let half = (1.0 - hand(r#","holds_arm":0.5"#)) / (1.0 - hand(""));
        assert!(hand("") < 0.9 && (0.4..0.6).contains(&half), "{} {half}", hand(""));
    }

    #[test]
    fn an_arm_gives_before_the_body_leans() {
        let head = |more: &str, to: P| {
            let r = rig(&format!(r#"{more},"reach_arm":[{},{}]"#, to[0], to[1]));
            (spot(&r, "torso", [0.0, -150.0], 0.0), off(&r, to))
        };
        // A little out of reach: the arm alone does it, or nearly.
        let ((stiff, _), (at, short)) = (head(r#""stretch":1"#, [64.0, -150.0]), head(SUPPLE, [64.0, -150.0]));
        assert!(stiff[0] > 5.0 && at[0] < 3.0 && short < 0.6, "{stiff:?} {at:?} {short}");
        // Further out it leans, and still gets there.
        let (at, short) = head(SUPPLE, [85.0, -140.0]);
        assert!(at[0] > 10.0 && short < 1.0, "{at:?} {short}");
        // Up high it stays upright.
        let (at, _) = head(SUPPLE, [10.0, -240.0]);
        assert!(at[0].abs() < 4.0, "{at:?}");
        // A hand that goes away at an even pace has the body follow evenly.
        let lean = |x: f64| head(SUPPLE, [x, -190.0]).0[0];
        for k in 0..50 {
            let x = 30.0 + k as f64;
            assert!((lean(x + 1.0) - lean(x)).abs() < 1.6, "at {x}");
        }
    }

    #[test]
    fn a_shoulder_goes_up_with_its_arm() {
        let top = |more: &str| spot(&rig(more), "arm", [0.0, -150.0], 0.0);
        let hangs = top(SUPPLE);
        assert_eq!(hangs, [0.0, -150.0]);
        let up = top(&format!(r#"{SUPPLE},"turn_arm":-170"#));
        assert!((-158.5..-156.0).contains(&up[1]) && up[0].abs() < 0.01, "{up:?}");
        let up = top(&format!(r#"{SUPPLE},"reach_arm":[5,-225]"#));
        assert!(up[1] < -156.0, "{up:?}");
        // Held out ahead, hardly.
        assert!(top(&format!(r#"{SUPPLE},"turn_arm":-90"#))[1] > -152.0);
        assert_eq!(top(r#""turn_arm":-170"#), [0.0, -150.0]);
    }
}
