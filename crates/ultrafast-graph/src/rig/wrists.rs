//! Loose wrists: a hand comes a little after the arm that takes it along, goes
//! past where that stops, and settles; and one that is held up isn't quite still.
//! How far it is behind is worked out from what the figure is told a few moments
//! before (its poses, its joints' own turns, where it reaches and stands), never
//! from where it was then.

use super::*;
use std::f64::consts::TAU;
use std::sync::OnceLock;

/// How often in a second a loose hand swings, how much of each swing dies down
/// (1: it doesn't swing), and how much of that is the air's and not its arm's:
/// that keeps it behind an arm that goes on evenly.
const SWINGS: f64 = 3.0;
const DIES: f64 = 0.4;
const AIR: f64 = 0.5;
/// Seconds between the moments that are looked at, and how many back.
const STEP: f64 = 1.0 / 30.0;
const LOOKS: usize = 12;
/// How far a wrist gives at most (radians), and how far from it a hand's weight
/// is, of the way to its palm.
const MOST: f64 = 0.5;
const WEIGHT: f64 = 1.6;
/// How far a palm goes in one step, of an arm's length, that is put there at
/// once (a cut): from where on that counts less, and from where on not at all.
const PUT: (f64, f64) = (0.35, 0.6);
/// How far a hand that is held up stirs while its figure breathes, as if it were
/// that far behind (of the way to its palm); and how far below its shoulder the
/// palm is (of an arm's length) of one that only hangs, and of one held up.
const STIRS: f64 = 0.2;
const HANGS: (f64, f64) = (0.92, 0.45);
/// How near to the middle of its figure's face a palm is that is before that, and
/// how far from it one is that isn't (of the way from its neck to its eyes).
const BEFORE: (f64, f64) = (1.0, 1.5);

/// How loose the hands of a figure are.
#[derive(Clone, Default)]
pub(super) struct Loose {
    /// For its near and its far arm, 0..1.
    told: [Option<Param>; 2],
    arms: [Option<Arc<Arm>>; 2],
}

/// An arm whose hand is loose.
struct Arm {
    hand: usize,
    /// The bones that hold that, the first of them first, and it.
    chain: Vec<usize>,
    /// Those, and all of the arm.
    with: Vec<bool>,
    /// Whether what it reaches for is known at any moment, whether the figure
    /// itself moves, as its own numbers say, and whether anything takes it along.
    reaches: bool,
    moves: bool,
    goes: bool,
    /// Where its palm is told to be, at each step, in the figure's own space and
    /// in the scene, and its shoulder in the first.
    palms: computed::Moments<[P; 3]>,
    /// How far its hand is behind that, own px.
    behind: computed::Moments<P>,
}

/// Whether a param is the figure's own to say: nothing that moves by itself has
/// a say in it, and might wait for the figure.
fn own(p: &Param) -> bool {
    let mut asks = false;
    p.each(&mut |p| asks |= matches!(p, Param::Computed(_)));
    !asks
}

/// How much the way of a palm in each step back counts for how far its hand is
/// behind: that in the scene, and that in the figure's own space (the air is
/// taken to go along with a figure).
///
/// (A weight on a spring, taken along by it. What it is by the way of its other
/// end is a swing that dies down, as many steps of it as count; the ways between
/// are straight. It stays exactly as far behind an even way as that has it: in
/// the scene not at all.)
fn counts() -> &'static [[f64; 2]; LOOKS] {
    static ALL: OnceLock<[[f64; 2]; LOOKS]> = OnceLock::new();
    ALL.get_or_init(|| {
        const FINE: usize = 32;
        let w = TAU * SWINGS;
        let (dies, swings) = (DIES * w, w * (1.0 - DIES * DIES).sqrt());
        let of = |air: f64| {
            let a = 2.0 * dies * (1.0 - air);
            let b = (w * w - a * dies) / swings;
            let goes = |s: f64| (-dies * s).exp() * (a * (swings * s).cos() + b * (swings * s).sin());
            let mut each = [0.0; LOOKS + 1];
            for i in 0..LOOKS * FINE {
                let s = (i as f64 + 0.5) / FINE as f64;
                let (k, u) = (i / FINE, s.fract());
                let much = goes(s * STEP) * STEP / FINE as f64;
                each[k] += much * (1.0 - u);
                each[k + 1] += much * u;
            }
            // (What is left out, in the last two.)
            let all: f64 = each.iter().sum();
            let far: f64 = each.iter().enumerate().map(|(k, c)| k as f64 * c).sum();
            let (all, far) = (1.0 - all, 2.0 * DIES * air / w / STEP - far);
            let last = far - (LOOKS - 1) as f64 * all;
            each[LOOKS] += last;
            each[LOOKS - 1] += all - last;
            each
        };
        let (free, drawn) = (of(0.0), of(AIR));
        // (A step back counts for all moments before it.)
        let from = |each: &[f64; LOOKS + 1], k: usize| each[k + 1..].iter().sum::<f64>();
        std::array::from_fn(|k| [from(&free, k), from(&drawn, k) - from(&free, k)])
    })
}

impl Loose {
    /// As a figure says it.
    pub fn of(rig: &Rig) -> Loose {
        let told = ["wrist_near", "wrist_far"].map(|k| rig.params.get(k).cloned());
        let arms = std::array::from_fn(|side| {
            told[side].as_ref()?;
            Arm::of(rig, side).map(Arc::new)
        });
        Loose { told, arms }
    }

    /// Whether no hand of it is loose.
    fn none(&self) -> bool {
        self.arms.iter().all(Option::is_none)
    }
}

impl Arm {
    /// None when what takes it along isn't the figure's own to say.
    fn of(rig: &Rig, side: usize) -> Option<Arm> {
        let top = rig.parts.arms[side]?;
        let hand = rig.hand_of(side)?;
        rig.bones[hand].tip?;
        let mut with = rig.with_what_holds(hand);
        let chain = rig.order.iter().copied().filter(|b| with[*b]).collect();
        for (b, with) in with.iter_mut().enumerate() {
            *with |= rig.arm_with(b) == Some(side);
        }
        let bones = rig.bones.iter().enumerate().filter(|(b, _)| with[*b]);
        let joints = bones.flat_map(|(_, bone)| [&bone.turn, &bone.long, &bone.shift].into_iter().flatten());
        let poses = rig.poses.iter().filter(|p| p.has(&with));
        let posed = poses.flat_map(|p| {
            let each = p.angles.iter().chain(&p.long).map(|(_, v)| v);
            each.chain(&p.shift).chain(&p.leans).chain(&p.weight)
        });
        let all: Vec<&Param> = joints.chain(posed).collect();
        let steps = !matches!(rig.gait, Gait::None | Gait::Idle) || rig.goes();
        let travels = rig.params.get("travel").filter(|_| steps);
        if !all.iter().copied().chain(travels).all(own) {
            return None;
        }
        let reach: Vec<&Param> = match &rig.bones[top].reach {
            Some((to, mix)) => std::iter::once(to).chain(mix).collect(),
            None => Vec::new(),
        };
        let reaches = !reach.is_empty() && reach.iter().all(|p| own(p));
        // (One that goes somewhere by itself does so evenly enough.)
        const STANDS: [&str; 5] = ["position", "rotation", "scale", "travel", "flip"];
        let stands: Vec<&Param> = STANDS.iter().filter_map(|k| rig.params.get(*k)).collect();
        let animated = |all: &[&Param]| all.iter().any(|p| p.is_animated());
        let moves = !rig.goes() && animated(&stands) && stands.iter().all(|p| own(p));
        Some(Arm {
            hand,
            chain,
            with,
            reaches,
            moves,
            goes: steps || animated(&all) || reaches && animated(&reach) || moves,
            palms: computed::Moments::new(),
            behind: computed::Moments::new(),
        })
    }
}

/// A body whose loose hands are turned as far as they are behind, and how far
/// each is: its bone, and own px.
type Trailing = (Body, [Option<(usize, P)>; 2]);

impl Pose {
    /// Whether it has any of these bones, or all of the figure.
    fn has(&self, with: &[bool]) -> bool {
        let its = |all: &[(usize, Param)]| all.iter().any(|(b, _)| with[*b]);
        its(&self.angles) || its(&self.long) || self.shift.is_some() || self.leans.is_some()
    }
}

impl Rig {
    /// The hand of its near (0) or far arm: the bone after its forearm.
    pub(super) fn hand_of(&self, side: usize) -> Option<usize> {
        self.child[self.child[self.parts.arms[side]?]?]
    }

    /// The hands that are told how their arm goes on ([`PER_HAND`]), as their
    /// numbers come: those it says how loose they are.
    pub fn loose_hands(&self) -> impl Iterator<Item = usize> {
        let told = |side: &usize| self.loose.told[*side].is_some();
        (0..2).filter(told).filter_map(|side| self.hand_of(side))
    }

    /// Whether a bone is `of`, or on it.
    pub fn is_on(&self, b: usize, of: usize) -> bool {
        self.with_what_holds(b)[of]
    }

    /// How much each pose has these bones at `t`, of those that do.
    fn weights_of(&self, t: f64, only: &[bool]) -> Weights {
        if self.weights.is_some() {
            return self.weights(t);
        }
        let of = |p: &Pose| p.weight.as_ref().filter(|_| p.has(only))?.eval(t)?.first().copied();
        let all = self.poses.iter().map(|p| of(p).unwrap_or(0.0)).enumerate();
        all.filter(|(_, w)| *w != 0.0).collect()
    }

    /// How much each pose has it, or these bones of it.
    pub(super) fn weights_with(&self, t: f64, only: Option<&[bool]>) -> Weights {
        match only {
            Some(only) => self.weights_of(t, only),
            None => self.weights(t),
        }
    }

    /// Where the palm of an arm is told to be at step `k`, and its shoulder
    /// ([`Arm::palms`]).
    fn palm_told(&self, side: usize, arm: &Arm, k: i64) -> [P; 3] {
        // (Before a film begins all is as it begins.)
        let k = k.max(0);
        if let Some(at) = arm.palms.get(k as u64) {
            return at;
        }
        match computed::lasting(|| self.palm_at(side, arm, k as f64 * STEP)) {
            (at, true) => arm.palms.put(k as u64, at),
            (at, false) => at,
        }
    }

    fn palm_at(&self, side: usize, arm: &Arm, t: f64) -> [P; 3] {
        let body = self.posed_of(t, Some(&arm.with));
        let (mut at, mut shoulder) = ([0.0; 2], [0.0; 2]);
        let (mut turn, mut last): (f64, Option<usize>) = (0.0, None);
        let looks = |v: P, b: usize| [v[0], v[1] * body.short[b]];
        for &b in &arm.chain {
            let bone = &self.bones[b];
            let from = match last {
                Some(p) => turned(looks(sub(bone.pivot, self.bones[p].pivot), p), turn),
                None => add(bone.pivot, body.whole),
            };
            at = add(add(at, from), body.shift[b]);
            if self.parts.arms[side] == Some(b) {
                shoulder = at;
            }
            turn = turn * (1.0 - bone.hang) + body.turn[b];
            last = Some(b);
        }
        let bone = &self.bones[arm.hand];
        if let Some(tip) = bone.tip {
            at = add(at, turned(looks(sub(tip, bone.pivot), arm.hand), turn));
        }
        let reach = self.parts.arms[side].and_then(|top| self.bones[top].reach.as_ref());
        if let Some((to, _)) = reach.filter(|_| arm.reaches)
            && let Some([x, y, ..]) = to.eval(t).as_deref()
        {
            at = body::mid(at, self.inward([*x, *y], t), self.reaches_by(side, t));
        }
        if !arm.moves {
            return [at, at, shoulder];
        }
        let ([x, y], to) = (at, self.stands_in(t));
        [
            at,
            std::array::from_fn(|i| to[i] * x + to[i + 2] * y + to[i + 4]),
            shoulder,
        ]
    }

    /// Where the figure stands in the scene, as [`Rig::root_at`] has it.
    fn stands_in(&self, t: f64) -> [f64; 6] {
        let (at, s, turn) = self.stood(t);
        let (x, y) = (turned([s[0], 0.0], turn), turned([0.0, s[1]], turn));
        [x[0], x[1], y[0], y[1], at[0], at[1]]
    }

    /// How much an arm goes where it is told to reach.
    fn reaches_by(&self, side: usize, t: f64) -> f64 {
        self.parts.arms[side].map_or(0.0, |top| self.reached(top, t))
    }

    /// How far the hand of an arm is behind at step `k`, own px.
    fn behind_then(&self, side: usize, arm: &Arm, k: i64) -> P {
        if let Some(d) = arm.behind.get(k as u64) {
            return d;
        }
        match computed::lasting(|| self.behind_at(side, arm, k)) {
            (d, true) => arm.behind.put(k as u64, d),
            (d, false) => d,
        }
    }

    fn behind_at(&self, side: usize, arm: &Arm, k: i64) -> P {
        let at: [[P; 3]; LOOKS + 1] = std::array::from_fn(|i| self.palm_told(side, arm, k - i as i64));
        let sum = |space: usize, long: f64| {
            let mut all = [0.0; 2];
            for (i, much) in counts().iter().enumerate() {
                let way = sub(at[i + 1][space], at[i][space]);
                let far = length(way) / long.max(1e-9);
                let much = much[1 - space] * (1.0 - smooth((far - PUT.0) / (PUT.1 - PUT.0)));
                all = add(all, [way[0] * much, way[1] * much]);
            }
            all
        };
        let long = self.parts.arm;
        let own = sum(0, long);
        let scene = match arm.moves {
            false => sum(1, long),
            // (As it is drawn in the scene now.)
            true => {
                let m = self.stands_in(k.max(0) as f64 * STEP);
                let much = m[0] * m[3] - m[1] * m[2];
                let [x, y] = sum(1, long * much.abs().sqrt());
                match much.abs() < 1e-9 {
                    true => [0.0; 2],
                    false => [(m[3] * x - m[2] * y) / much, (m[0] * y - m[1] * x) / much],
                }
            }
        };
        add(own, scene)
    }

    /// How far a hand that is held up stirs at `t`, own px: nobody holds one quite
    /// still.
    fn stirs(&self, side: usize, arm: &Arm, t: f64) -> P {
        let breathe = self.num("breathe", t, 0.0).clamp(0.0, 1.0);
        let bone = &self.bones[arm.hand];
        let Some(palm) = bone
            .tip
            .map(|tip| length(sub(tip, bone.pivot)))
            .filter(|_| breathe > 0.0)
        else {
            return [0.0; 2];
        };
        let u = (t / STEP).fract().rem_euclid(1.0);
        let [a, b] = [0, 1].map(|i| {
            let [palm, _, shoulder] = self.palm_told(side, arm, (t / STEP).floor() as i64 + i);
            (palm[1] - shoulder[1]) / self.parts.arm.max(1e-9)
        });
        let up = smooth((HANGS.0 - (a + (b - a) * u)) / (HANGS.0 - HANGS.1));
        let from = self.seed + 2.4 * side as f64;
        let goes = |every: f64, from: f64| (t * TAU / every + from).sin();
        let far = STIRS * palm * breathe * up;
        [
            far * (0.6 * goes(2.9, 1.7 * from) + 0.4 * goes(1.2, 3.1 * from + 1.0)),
            far * (0.6 * goes(3.7, 2.3 * from + 2.0) + 0.4 * goes(1.4, 1.3 * from)),
        ]
    }

    /// How far a loose hand is behind where its arm has it at `t`, own px: as
    /// far as nothing else has it, nor holds it.
    fn behind(&self, side: usize, t: f64, body: &Body) -> Option<P> {
        let (arm, top) = (self.loose.arms[side].as_ref()?, self.parts.arms[side]?);
        let of = |p: &Option<Param>| p.as_ref().and_then(|p| p.eval(t)?.first().copied()).unwrap_or(0.0);
        let put = [body.rests[top], body.ends[top]].map(|e| e.map_or(0.0, |e| e.much));
        let has = [
            of(&self.held[side]),
            self.level(top, t).map_or(0.0, |l| l.2),
            self.busy(side, t),
            body.aims[top].map_or(0.0, |a| a.much),
            put[0].max(put[1]),
            if arm.reaches { 0.0 } else { self.reaches_by(side, t) },
        ];
        let free = has.iter().fold(1.0, |free, w| free * (1.0 - w.clamp(0.0, 1.0)));
        let much = of(&self.loose.told[side]).clamp(0.0, 1.0) * free;
        if much <= 1e-4 {
            return None;
        }
        // Between two steps as a soft line through them goes.
        let (k, u) = ((t / STEP).floor(), (t / STEP).fract().rem_euclid(1.0));
        let at = |i: i64| match arm.goes {
            true => self.behind_then(side, arm, k as i64 + i),
            false => [0.0; 2],
        };
        let [a, b, c, d] = [at(-1), at(0), at(1), at(2)];
        let stirs = self.stirs(side, arm, t);
        let d: P = std::array::from_fn(|i| {
            let (a, b, c, d) = (a[i], b[i], c[i], d[i]);
            let curve = ((3.0 * (b - c) + d - a) * u + 2.0 * a - 5.0 * b + 4.0 * c - d) * u + c - a;
            much * (b + 0.5 * u * curve + stirs[i])
        });
        (length(d) > 1e-3).then_some(d)
    }

    /// The body with its loose hands behind: None when none is.
    pub(super) fn trailing(&self, t: f64, body: &Body, how: How) -> Option<Trailing> {
        if self.loose.none() || !how.ends || how.stiff {
            return None;
        }
        let mut out: Option<Trailing> = None;
        for side in 0..2 {
            let Some(arm) = self.loose.arms[side]
                .as_ref()
                .filter(|a| how.only.is_none_or(|o| o[a.hand]))
            else {
                continue;
            };
            let Some(d) = self.behind(side, t, body) else { continue };
            let bone = &self.bones[arm.hand];
            let Some(way) = bone.tip.map(|tip| sub(tip, bone.pivot)) else {
                continue;
            };
            // The way it points now, whatever has its arm there.
            let how = How {
                only: Some(&arm.with),
                stiff: true,
                ..how
            };
            let is = self.placed(t, body, how, &mut Default::default())[arm.hand].turn;
            let ([x, y], long) = (turned(way, is), length(way).max(1e-9));
            let gives = (x * d[1] - y * d[0]) / (WEIGHT * long * long);
            let (body, all) = out.get_or_insert_with(|| (body.clone(), [None; 2]));
            body.turn[arm.hand] += MOST * (gives / MOST).tanh();
            all[side] = Some((arm.hand, d));
        }
        out
    }

    /// What the hand `b` is told of its arm: how far its forearm is turned from
    /// how it is drawn before that hand (degrees) and how long it looks, of its
    /// length; how far the hand is behind (right and down as it is drawn, of the
    /// way from its wrist to its palm); and how much it is before its face.
    fn tells(&self, b: usize, placed: &[Placed]) -> [f64; PER_HAND] {
        let (is, bone) = (&placed[b], &self.bones[b]);
        let Some(fore) = bone.parent else {
            return [0.0, 1.0, 0.0, 0.0, 0.0];
        };
        let back = sub(self.bones[fore].pivot, bone.pivot);
        // (In the px the hand is drawn in, that may look shorter itself.)
        let into = |v: P, turn: f64| {
            let v = turned(v, turn - is.turn);
            [v[0] / is.scale[0].max(0.05), v[1] / is.scale[1].max(0.05)]
        };
        let drawn = |v: P, scale: P| [v[0] * scale[0], v[1] * scale[1]];
        let goes = into(drawn(back, placed[fore].scale), placed[fore].turn);
        let palm = bone.tip.map_or(1.0, |tip| length(sub(tip, bone.pivot))).max(1e-9);
        let behind = into(is.behind, 0.0);
        [
            toward(angle(back), angle(goes)).to_degrees(),
            length(goes) / length(back).max(1e-9),
            behind[0] / palm,
            behind[1] / palm,
            self.before_its_face(b, placed),
        ]
    }

    /// How much the hand `b` is before its figure's own face, 0..1: never one that is
    /// drawn before that, and so under it.
    fn before_its_face(&self, b: usize, placed: &[Placed]) -> f64 {
        let (Some(head), Some((face, far))) = (self.parts.head, self.parts.face) else {
            return 0.0;
        };
        let Some(palm) = self.bones[b].tip.filter(|_| b > head) else {
            return 0.0;
        };
        let spot = |b: usize, p: P| {
            let (is, v) = (&placed[b], sub(p, self.bones[b].pivot));
            add(is.at, turned([v[0] * is.scale[0], v[1] * is.scale[1]], is.turn))
        };
        let [x, y] = placed[head].scale;
        let far = far * (x * y).abs().sqrt();
        let is = length(sub(spot(b, palm), spot(head, face))) / far.max(1e-9);
        1.0 - smooth((is - BEFORE.0) / (BEFORE.1 - BEFORE.0))
    }

    /// The numbers of [`Rig::loose_hands`].
    pub(super) fn told_hands(&self, placed: &[Placed]) -> Vec<f64> {
        self.loose_hands().flat_map(|b| self.tells(b, placed)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::acts::tests::does;
    use super::super::tests::{close, spot};
    use super::*;

    /// Somebody with a hand on its near arm: 60 px of arm that hangs, a palm 10
    /// px from its wrist.
    fn person(params: &str) -> Rig {
        let n = format!(
            r#"{{"op":"rig","params":{{{params}}},"items":[
            {{"id":"hips","pivot":[0,-100]}},{{"id":"torso","parent":"hips","pivot":[0,-100]}},
            {{"id":"arm","parent":"torso","pivot":[0,-150],"source":"a","arm":"near"}},
            {{"id":"fore","parent":"arm","pivot":[0,-120],"tip":[0,-90],"source":"a"}},
            {{"id":"hand","parent":"fore","pivot":[0,-90],"tip":[0,-80],"source":"a"}},
            {{"id":"thumb","parent":"hand","pivot":[0,-90],"source":"a"}},
            {{"pose":"out","arm":-90}},{{"pose":"nods","head":20}},
            {{"id":"head","parent":"torso","pivot":[0,-160],"source":"a"}}]}}"#
        );
        let (rig, bad) = Rig::of(&serde_json::from_str(&n).unwrap());
        assert!(bad.is_empty(), "{bad:?}");
        rig.unwrap()
    }

    /// How far its hand is turned from its forearm: degrees.
    fn bent(r: &Rig, t: f64) -> f64 {
        let (all, of) = (r.at(t), |id: &str| ROOT + PER_BONE * r.bone(id).unwrap() + 2);
        toward(all[of("fore")].to_radians(), all[of("hand")].to_radians()).to_degrees()
    }

    /// Degrees each way it bends from `from` to `to`, a frame at a time.
    fn most(r: &Rig, from: f64, to: f64) -> [f64; 2] {
        let n = ((to - from) * 60.0) as usize;
        let all = (0..=n).map(|k| bent(r, from + k as f64 / 60.0));
        all.fold([0.0; 2], |[a, b], v| [f64::min(a, v), f64::max(b, v)])
    }

    /// Its arm goes up ahead a little: counterclockwise.
    const UP: &str = r#""turn_arm":{"keys":[[0.5,0,"in_out_sine"],[1,-40]]}"#;

    #[test]
    fn a_turn_samples_the_same_hold_boundary_from_either_end() {
        let weight = |t: f64| ((t - 0.6) / 0.6).clamp(0.0, 1.0);
        let when = When::of(37.0 / 60.0, weight).unwrap();
        assert_eq!(when.whole, 1.2);
        assert_eq!(Some(when), When::of(0.88, weight));
    }

    #[test]
    fn a_loose_wrist_and_its_stiff_pass_keep_separate_turns() {
        let r = person(&format!(
            r#""wrist_near":1,{UP},"level_arm":{{"keys":[[0.5,[90,1]],[1,[90,0]]]}}"#
        ));
        let arm = r.bone("arm").unwrap();
        let t = 0.76;
        let when = When::of(t, |t| r.level(arm, t).map_or(0.0, |l| l.2));
        for stiff in [true, false] {
            let how = How {
                stiff,
                ends: true,
                round: LAST + 1,
                ..Default::default()
            };
            r.way(arm, LAST, t, (0.0, 1.0), when, how).unwrap();
        }
        assert_eq!(r.rounds.read().unwrap().len(), 2);
    }

    #[test]
    fn a_loose_hand_comes_after_its_arm_goes_past_it_and_settles() {
        let r = person(&format!(r#""wrist_near":1,{UP}"#));
        let [_, behind] = most(&r, 0.5, 0.9);
        let [past, _] = most(&r, 0.9, 1.4);
        assert!(
            (8.0..25.0).contains(&behind) && (-20.0..-4.0).contains(&past),
            "{behind} {past}"
        );
        assert_eq!([bent(&r, 0.2), bent(&r, 0.45), bent(&r, 1.6), bent(&r, 3.0)], [0.0; 4]);
        // Never at once.
        for k in 0..120 {
            let (a, b) = (bent(&r, k as f64 / 60.0), bent(&r, (k + 1) as f64 / 60.0));
            assert!((a - b).abs() < 5.0, "at {k}: {a} {b}");
        }
        // As loose as it is said to be, and not at all when that is left out.
        let half = most(&person(&format!(r#""wrist_near":0.5,{UP}"#)), 0.5, 0.9)[1];
        assert!((0.45..0.6).contains(&(half / behind)), "{half} {behind}");
        for none in ["", r#""wrist_far":1,"#, r#""wrist_near":0,"#] {
            assert_eq!(most(&person(&format!("{none}{UP}")), 0.0, 2.0), [0.0; 2]);
        }
        // Whatever has its arm there: a pose, and what it reaches for.
        let r = person(r#""wrist_near":1,"pose_out":{"keys":[[0.5,0,"in_out_sine"],[1,0.4444444444]]}"#);
        assert!((most(&r, 0.5, 0.9)[1] - behind).abs() < 1e-6);
    }

    #[test]
    fn a_loose_hand_is_where_it_is_told_to_reach() {
        let to = |t: f64| [30.0 + 8.0 * (6.0 * t).sin(), -150.0 + 25.0 * (9.0 * t).cos()];
        let r = person(
            r#""wrist_near":1,"elbows":"loose","reach_at_hand":[0,-80],
            "reach_arm":{"expr":["30 + 8 * sin(6 * t)","-150 + 25 * cos(9 * t)"]}"#,
        );
        for k in 0..60 {
            let t = k as f64 / 30.0;
            close(spot(&r, "hand", [0.0, -80.0], t), to(t), 0.1);
        }
        let [a, b] = most(&r, 0.5, 2.0);
        assert!(a < -8.0 && b > 8.0, "{a} {b}");
        // (And that is where it is said to be.)
        let is = r.reaching(0.7)[0];
        assert!(length(sub(is.is, is.to)) < 0.1, "{is:?}");
    }

    #[test]
    fn what_a_hand_has_or_keeps_to_holds_it() {
        let of = |more: &str| most(&person(&format!(r#""wrist_near":1,{UP}{more}"#)), 0.5, 0.9)[1];
        let free = of("");
        assert_eq!(of(r#","holds_arm":1"#), 0.0);
        let half = of(r#","holds_arm":0.5"#) / free;
        assert!((0.45..0.6).contains(&half), "{half}");
        // Kept turned, it is as it is kept.
        let kept = person(&format!(r#""wrist_near":1,{UP},"level_arm":[-60,1]"#));
        let hand = |t: f64| kept.at(t)[ROOT + PER_BONE * kept.bone("hand").unwrap() + 2];
        assert!((hand(0.8) - hand(0.95)).abs() < 1e-6, "{} {}", hand(0.8), hand(0.95));
    }

    #[test]
    fn a_hand_that_is_held_up_stirs_as_its_figure_breathes() {
        let of = |params: &str| most(&person(&format!(r#""wrist_near":1,{params}"#)), 0.0, 20.0);
        let [a, b] = of(r#""breathe":1,"turn_arm":-90"#);
        assert!((-8.0..-4.0).contains(&a) && (4.0..8.0).contains(&b), "{a} {b}");
        // It goes slowly.
        let r = person(r#""wrist_near":1,"breathe":1,"turn_arm":-90"#);
        for k in 0..600 {
            let (a, b) = (bent(&r, k as f64 / 30.0), bent(&r, (k + 1) as f64 / 30.0));
            assert!((a - b).abs() < 1.0, "at {k}: {a} {b}");
        }
        // Not one that hangs, nor of what doesn't breathe; and what it has holds it.
        for still in [
            r#""breathe":1"#,
            r#""turn_arm":-90"#,
            r#""breathe":1,"turn_arm":-90,"holds_arm":1"#,
        ] {
            assert_eq!(of(still), [0.0; 2], "{still}");
        }
    }

    #[test]
    fn a_figure_that_goes_takes_its_hands_along() {
        // At an even pace it holds them back nowhere, as the air doesn't.
        let goes = |keys: &str| {
            person(&format!(
                r#""wrist_near":1,"turn_arm":-90,"position":{{"keys":{keys}}}"#
            ))
        };
        let even = goes("[[0,[0,0]],[4,[0,-800]]]");
        assert_eq!(most(&even, 1.0, 3.0), [0.0; 2]);
        // It is held back as that sets off, and goes on as it stops.
        let hop = goes(r#"[[1,[0,0],"in_out_sine"],[1.4,[0,-60]]]"#);
        let ([_, down], [up, _]) = (most(&hop, 1.0, 1.25), most(&hop, 1.25, 1.6));
        assert!(down > 5.0 && up < -5.0, "{down} {up}");
        // The same as it faces the other way.
        let left = person(
            r#""wrist_near":1,"turn_arm":-90,"flip":true,"position":{"keys":[[1,[0,0],"in_out_sine"],[1.4,[0,-60]]]}"#,
        );
        assert!((most(&left, 1.0, 1.25)[1] - down).abs() < 1e-6);
        // What is put elsewhere at once doesn't throw them.
        for cut in [
            goes(r#"[[1,[0,0],"hold"],[1.01,[0,-600]]]"#),
            person(r#""wrist_near":1,"turn_arm":{"keys":[[1,0,"hold"],[1.01,-120]]}"#),
        ] {
            assert_eq!(most(&cut, 0.5, 2.0), [0.0; 2]);
        }
    }

    #[test]
    fn a_hand_is_told_how_its_arm_goes_on_from_it() {
        let told = |r: &Rig, t: f64| {
            let all = r.at(t);
            <[f64; PER_HAND]>::try_from(&all[all.len() - PER_HAND..]).unwrap()
        };
        // (As many numbers as ever without it.)
        let long = |more: &str| person(more).at(0.0).len();
        assert_eq!(long(r#""wrist_near":0"#), long("") + PER_HAND);
        assert_eq!(person("").loose_hands().count(), 0);
        let r = person(r#""wrist_near":0"#);
        let hand = r.bone("hand").unwrap();
        assert_eq!(r.loose_hands().collect::<Vec<_>>(), [hand]);
        let on = |id: &str| r.is_on(r.bone(id).unwrap(), hand);
        assert_eq!([on("hand"), on("thumb"), on("fore")], [true, true, false]);
        assert_eq!(told(&r, 0.0), [0.0, 1.0, 0.0, 0.0, 0.0]);
        // Its hand turned, its forearm goes on the other way.
        let r = person(r#""wrist_near":0,"turn_hand":40,"long_fore":0.5"#);
        let is = told(&r, 0.0);
        assert!((is[0] + 40.0).abs() < 1e-9 && (is[1] - 0.5).abs() < 1e-9, "{is:?}");
        // Behind its arm, by so much of the way to its palm, as it is drawn.
        let r = person(&format!(r#""wrist_near":1,{UP}"#));
        let is = told(&r, 0.6);
        assert!(is[2] < -0.2 && is[3].abs() < 0.2 && bent(&r, 0.6) > 2.0, "{is:?}");
    }

    #[test]
    fn a_hand_is_told_when_it_is_before_its_figures_face() {
        // Its eyes 40 px over its neck, its head drawn after the arm or before it.
        let told = |over: bool, params: &str, to: P| {
            let head = r#"{"id":"head","parent":"torso","pivot":[0,-160],"source":"a"},
                {"id":"eye_l","parent":"head","pivot":[-10,-200],"source":"a","blink":true},
                {"id":"eye_r","parent":"head","pivot":[10,-200],"source":"a","blink":true}"#;
            let arm = r#"{"id":"arm","parent":"torso","pivot":[-30,-140],"source":"a","arm":"near"},
                {"id":"fore","parent":"arm","pivot":[-30,-90],"tip":[-30,-40],"source":"a"},
                {"id":"hand","parent":"fore","pivot":[-30,-40],"tip":[-30,-30],"source":"a"}"#;
            let (first, last) = if over { (head, arm) } else { (arm, head) };
            let n = format!(
                r#"{{"op":"rig","params":{{"wrist_near":0,"lean":0,"reach_at_hand":[-30,-30],"reach_arm":[{},{}]{params}}},"items":[
                {{"id":"torso","pivot":[0,-100]}},{first},{last}]}}"#,
                to[0], to[1]
            );
            let (rig, bad) = Rig::of(&serde_json::from_str(&n).unwrap());
            assert!(bad.is_empty(), "{bad:?}");
            let all = rig.unwrap().at(0.0);
            all[all.len() - 1]
        };
        // At its cheek, its chin and its ear, and not at its chest or out before it.
        for at in [[12.0, -186.0], [0.0, -152.0], [-30.0, -190.0]] {
            assert!(told(true, "", at) > 0.95, "{at:?}: {}", told(true, "", at));
        }
        for at in [[10.0, -120.0], [70.0, -180.0]] {
            assert_eq!(told(true, "", at), 0.0, "{at:?}");
        }
        // More and more as it comes there.
        let on_its_way = [130.0, 135.0, 140.0, 145.0, 150.0].map(|y| told(true, "", [0.0, -y]));
        assert!(on_its_way.is_sorted_by(|a, b| a < b), "{on_its_way:?}");
        // However large it is; and never one that its head is drawn over.
        assert!(told(true, r#","scale":3,"position":[400,900]"#, [436.0, 342.0]) > 0.95);
        assert_eq!(told(false, "", [12.0, -186.0]), 0.0);
    }

    #[test]
    fn what_a_hand_is_told_for_nothing_isnt_kept() {
        use crate::computed::{Motion, Shared, whole};
        // Something that asks where somebody stands, then how for nothing, as it
        // waits for itself, and then in earnest.
        struct Asks(Rig, OnceLock<Arc<Shared>>);
        impl Motion for Arc<Asks> {
            fn at(&self, t: f64) -> Vec<f64> {
                self.0.root_at(t);
                assert_eq!(whole(|| (self.1.get().unwrap().at(t), self.0.at(t))), None);
                self.0.at(t)
            }
        }
        // Who sets off, its arms swinging.
        let walks = || {
            does(
                r#""wrist_near":1"#,
                r#"{"id":"hand","parent":"fore","pivot":[0,-90],"tip":[0,-80],"source":"a"},
                {"do":"walk","from":0.5,"to":[400,0]}"#,
            )
        };
        let asks = Arc::new(Asks(walks(), OnceLock::new()));
        let all = Shared::new(asks.clone());
        asks.1.set(all.clone()).ok();
        assert_eq!(*all.at(1.0), walks().at(1.0));
        assert!(bent(&walks(), 1.0).abs() > 1.0, "{}", bent(&walks(), 1.0));
    }

    #[test]
    fn what_others_say_of_an_arm_leaves_its_hand_as_it_is() {
        use crate::computed::{Computed, Motion, Shared};
        struct Goes;
        impl Motion for Goes {
            fn at(&self, t: f64) -> Vec<f64> {
                vec![-90.0 * smooth(t), -90.0]
            }
        }
        let of = Shared::new(Goes);
        let told = |k: &str, len: usize| {
            let mut n: Node = serde_json::from_str(
                r#"{"op":"rig","params":{"wrist_near":1,"turn_arm":{"keys":[[0,0],[0.5,-60]]}},"items":[
                {"id":"torso","pivot":[0,-100]},{"id":"head","parent":"torso","pivot":[0,-160]},
                {"id":"arm","parent":"torso","pivot":[0,-150],"source":"a","arm":"near"},
                {"id":"fore","parent":"arm","pivot":[0,-120],"tip":[0,-90],"source":"a"},
                {"id":"hand","parent":"fore","pivot":[0,-90],"tip":[0,-80],"source":"a"}]}"#,
            )
            .unwrap();
            let of = of.clone();
            n.params
                .insert(k.into(), Param::Computed(Computed { of, from: 0, len }));
            most(&Rig::of(&n).0.unwrap(), 0.0, 1.0)[1]
        };
        // (Where that was a moment ago may wait for this figure.)
        assert_eq!([told("turn_fore", 1), told("reach_arm", 2)], [0.0; 2]);
        // Its head is no matter.
        assert!(told("turn_head", 1) > 5.0);
    }
}
