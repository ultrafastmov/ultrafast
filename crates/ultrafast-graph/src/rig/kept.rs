//! An arm that is seen from the front doesn't leap from one picture to the next.
//! Where its forearm points toward us, all may be one way now and another way a
//! moment later: how the hand is turned that it is told to keep turned, for its
//! wrist bends only so far from there ([`wrist`]), and on which side of its hand its
//! elbow is, for that hangs beside its body but gets out of the way of the hand
//! ([`Rig::hung`]). So what is more than an arm does in a moment is spread over the
//! moments before and after. Its palm stays where it is: all goes round that.

use super::*;

/// Seconds between the moments that are looked at, and how many before and after.
const STEP: f64 = 1.0 / 60.0;
const LOOKS: usize = 7;
/// How far a hand, and a forearm, turns at most from one of them to the next
/// (radians).
const HAND: f64 = 0.26;
const FORE: f64 = 0.26;
/// How far a hand goes from one to the next, of an arm's length, that is put there at
/// once (a cut): from where on that counts less, and from where on all of the arm
/// goes at once as well.
const PUT: (f64, f64) = (0.2, 0.4);

/// How far an elbow goes from one to the next, of its upper bone's length, that
/// leaps: from where on that counts, and from where on all of it does.
const LEAPS: (f64, f64) = (0.1, 0.25);

/// How an arm is at a moment.
#[derive(Debug, Clone, Copy)]
struct Then {
    shoulder: P,
    elbow: P,
    wrist: P,
    palm: P,
    /// How its forearm is turned by each of what brings it ([`Rounds::to`]), and its
    /// hand after all of that.
    fores: [Option<f64>; LAST],
    hand: f64,
    /// How that hand is kept turned as far as its wrist lets it, how it is told to
    /// be, and how much.
    kept: Option<[f64; 3]>,
}

/// How an arm is after all: how its hand is turned, how much further than its wrist
/// has it that goes round its palm, and how each of what brings the arm has its
/// forearm turned.
#[derive(Debug, Clone, Copy)]
pub(super) struct Calm {
    pub hand: f64,
    pub more: f64,
    pub fores: [Option<f64>; LAST],
}

/// How the near and the far arm of a figure are, step by step.
pub(super) struct Kept([computed::Moments<Then>; 2]);

impl Kept {
    /// (Seen from the side, a forearm hardly ever points toward us.)
    pub fn of(rig: &Rig) -> Option<Arc<Kept>> {
        rig.deep
            .is_some()
            .then(|| Arc::new(Kept([computed::Moments::new(), computed::Moments::new()])))
    }
}

/// An arm: its upper bone, its lower one and its hand.
type Arm = [usize; 3];

impl Rig {
    fn then(&self, [arm, low, hand]: Arm, placed: &[Placed], turns: &Rounds) -> Then {
        let (is, bone) = (&placed[hand], &self.bones[hand]);
        let [x, y] = bone.tip.map_or([0.0; 2], |tip| sub(tip, bone.pivot));
        Then {
            shoulder: placed[arm].at,
            elbow: placed[low].at,
            wrist: is.at,
            palm: add(is.at, turned([x * is.scale[0], y * is.scale[1]], is.turn)),
            fores: std::array::from_fn(|k| turns.to[k].map(|[_, to, _]| to)),
            hand: is.turn,
            kept: turns.to[LAST].map(|[_, to, much]| [to, turns.told, much]),
        }
    }

    /// How an arm is at step `k`.
    fn then_at(&self, side: usize, bones: Arm, k: i64) -> Option<Then> {
        let all = &self.kept.as_ref()?.0[side];
        // (Before a film begins all is as it begins.)
        let k = k.max(0);
        if let Some(then) = all.get(k as u64) {
            return Some(then);
        }
        let work = || {
            let only = self.with_what_holds(bones[2]);
            let how = How {
                reach: true,
                only: Some(&only),
                ..Default::default()
            };
            let mut turns = Default::default();
            let placed = self.solve(k as f64 * STEP, true, how, &mut turns);
            self.then(bones, &placed, &turns[side])
        };
        Some(match computed::lasting(work) {
            (then, true) => all.put(k as u64, then),
            (then, false) => then,
        })
    }

    /// How its arms are at `t`, where that isn't as they are placed.
    pub(super) fn calm(&self, t: f64, placed: &[Placed], turns: &[Rounds; 2]) -> Option<[Option<Calm>; 2]> {
        self.kept.as_ref()?;
        let all = [0, 1].map(|side| {
            let arm = self.parts.arms[side]?;
            let bones = [arm, self.child[arm]?, self.hand_of(side)?];
            let brought = self.level[side].is_some() || self.bones[arm].reach.is_some() || !self.acts.is_empty();
            if !brought {
                return None;
            }
            self.calm_arm(side, bones, t, self.then(bones, placed, &turns[side]))
        });
        all.iter().any(Option::is_some).then_some(all)
    }

    fn calm_arm(&self, side: usize, bones: Arm, t: f64, now: Then) -> Option<Calm> {
        let k = (t / STEP + 1e-6).floor();
        let u = Some(t / STEP - k).filter(|u| *u > 1e-6).unwrap_or(0.0);
        // (So many that how its hand is after all is known of each of those around it.)
        let first = k as i64 - 2 * LOOKS as i64;
        let steps = (0..4 * LOOKS + 2).map(|i| computed::arm_step(i, || self.then_at(side, bones, first + i as i64)));
        let steps = steps.collect::<Option<Vec<Then>>>()?;
        let long = self.parts.arm.max(1e-9);
        // (A hand that turns over takes its palm round its wrist, or its wrist round
        // that.)
        let goes = |two: &[Then]| {
            let by = [sub(two[1].palm, two[0].palm), sub(two[1].wrist, two[0].wrist)];
            let far = by.map(length).into_iter().fold(f64::INFINITY, f64::min) / long;
            1.0 - smooth((far - PUT.0) / (PUT.1 - PUT.0))
        };
        // How much of what turns it from each to the next is too much.
        let over = |of: &dyn Fn(&Then) -> Option<f64>, most: f64| -> Vec<f64> {
            let each = steps.windows(2).map(|two| {
                let (Some(a), Some(b)) = (of(&two[0]), of(&two[1])) else {
                    return 0.0;
                };
                let (d, most) = (toward(a, b), most.max(1.2 * two[0].told_to(&two[1])));
                let over = d - d.clamp(-most, most);
                if over == 0.0 { 0.0 } else { over * goes(two) }
            });
            each.collect()
        };
        let here = 2 * LOOKS;
        let hands = over(&|then| Some(then.hand), HAND);
        let kept = over(&|then| Some(then.kept?[0]), HAND);
        // (Between two steps it is about between them.)
        let between = |[a, b]: [Option<f64>; 2], now: Option<f64>, most: f64| match (a, b, now) {
            (Some(a), Some(b), Some(now)) if u > 0.0 => {
                let off = toward(a + toward(a, b) * u, now);
                off.clamp(-most / 2.0, most / 2.0) - off
            }
            _ => 0.0,
        };
        let two = [here, here + 1];
        let hand = spread(&hands, here, u) + between(two.map(|i| Some(steps[i].hand)), Some(now.hand), HAND);
        let of = |then: &Then| then.kept.map(|k| k[0]);
        let more = spread(&kept, here, u) + between(two.map(|i| of(&steps[i])), of(&now), HAND);
        // How its forearm is turned, once its hand is as it is after all.
        let after: Vec<(f64, P)> = (0..steps.len())
            .map(|i| self.fore_after(bones, &steps[i], spread(&hands, i, 0.0)))
            .collect();
        // (It turns fast with a hand that goes fast: only an elbow that leaps isn't
        // where it was.)
        let upper = length(sub(self.bones[bones[1]].pivot, self.bones[bones[0]].pivot));
        let leaps = |i: usize| {
            let far = length(sub(after[i + 1].1, after[i].1)) / upper.max(1e-9);
            smooth((far - LEAPS.0) / (LEAPS.1 - LEAPS.0)) * goes(&steps[i..i + 2])
        };
        // (All of it, not how much further than it hangs: that may be on its other side
        // already for a hand so little off.)
        let mut still = hand == 0.0 && more == 0.0;
        let fores = std::array::from_fn(|by| {
            let all: Vec<Option<f64>> = (steps.iter().zip(&after))
                .map(|(then, after)| Some(then.fores[by]? + after.0))
                .collect();
            let over: Vec<f64> = (0..steps.len() - 1)
                .map(|i| {
                    let (Some(a), Some(b)) = (all[i], all[i + 1]) else {
                        return 0.0;
                    };
                    let d = toward(a, b);
                    let over = d - d.clamp(-FORE, FORE);
                    if over == 0.0 { 0.0 } else { over * leaps(i) }
                })
                .collect();
            let now = now.fores[by]? + self.fore_after(bones, &now, hand).0;
            let further = spread(&over, here, u) + between(two.map(|i| all[i]), Some(now), FORE);
            still &= further == 0.0;
            Some(now + further)
        });
        (!still).then_some(Calm {
            hand: now.hand + hand,
            more,
            fores,
        })
    }

    /// How much further a forearm is turned whose hand goes that far round its palm,
    /// and where its elbow is then, from its shoulder.
    fn fore_after(&self, [arm, low, hand]: Arm, then: &Then, by: f64) -> (f64, P) {
        let elbow = sub(then.elbow, then.shoulder);
        let by = by * then.kept.map_or(0.0, |[_, _, much]| much);
        if by == 0.0 {
            return (0.0, elbow);
        }
        let of = |a: usize, b: usize| sub(self.bones[a].pivot, self.bones[b].pivot);
        let hung = |wrist: P| {
            let lower = [of(hand, low), [0.0; 2]];
            let bent = self.hung(arm, [then.shoulder, wrist], of(low, arm), lower, 1.0, 0.0);
            (bent.fore(), turned([length(bent.ends[0]), 0.0], bent.top))
        };
        let wrist = add(then.palm, turned(sub(then.wrist, then.palm), by));
        let (was, is) = (hung(then.wrist), hung(wrist));
        (toward(was.0, is.0), add(elbow, sub(is.1, was.1)))
    }
}

/// What is too much in each step spread over the moments around it: how much more
/// that is `u` after step `at` than where all of it is there at once.
fn spread(over: &[f64], at: usize, u: f64) -> f64 {
    let mut all = 0.0;
    for (i, over) in over.iter().enumerate().filter(|(_, over)| **over != 0.0) {
        let since = at as f64 + u - i as f64;
        let there = smooth(((since - 0.5) / LOOKS as f64 + 1.0) / 2.0);
        all += over * (there - since.clamp(0.0, 1.0));
    }
    all
}

impl Then {
    /// How far what it is told turns it until `next`: at once, as it is had or let go.
    fn told_to(&self, next: &Then) -> f64 {
        match (self.kept, next.kept) {
            (Some([_, a, v]), Some([_, b, w])) if (w - v).abs() < 0.5 => toward(a, b).abs(),
            (None, None) => 0.0,
            (Some([_, _, w]), None) | (None, Some([_, _, w])) if w < 0.5 => 0.0,
            _ => std::f64::consts::PI,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::view::tests::front;
    use super::*;

    /// Where the elbow of an arm is from its shoulder, how its hand is turned
    /// (degrees), and where its palm is.
    type Seen = (P, f64, P);

    /// Its far arm at `t`, as it is drawn or as it is by itself at that moment.
    fn arm(r: &Rig, t: f64, drawn: bool) -> Seen {
        let numbers = r.at(t);
        let how = How {
            reach: true,
            ..Default::default()
        };
        let placed = (!drawn).then(|| r.solve(t, true, how, &mut Default::default()));
        let of = |id: &str| {
            let k = r.bone(id).unwrap();
            match &placed {
                Some(placed) => (placed[k].at, placed[k].turn.to_degrees(), placed[k].scale[1]),
                None => {
                    let b = &numbers[ROOT + PER_BONE * k..][..PER_BONE];
                    ([b[0], b[1]], b[2], b[4])
                }
            }
        };
        let (shoulder, elbow, (wrist, turn, long)) = (of("arm_r").0, of("fore_r").0, of("hand_r"));
        let palm = turned([0.0, 8.0 * long], turn.to_radians());
        (sub(elbow, shoulder), turn, add(wrist, palm))
    }

    /// How far a hand turned (degrees).
    fn between(a: f64, b: f64) -> f64 {
        toward(a.to_radians(), b.to_radians()).abs().to_degrees()
    }

    /// Ways of a hand up before its chest and its shoulder, and from one side of it to
    /// the other.
    const WAYS: [[P; 2]; 4] = [
        [[540.0, 760.0], [512.0, 640.0]],
        [[520.0, 740.0], [524.0, 610.0]],
        [[560.0, 640.0], [490.0, 680.0]],
        [[500.0, 620.0], [545.0, 720.0]],
    ];

    #[test]
    fn an_arm_seen_from_the_front_doesnt_leap() {
        let (mut turned_over, mut leapt, mut calm) = (0, 0, 0);
        for ([[x, y], [u, v]], turn) in WAYS.iter().flat_map(|w| (-6..6).map(move |k| (*w, 30 * k))) {
            let r = front(
                &format!(
                    r#""reach_arm_r":{{"keys":[[0.8,[{x},{y}]],[1.6,[{u},{v}]]]}},"reach_at_hand_r":[21,-87],"level_arm_r":[{turn},1],"lean":0"#
                ),
                "",
            );
            // How far its hand turns at most from one picture to the next, and how far
            // its elbow goes (of its upper arm).
            let goes = |drawn: bool| {
                let all: Vec<_> = (0..150).map(|k| arm(&r, f64::from(k) / 60.0, drawn)).collect();
                let most = |of: &dyn Fn(&[Seen]) -> f64| all.windows(2).map(of).fold(0.0, f64::max);
                let hand = most(&|two| between(two[0].1, two[1].1));
                (hand, most(&|two| length(sub(two[1].0, two[0].0)) / 27.0), all)
            };
            let (was, is) = (goes(false), goes(true));
            assert!(is.0 < 40.0 && is.1 < 0.35, "{x},{y} {turn}: {} {}", is.0, is.1);
            // Its palm is where it is told all the same.
            for (a, b) in was.2.iter().zip(&is.2) {
                assert!(length(sub(a.2, b.2)) < 0.1, "{x},{y} {turn}: {a:?} {b:?}");
            }
            turned_over += usize::from(was.0 > 90.0);
            leapt += usize::from(was.1 > 0.45);
            // And one that doesn't leap is as it is by itself, to the last bit.
            if was.0 < 14.0 && was.1 < LEAPS.0 {
                calm += 1;
                for t in (0..75).map(|k| f64::from(k) / 31.0) {
                    assert_eq!(arm(&r, t, false), arm(&r, t, true), "{x},{y} {turn} at {t}");
                }
            }
        }
        // (By themselves there are some of each.)
        assert!(
            turned_over >= 6 && leapt >= 4 && calm >= 5,
            "{turned_over} {leapt} {calm}"
        );
    }

    #[test]
    fn a_hand_doesnt_jump_as_it_is_there_and_its_forearm_points_toward_us() {
        // (Its arm swings meanwhile, and what brings it has only part of its hand.)
        for (x, y) in (0..10).flat_map(|x| (0..14).map(move |y| (485 + 6 * x, 640 + 8 * y))) {
            for swings in [-180, -120, -60, 60, 120] {
                let r = front(
                    &format!(r#""turn_arm_r":{{"keys":[[1,0],[1.6,{swings}]]}},"lean":0"#),
                    &format!(r#"{{"do":"pick_up","to":[{x},{y}],"at":1.6,"arm":"far"}}"#),
                );
                let of = |t: f64| arm(&r, t, false).1;
                let by = between(of(1.6 - 1e-4), of(1.6 + 1e-4));
                assert!(by < 1.0, "{x},{y} {swings}: {by}");
            }
        }
    }
    #[test]
    fn a_wrist_goes_on_past_half_round() {
        for seen in (0..=20).map(|k| f64::from(k) / 20.0) {
            for off in (-900..900).map(|k| f64::from(k) / 100.0) {
                let (was, is) = (wrist(off, seen), wrist(off + 0.01, seen));
                assert!((is - was).abs() < 0.03, "{off} {seen}: {was} {is}");
            }
        }
    }

    #[test]
    fn a_hand_told_where_to_be_is_as_its_wrist_lets_it() {
        // An elbow at the middle, a forearm of 35 px, and a palm 8 px from its wrist.
        let fore = |at: P| (angle(at) - std::f64::consts::FRAC_PI_2, (length(at) / 35.0).min(1.0));
        for (x, y) in (-14..=14).flat_map(|x| (-14..=14).map(move |y| (3 * x, 3 * y))) {
            let to = [f64::from(x), f64::from(y)];
            for turn in (-18..18).map(|k| (f64::from(10 * k) + 0.5).to_radians()) {
                let (is, _) = Rig::wrist_to(to, fore, [0.0, 8.0], turn);
                let (fore, seen) = fore(sub(to, turned([0.0, 8.0], is)));
                // (Told to be about the other way round, it is that either way.)
                let lets = [-1.0, 0.0, 1.0].map(|k| {
                    let told = toward(fore, turn) + k * std::f64::consts::TAU;
                    toward(is, fore + wrist(told, seen)).abs()
                });
                let off = lets.into_iter().fold(f64::INFINITY, f64::min);
                assert!(off < 0.01, "{to:?} {turn}: {is} is {off} off");
            }
        }
    }
}
