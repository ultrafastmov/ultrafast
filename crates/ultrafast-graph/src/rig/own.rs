//! Hands that are at a part of their own figure in a pose: a chin on a fist, a
//! finger on the lips. As that is turned or moved by anything else (it nods, it
//! looks up), they go along with it.

use super::{P, Placed, Rig, Wrong, add, angle, length, sub, toward, turned, wrong};

/// Say, in a pose, which bone its near and its far hand are at.
pub(super) const HANDS_ON: [&str; 2] = ["near_on", "far_on"];

/// How much further the bones of an arm are turned for its hand to go along:
/// the upper one, the lower one, the hand; each from the bone it is on.
pub(super) type Along = [f64; 3];

impl Rig {
    /// Puts the bones of arms after all others where a pose has a hand at one of
    /// those: it goes by where that is. What is wrong with those poses (`names`).
    pub(super) fn puts_arms_last(&mut self, names: &[&str]) -> Vec<Wrong> {
        let on_arm: Vec<bool> = (0..self.bones.len()).map(|b| self.arm_with(b).is_some()).collect();
        let mut bad = Vec::new();
        for (p, name) in self.poses.iter_mut().zip(names) {
            for (on, k) in p.hands_on.iter_mut().zip(HANDS_ON) {
                if let Some(b) = on.take_if(|b| on_arm[*b]) {
                    let why = format!(
                        "`{k}`: `{}` is on an arm: a hand goes along with a head, or a body",
                        self.bones[b].id
                    );
                    bad.push(wrong(*name, why, false));
                }
            }
        }
        self.on_itself = std::array::from_fn(|side| self.poses.iter().any(|p| p.hands_on[side].is_some()));
        if self.on_itself.contains(&true) {
            self.order.sort_by_key(|b| on_arm[*b]);
        }
        bad
    }

    /// The bones the hand of an arm (0 near, 1 far) is at at `t`, and how much.
    fn hand_on(&self, side: usize, t: f64) -> Vec<(usize, f64)> {
        if !self.on_itself[side] {
            return Vec::new();
        }
        let of = |(k, w): &(usize, f64)| Some((self.poses[*k].hands_on[side]?, w.clamp(0.0, 1.0)));
        self.weights(t).iter().filter_map(of).collect()
    }

    /// Those bones too, and all that hold them, where `only` has such an arm.
    pub(super) fn with_what_its_hands_are_on(&self, only: &mut [bool], t: f64) {
        for (side, arm) in self.parts.arms.iter().enumerate() {
            if arm.is_none_or(|a| !only[a]) {
                continue;
            }
            for (b, _) in self.hand_on(side, t) {
                let with = self.with_what_holds(b);
                only.iter_mut().zip(with).for_each(|(o, w)| *o |= w);
            }
        }
    }

    /// How a hand goes along with what it is at in the poses that have it there:
    /// as far as that is elsewhere, and turned otherwise, than those poses alone
    /// have it. `out`: the bones that are placed so far; `is`: its shoulder, its
    /// elbow and its wrist, as it is posed.
    pub(super) fn goes_with(
        &self,
        side: usize,
        t: f64,
        out: &[Placed],
        only: Option<&[bool]>,
        is: [P; 3],
    ) -> Option<Along> {
        let [shoulder, elbow, wrist] = is;
        let (mut by, mut turns) = ([0.0; 2], 0.0);
        for (b, w) in self.hand_on(side, t) {
            let (at, turn) = self.as_posed(side, b, t, out).filter(|_| only.is_none_or(|o| o[b]))?;
            let more = toward(turn, out[b].turn);
            let there = add(out[b].at, turned(sub(wrist, at), more));
            by = add(by, sub(there, wrist).map(|v| v * w));
            turns += more * w;
        }
        if length(by) < 1e-6 && turns.abs() < 1e-9 {
            return None;
        }
        // Its elbow stays on the side it is on.
        let (upper, lower, was) = (sub(elbow, shoulder), sub(wrist, elbow), sub(wrist, shoulder));
        let (a, b) = (length(upper), length(lower));
        let to = add(was, by);
        let on = if was[0] * upper[1] < was[1] * upper[0] {
            -1.0
        } else {
            1.0
        };
        let (near, long) = ((a - b).abs() + 1e-6, 0.9999 * (a + b));
        let far = length(to).clamp(near, long.max(near));
        let bend = (a * a + far * far - b * b) / (2.0 * a * far).max(1e-9);
        let top = toward(angle(upper), angle(to) + on * bend.clamp(-1.0, 1.0).acos());
        let ends = turned([far, 0.0], angle(to));
        let low = toward(angle(lower), angle(sub(ends, turned(upper, top))));
        Some([top, low - top, turns - low])
    }

    /// Where bone `b` would be, and how turned, if only the poses that have a hand
    /// at it had it, and what holds the arm of that as well is where it is.
    fn as_posed(&self, side: usize, b: usize, t: f64, out: &[Placed]) -> Option<(P, f64)> {
        let holds_arm = self.with_what_holds(self.parts.arms[side]?);
        let mut chain = Vec::new();
        let mut from = b;
        while !holds_arm[from] {
            chain.push(from);
            from = self.bones[from].parent?;
        }
        let weights = self.weights(t);
        let (mut at, mut turn) = (out[from].at, out[from].turn);
        for &b in chain.iter().rev() {
            let bone = &self.bones[b];
            let ([x, y], scale) = (sub(bone.pivot, self.bones[from].pivot), out[from].scale);
            at = add(at, turned([x * scale[0], y * scale[1]], turn));
            let own = |(k, w): &(usize, f64)| {
                let p = Some(&self.poses[*k]).filter(|p| p.hands_on[side].is_some())?;
                let (_, a) = p.angles.iter().find(|(on, _)| *on == b)?;
                Some(w * a.eval(t)?.first()?)
            };
            let own: f64 = weights.iter().filter_map(own).sum();
            turn = turn * (1.0 - bone.hang) + own.to_radians();
            from = b;
        }
        Some((at, turn))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{close, person, spot};
    use super::super::{PER_BONE, ROOT};
    use super::*;
    use crate::computed::Motion;
    use crate::{Item, Node};

    /// A person who can think, its hand at its face, and nod.
    fn thinker(params: &str, on: &str) -> Node {
        let mut n = person(params);
        for i in [
            format!(r#"{{"pose":"think","head":6,"arm":-50,"fore":-105{on}}}"#),
            r#"{"pose":"nod","head":14}"#.to_string(),
        ] {
            n.items.push(serde_json::from_str::<Item>(&i).unwrap());
        }
        n
    }

    fn rig(params: &str, on: &str) -> Rig {
        let (rig, bad) = Rig::of(&thinker(params, on));
        assert!(bad.is_empty(), "{bad:?}");
        rig.unwrap()
    }

    const AT_ITS_HEAD: &str = r#","near_on":"head""#;

    #[test]
    fn a_hand_at_its_face_goes_along_with_that() {
        // (Where its hand is at its head, as drawn: the same however that goes.)
        let on_head = |r: &Rig, t: f64| {
            let (hand, a, b) = (
                spot(r, "fore", [0.0, -90.0], t),
                spot(r, "head", [0.0, -160.0], t),
                spot(r, "head", [0.0, -170.0], t),
            );
            let (up, d) = (sub(b, a), sub(hand, a));
            [
                (d[0] * up[0] + d[1] * up[1]) / length(up),
                (d[0] * up[1] - d[1] * up[0]) / length(up),
            ]
        };
        let still = rig(r#""pose_think":1"#, AT_ITS_HEAD);
        let there = on_head(&still, 0.0);
        for more in [
            r#""turn_head":15"#,
            r#""turn_head":-20"#,
            r#""pose_nod":1"#,
            r#""pose_nod":0.5,"turn_torso":12"#,
            r#""look":[200,-300]"#,
            r#""look":[200,0]"#,
            r#""move_head":[4,-3]"#,
            r#""reach_arm":[60,-140],"reach_mix_arm":0,"turn_head":12"#,
        ] {
            let params = format!(r#""pose_think":1,{more}"#);
            close(on_head(&rig(&params, AT_ITS_HEAD), 0.0), there, 1e-6);
            assert!(length(sub(on_head(&rig(&params, ""), 0.0), there)) > 1.0, "{more}");
        }
        // What nothing else moves is as its pose has it, and what isn't at its
        // face stays where it is.
        assert_eq!(still.at(0.0), rig(r#""pose_think":1"#, "").at(0.0));
        let nods = r#""pose_nod":1,"turn_arm":-20"#;
        assert_eq!(rig(nods, AT_ITS_HEAD).at(0.0), rig(nods, "").at(0.0));
        // Half in its pose, it goes half as far.
        let far = |w: f64, on: &str| {
            let r = rig(&format!(r#""pose_think":{w},"turn_head":15"#), on);
            spot(&r, "fore", [0.0, -90.0], 0.0)
        };
        let goes = |w: f64| length(sub(far(w, AT_ITS_HEAD), far(w, "")));
        assert!(goes(0.5) > 0.2 * goes(1.0) && goes(0.5) < goes(1.0) && goes(0.01) < 0.02 * goes(1.0) + 0.02);
        // What it reaches for has it, whatever its head does.
        let reaches = rig(
            r#""pose_think":1,"turn_head":15,"reach_arm":[30,-190],"lean":0"#,
            AT_ITS_HEAD,
        );
        close(spot(&reaches, "fore", [0.0, -90.0], 0.0), [30.0, -190.0], 0.5);
    }

    #[test]
    fn such_a_hand_is_found_alone_and_its_elbow_stays_on_its_side() {
        let r = rig(
            r#""pose_think":1,"look":{"keys":[[0,[200,-160]],[1,[60,20]]]}"#,
            AT_ITS_HEAD,
        );
        let arm = r.bones().position(|b| b.0 == "fore").unwrap();
        let mut last: Option<f64> = None;
        for k in 0..=50 {
            let t = k as f64 / 50.0;
            let all = r.at(t);
            let b = &all[ROOT + PER_BONE * arm..][..PER_BONE];
            let one = r.bone_at(arm, t);
            let turn = one[1].atan2(one[0]).to_degrees();
            assert!(
                (turn - b[2]).rem_euclid(360.0).min((b[2] - turn).rem_euclid(360.0)) < 1e-6,
                "{t}: {turn} {}",
                b[2]
            );
            let is = b[2];
            assert!(last.is_none_or(|was| (is - was).abs() < 3.0), "{t}: {last:?} {is}");
            last = Some(is);
        }
    }

    #[test]
    fn a_hand_is_at_no_arm_and_at_no_bone_that_isnt_there() {
        for (on, why) in [
            (r#","near_on":"haed""#, "no bone `haed` (did you mean `head`?)"),
            (r#","near_on":"fore""#, "`fore` is on an arm"),
        ] {
            let (r, bad) = Rig::of(&thinker(r#""pose_think":1,"turn_head":10"#, on));
            let said = bad.iter().any(|b| !b.error && b.at == "think" && b.why.contains(why));
            assert!(r.is_some() && said, "{bad:?}");
        }
    }
}
