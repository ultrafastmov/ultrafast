//! Where the transforms of a plan put things. Each is asked many times a frame, by
//! every layer it is over: for where that is read, and for where it is drawn.

use crate::plan::Plan;
use crate::{At, local_time, ops};
use ultrafast_graph::Document;

/// Not one of those that were asked.
const NONE: u32 = u32::MAX;

#[derive(Default)]
pub(crate) struct Moves {
    /// The document and plan they are of.
    of: Option<(u64, u64, u64)>,
    /// Which of `all` each plan node is.
    place: Vec<u32>,
    all: Vec<Move>,
}

struct Move {
    by: ops::Transform<'static>,
    /// What it did last, and when (the bits of its own time).
    last: (u64, ops::Affine),
}

impl Moves {
    /// What plan node `i`, a transform, does at its own time `t`.
    pub fn at(&mut self, plan: &Plan, doc: &Document, i: usize, t: f64) -> ops::Affine {
        let of = Some((doc.instance, doc.revision, plan.signature));
        if self.of != of || self.place.len() != plan.nodes.len() {
            self.of = of;
            self.all.clear();
            self.place.clear();
            self.place.resize(plan.nodes.len(), NONE);
        }
        if self.place[i] == NONE {
            self.place[i] = self.all.len() as u32;
            let by = ops::Transform::of(&doc.nodes[&plan.nodes[i].id], &doc.format).owned();
            let last = (t.to_bits(), by.at(t));
            self.all.push(Move { by, last });
        }
        let m = &mut self.all[self.place[i] as usize];
        if m.last.0 != t.to_bits() {
            m.last = (t.to_bits(), m.by.at(t));
        }
        m.last.1
    }

    /// What `transforms` do together at `t`, as [`crate::absorbed`] says.
    pub fn absorbed(&mut self, plan: &Plan, doc: &Document, transforms: &[usize], t: At) -> ops::Affine {
        transforms
            .iter()
            .fold(ops::Affine::IDENTITY, |acc, &i| match local_time(&plan.nodes[i], t) {
                (lt, true) => self.at(plan, doc, i, lt).mul(acc),
                (_, false) => acc,
            })
    }
}
