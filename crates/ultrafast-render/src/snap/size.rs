//! How large parts are seen. A part with a setting `scaled_by` is told how much
//! what is over it scales it: cameras, transforms, the figure or the place it
//! is given to. So it can be drawn another way where it is large: a face has
//! dots for eyes across a street, and eyes when it fills the picture.
//!
//! The film is laid out once with nothing in its parts ([`around`]) to find
//! what is over those that ask ([`Sizes`]). From then on it is as if the film
//! said so: what is the same at every size a part has in it doesn't change,
//! and what never shows at any of them costs nothing.

use super::places::{self, Laid, Scene, Shows, Step, When, film_time};
use crate::looks::clear;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use ultrafast_graph::computed::{Computed, Motion, Shared};
use ultrafast_graph::{Component, Document, Flat, Format, Node, Param, Timing, resolve_chain_at};

/// The setting of a part that is how much larger than it is drawn it is seen,
/// its own settings aside: 1 is as it is drawn in a picture whose shorter side
/// has [`SHORT`] px (it is the same whatever size a film is made at).
pub(super) const SCALED: &str = "scaled_by";
const SHORT: f64 = 1080.0;

/// Whether a node is a part that is to be told: one that doesn't say itself.
fn asks(doc: &Document, n: &Node) -> bool {
    let has = |c: &Component| c.params.contains_key(SCALED);
    doc.components.get(&n.op).is_some_and(has) && !n.params.contains_key(SCALED)
}

/// Whether a part of `doc` has the setting.
pub(crate) fn used_by(doc: &Document) -> bool {
    doc.components.values().any(|c| c.params.contains_key(SCALED))
}

/// `doc` with nothing in its components, but in those that a part that asks is
/// in, and those that show what they are given.
pub(crate) fn around(doc: Document) -> Document {
    let mut scene = Scene::of(doc);
    let mut stay: BTreeSet<String> = BTreeSet::new();
    for g in &scene.graphs {
        let Some((up, n)) = g.of.as_ref().and_then(|(up, at)| Some((*up, scene.node(*up, at)?))) else {
            continue;
        };
        if !n.inputs.is_empty() {
            stay.insert(n.op.clone());
        }
        let mut over = asks(&scene.doc, n).then_some(up);
        while let Some(g) = over.map(|k| &scene.graphs[k]) {
            stay.extend(g.component.clone());
            over = g.of.as_ref().map(|(up, _)| *up);
        }
    }
    for (_, c) in scene
        .doc
        .components
        .iter_mut()
        .filter(|(name, _)| !stay.contains(*name))
    {
        *c = Component {
            nodes: BTreeMap::from([(c.output.clone(), clear())]).into(),
            output: std::mem::take(&mut c.output),
            params: std::mem::take(&mut c.params),
            ..Default::default()
        };
    }
    scene.doc
}

/// One way a part is seen.
#[derive(PartialEq)]
struct View {
    /// The transforms over it that may scale it otherwise at another time: how
    /// much, and their clocks.
    by: Vec<(Param, Vec<Timing>)>,
    /// How much more it covers by all the others.
    still: f64,
    shows: Shows,
}

/// How much more what is scaled by `v` covers.
fn covers(v: Option<Vec<f64>>) -> f64 {
    match v.as_deref() {
        Some([x, y, ..]) => (x * y).abs(),
        Some([x]) => x * x,
        _ => 1.0,
    }
}

impl View {
    fn of(laid: &Laid, id: &str, way: usize) -> View {
        let mut view = View {
            by: Vec::new(),
            still: 1.0,
            shows: laid.shows(&[(id, way)]),
        };
        for step in laid.steps_over(id, way, 0) {
            let Step::Moved { node, chain, .. } = step else {
                continue;
            };
            let Some(p) = node.params.get("scale") else { continue };
            // (Outside its window a transform passes its source on.)
            match p.is_animated() || chain.iter().any(Timing::has_window) {
                true => view.by.push((p.clone(), chain)),
                false => view.still *= covers(p.eval(0.0)),
            }
        }
        view
    }

    fn scales(&self, when: When) -> f64 {
        let of = |(p, chain): &(Param, Vec<Timing>)| {
            let t = resolve_chain_at(chain, when.t, when.frame);
            t.map_or(1.0, |t| covers(p.eval(t)))
        };
        self.by.iter().map(of).fold(self.still, |all, s| all * s).sqrt()
    }
}

/// How large a part is seen.
struct Size {
    fmt: Format,
    /// As it is itself, by each camera that shows it: not its shadow, nor its
    /// image in a mirror.
    views: Vec<View>,
    /// The sizes it has in the frames it may be seen in, the smallest first:
    /// of those that are nearly the same, one.
    ever: Vec<f64>,
}

/// The smallest first, and of those that are nearly the same one: many a part
/// is there for long before it comes, 0 large.
pub(super) fn apart(mut sizes: Vec<f64>) -> Vec<f64> {
    sizes.sort_by(f64::total_cmp);
    let most = sizes.last().copied();
    sizes.dedup_by(|a, b| *a <= *b * 1.01);
    sizes.extend(most.filter(|most| sizes.last() != Some(most)));
    sizes
}

impl Size {
    fn of(fmt: Format, views: Vec<View>) -> Size {
        let ever = Vec::new();
        let mut size = Size { fmt, views, ever };
        if let [View { by, .. }] = size.views.as_slice()
            && by.is_empty()
        {
            size.ever = vec![size.at(When::at(0.0))];
            return size;
        }
        let open = |when: &When| size.views.iter().any(|v| v.shows.open(*when));
        let frames = (0..fmt.frame_count()).map(|f| When::at(fmt.time_of(f)));
        size.ever = apart(frames.filter(open).map(|when| size.at(when)).collect());
        size
    }

    /// By the way it is seen largest at a moment. (One that begins to show
    /// counts as much as it does.)
    fn at(&self, when: When) -> f64 {
        let by = match self.views.as_slice() {
            [view] => view.scales(when),
            views => {
                let much: Vec<f64> = views.iter().map(|v| v.shows.much(when)).collect();
                let most = much.iter().copied().fold(0.0, f64::max);
                let share = |much: f64| if most > 0.0 { much / most } else { 1.0 };
                let all = views.iter().zip(much);
                all.map(|(v, much)| v.scales(when) * share(much)).fold(0.0, f64::max)
            }
        };
        by * SHORT / f64::from(self.fmt.width.min(self.fmt.height).max(1))
    }
}

/// The setting of a part, for what reads it on a clock.
#[derive(Clone)]
struct Told {
    size: Arc<Size>,
    chain: Vec<Timing>,
    /// How far ahead of that clock it is read, seconds.
    ahead: f64,
}

impl Motion for Told {
    fn at(&self, t: f64) -> Vec<f64> {
        let when = When::of(film_time(&self.chain, t - self.ahead), self.size.fmt.fps.max(1e-6));
        vec![self.size.at(when)]
    }

    /// (Copies that are ahead in what they do are seen when all is.)
    fn ahead(&self, _of: &str, by: f64) -> Option<Arc<Shared>> {
        let ahead = self.ahead + by;
        Some(Shared::new(Told { ahead, ..self.clone() }))
    }
}

/// Every size of a part in turn: the first at 0 s, the next at 1 s.
struct Each(Arc<Size>);

impl Motion for Each {
    fn at(&self, k: f64) -> Vec<f64> {
        vec![self.0.ever[k as usize]]
    }
}

/// How large each part is seen that asks, by its component: every one has a
/// copy of its own.
#[derive(Default)]
pub(crate) struct Sizes(BTreeMap<String, Arc<Size>>);

impl Sizes {
    /// Those of a film laid out ([`around`]).
    pub fn of(doc: Document, flat: &Flat) -> Sizes {
        let scene = Scene::of(doc);
        let laid = Laid::of(&scene, flat, HashSet::new());
        let mut all: BTreeMap<String, Arc<Size>> = BTreeMap::new();
        let mut known: Vec<Arc<Size>> = Vec::new();
        for g in &scene.graphs {
            let (Some((up, at)), Some(own)) = (&g.of, &g.component) else {
                continue;
            };
            if !scene.node(*up, at).is_some_and(|n| asks(&scene.doc, n)) {
                continue;
            }
            let id = scene.laid(*up, at);
            let mut ways: Vec<usize> = Vec::new();
            for way in laid.itself_first(&id) {
                if !ways.iter().any(|first| laid.images(&id, *first, way)) {
                    ways.push(way);
                }
            }
            if ways.is_empty() {
                continue;
            }
            // (Who stands beside another is seen as that one is.)
            let views: Vec<View> = ways.into_iter().map(|way| View::of(&laid, &id, way)).collect();
            let size = known.iter().find(|s| s.views == views).cloned().unwrap_or_else(|| {
                known.push(Arc::new(Size::of(scene.doc.format, views)));
                known[known.len() - 1].clone()
            });
            all.insert(own.clone(), size);
        }
        Sizes(all)
    }

    /// Tells the nodes of the part `own` how large it is seen, whose other
    /// settings are `values` and whose clock is `chain`. Whether it asked.
    pub fn tell(&self, own: &str, c: &mut Component, values: &BTreeMap<String, Param>, chain: &[Timing]) -> bool {
        let Some(size) = self.0.get(own) else { return false };
        let alone = |of| Param::Computed(Computed { of, from: 0, len: 1 });
        let each = alone(Shared::new(Each(size.clone())));
        // (What is on one clock is told once.)
        let mut clocks: Vec<(Option<Timing>, Arc<Shared>)> = Vec::new();
        for n in c.nodes.values_mut() {
            let clock = n.timing.map(places::clock);
            let mut told = || match size.ever.as_slice() {
                [one] => Param::Number(*one),
                _ => {
                    let known = clocks.iter().find(|(t, _)| *t == clock).map(|(_, of)| of.clone());
                    let of = known.unwrap_or_else(|| {
                        let of = Shared::new(Told {
                            size: size.clone(),
                            chain: chain.iter().copied().chain(clock).collect(),
                            ahead: 0.0,
                        });
                        clocks.push((clock, of.clone()));
                        of
                    });
                    alone(of)
                }
            };
            let params = n.params.values_mut();
            let params = params.chain(n.items.iter_mut().flat_map(|i| i.params.values_mut()));
            for p in params.filter(|p| p.settings().contains(&SCALED)) {
                let Ok(own) = p.with_some(values) else { continue };
                let with = |v: Param| own.with_some(&[(SCALED.to_string(), v)].into()).ok();
                // (One that is the same at all of them is that.)
                let most = size.ever.last().and_then(|v| with(Param::Number(*v)));
                let same = most.filter(|v| !v.is_animated()).filter(|most| {
                    let is = most.eval(0.0);
                    with(each.clone()).is_some_and(|p| (0..size.ever.len()).all(|k| p.eval(k as f64) == is))
                });
                if let Some(v) = same.or_else(|| with(told())) {
                    *p = v;
                }
            }
        }
        true
    }
}
