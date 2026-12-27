//! Where each group's output is read this frame, so a vector layer is
//! rasterized only as far past the frame as something can see.
//!
//! Fused groups draw the frame, so whatever they read is seen at the frame's
//! pixels, moved by the warps they evaluate inline; but one that a camera
//! reads elsewhere is drawn there (see [`Reach::regions`]). A blur
//! sees as far past what it is asked for as its kernel reaches, a
//! transition as far as its kind moves the shots (and only while it runs),
//! a camera (`transform`) over the area it maps into the frame. A shader
//! that reads layers may look anywhere around where it is itself drawn,
//! which a camera over it can put far from the frame. Anything else that
//! samples freely (3D materials, particle sprites, simulations, other
//! warps) may look anywhere around the frame.
//!
//! How much its readers enlarge a layer is found the same way: a vector
//! layer that several of them share is drawn for the one that shows it
//! biggest (see [`Reach::zoom`]).

use crate::canvas::Canvas;
use crate::carry::{self, Carried};
use crate::moves::Moves;
use crate::plan::{Group, GroupKind, Plan, TexSource};
use crate::{At, Spread, canvas, local_time, transitions};
use std::sync::Arc;
use ultrafast_graph::{Document, Format, Node};
use ultrafast_ops::ops::{self, Form, Rect};

/// What is read of a picture (frame px).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Need {
    /// Read inside this rect.
    exact: Option<Rect>,
    /// What is drawn over this rect reads it, and may look anywhere around.
    around: Option<Rect>,
}

fn union(a: Option<Rect>, b: Option<Rect>) -> Option<Rect> {
    match (a, b) {
        (Some(a), Some(b)) => Some([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]),
        (a, b) => a.or(b),
    }
}

impl Need {
    /// Nothing reads it now.
    const UNREAD: Need = Need {
        exact: None,
        around: None,
    };

    fn exact(r: Rect) -> Need {
        Need {
            exact: Some(r),
            around: None,
        }
    }

    fn around(r: Rect) -> Need {
        Need {
            exact: None,
            around: Some(r),
        }
    }

    fn join(&mut self, o: Need) {
        *self = Need {
            exact: union(self.exact, o.exact),
            around: union(self.around, o.around),
        };
    }

    /// Everywhere it is read, as far as is known.
    fn all(self) -> Option<Rect> {
        union(self.exact, self.around)
    }

    /// What `f` reads of something for each rect of it that is read.
    fn each(self, f: impl Fn(Rect) -> Need) -> Need {
        let mut out = self.exact.map_or(Need::UNREAD, &f);
        out.join(Need {
            exact: None,
            around: self.around.and_then(|r| f(r).all()),
        });
        out
    }

    /// The rect a layer is drawn over, where it holds anything: `None` when
    /// it may be read anywhere around the frame. What may be looked at
    /// around other places is drawn `past` px beyond them.
    fn drawn(self, past: [f64; 2], fmt: &Format) -> Option<Rect> {
        let Some(r) = self.around else { return self.exact };
        let (w, h) = (fmt.width as f64, fmt.height as f64);
        let beyond = |r: Rect| r[0] < -w || r[1] < -h || r[2] > 2.0 * w || r[3] > 2.0 * h;
        if in_frame(r, fmt) && !self.exact.is_some_and(beyond) {
            return None;
        }
        union(self.exact, Some(grow(steps(r, fmt), past[0], past[1])))
    }
}

/// The most texels a side of a texture has: what every graphics card this
/// runs on draws into.
pub(crate) const MOST_SIDE: i64 = 16384;
/// The most texels of a picture of its own, however big the frame is: half a
/// gigabyte of them.
const MOST_TEXELS: i64 = 1 << 26;

/// How many texels a vector layer or a blur has at most: three frames each
/// way, in any shape. `frame`: the frame's size in them.
pub(crate) fn nine_frames(frame: [i64; 2]) -> i64 {
    MOST_TEXELS.min(9 * frame[0] * frame[1])
}

/// How many a picture has that is drawn all over, whatever it holds.
fn four_frames(frame: [i64; 2]) -> i64 {
    MOST_TEXELS.min(4 * frame[0] * frame[1])
}

/// Whether a group's texture is only as large as what it holds.
fn as_large_as_it_holds(kind: GroupKind) -> bool {
    matches!(kind, GroupKind::Raster | GroupKind::Canvas | GroupKind::Blur)
}

/// How many a group's has at most.
pub(crate) fn most(kind: GroupKind, frame: [i64; 2]) -> i64 {
    match as_large_as_it_holds(kind) {
        true => nine_frames(frame),
        false => four_frames(frame),
    }
}

/// The sides of the largest texture for a picture of `size` texels that has no
/// more than `most` of them: all of it, if that is so.
fn sides([w, h]: [i64; 2], frame: [i64; 2], most: i64) -> [i64; 2] {
    // (What a region is rounded out to fits, too.)
    let side = MOST_SIDE - 2 * i64::from(crate::RASTER_BUCKET);
    let (w, h) = (w.min(side), h.min(side));
    if w * h <= most {
        return [w, h];
    }
    // As many frames each way, unless it has fewer in one.
    let k = (most as f64 / (frame[0] as f64 * frame[1] as f64)).sqrt();
    let [kw, kh] = frame.map(|v| ((v as f64 * k) as i64).max(1));
    match (w <= kw, h <= kh) {
        (true, _) => [w, most / w],
        (_, true) => [most / h, h],
        _ => [kw, kh],
    }
}

/// Whether a picture of `size` texels has no more than `most`, and fits a
/// texture.
pub(crate) fn fits(size: [i64; 2], frame: [i64; 2], most: i64) -> bool {
    sides(size, frame, most) == size
}

/// As much of `r` (texels) as [`sides`] says a texture holds: what is nearest
/// to the middle of `to`, which has the frame's shape.
pub(crate) fn held(r: [i64; 4], to: [i64; 4], most: i64) -> [i64; 4] {
    let size = sides([r[2] - r[0], r[3] - r[1]], [to[2] - to[0], to[3] - to[1]], most);
    let [(x0, x1), (y0, y1)] = [0, 1].map(|k| {
        let at = ((to[k] + to[k + 2] - size[k]) / 2).clamp(r[k], r[k + 2] - size[k]);
        (at, at + size[k])
    });
    [x0, y0, x1, y1]
}

/// `r` (frame px) in whole texels of `px` frame px.
fn texels(r: Rect, px: f64) -> [i64; 4] {
    [
        (r[0] / px).floor() as i64,
        (r[1] / px).floor() as i64,
        (r[2] / px).ceil() as i64,
        (r[3] / px).ceil() as i64,
    ]
}

/// The frame's size in texels of `px` frame px.
fn frame_texels(fmt: &Format, px: f64) -> [i64; 2] {
    [fmt.width, fmt.height].map(|v| ((f64::from(v) / px).round() as i64).max(1))
}

/// So far (texels) past where it shows a picture is read that is moved: between
/// its texels.
const BETWEEN: f64 = 3.0;

/// How far past the frame counts as its edge.
fn slack(fmt: &Format) -> f64 {
    2.0 + 0.002 * f64::from(fmt.width.max(fmt.height))
}

/// Reads on the frame's very edge, and what resampling takes there, are of
/// the frame.
fn in_frame(r: Rect, fmt: &Format) -> bool {
    within(r, fmt, slack(fmt))
}

/// How far `n` goes past each of the frame's sides, where that counts as its edge
/// ([`in_frame`]).
fn past_the_edge(n: Need, fmt: &Format) -> Rect {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    match n.all() {
        Some(r) if in_frame(r, fmt) => [-r[0], -r[1], r[2] - w, r[3] - h].map(|v| v.max(0.0)),
        _ => [0.0; 4],
    }
}

/// `r` without so much at each of its sides.
fn without(r: Rect, by: Rect) -> Rect {
    [r[0] + by[0], r[1] + by[1], r[2] - by[2], r[3] - by[3]]
}

/// Whether `r` is in the frame, or no farther out of it than `past`.
fn within(r: Rect, fmt: &Format, past: f64) -> bool {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    r[0] >= -past && r[1] >= -past && r[2] <= w + past && r[3] <= h + past
}

/// `r` out to quarters of a frame: a slow camera over what reads a still
/// layer doesn't have it drawn again each frame.
fn steps(r: Rect, fmt: &Format) -> Rect {
    let (x, y) = (fmt.width as f64 / 4.0, fmt.height as f64 / 4.0);
    [
        (r[0] / x).floor() * x,
        (r[1] / y).floor() * y,
        (r[2] / x).ceil() * x,
        (r[3] / y).ceil() * y,
    ]
}

fn grow(r: Rect, x: f64, y: f64) -> Rect {
    [r[0] - x, r[1] - y, r[2] + x, r[3] + y]
}

fn param(node: &Node, k: &str, t: f64) -> Option<ultrafast_graph::Vals> {
    node.params.get(k).and_then(|p| p.eval_vals(t))
}

fn num(node: &Node, k: &str, t: f64, default: f64) -> f64 {
    param(node, k, t).and_then(|v| v.first().copied()).unwrap_or(default)
}

/// How far past where it is drawn a blur reads what it blurs, for the
/// resampling around a reduced-resolution pass (texels up to 8 view texels
/// wide). `px`: frame px a device texel. (It is drawn as far around where it is
/// read as its taps reach: see [`window`].)
pub(crate) fn source_reach(px: f64) -> f64 {
    4.0 + 32.0 * px.max(1.0)
}

/// The frame, and as far past it as a blur that reaches `pad` px spreads.
fn near(pad: f64, fmt: &Format) -> Rect {
    grow([0.0, 0.0, fmt.width as f64, fmt.height as f64], pad, pad)
}

/// The area of the frame's plane a blur that reaches `pad` px is drawn over
/// when `ask` is read of it, and whether that is all of it: the frame and
/// wherever else it is read, and as far past them as it spreads (its two passes
/// are drawn over the same area, and the second takes from the first that far
/// away). The frame and where it is read elsewhere are drawn together while
/// what is blurred, a picture of kind `of`, can be (see [`source_reach`]); when
/// they are too far apart, only where it is read. What it makes there (it lies
/// in `holds`, as far as that is known) has no more texels, `px` frame px wide,
/// than a vector layer may ([`nine_frames`]): of more, the part nearest to the
/// frame.
pub(crate) fn window(
    ask: Option<Rect>,
    pad: f64,
    of: Option<GroupKind>,
    holds: Option<Rect>,
    fmt: &Format,
    px: f64,
) -> (Rect, bool) {
    let near = near(pad, fmt);
    let Some(r) = ask else { return (near, true) };
    let r = grow(r, pad, pad);
    let both = union(Some(near), Some(r)).expect("two rects");
    if both == near {
        return (near, true);
    }
    let frame = frame_texels(fmt, px);
    let size = |t: [i64; 4]| [t[2] - t[0], t[3] - t[1]];
    let room = source_reach(px);
    let most = of.map_or(four_frames(frame), |of| most(of, frame));
    if fits(size(texels(grow(both, room, room), px)), frame, most) {
        return (both, true);
    }
    let made = match holds {
        Some(of) => [r[0].max(of[0]), r[1].max(of[1]), r[2].min(of[2]), r[3].min(of[3])],
        None => r,
    };
    let (t, most) = (texels(made, px), nine_frames(frame));
    if made[0] >= made[2] || made[1] >= made[3] || fits(size(t), frame, most) {
        return (r, true);
    }
    (held(t, [0, 0, frame[0], frame[1]], most).map(|v| v as f64 * px), false)
}

/// How far past what a warp shows of its source that is drawn: what holds more
/// goes on there, and edges are smoothed over a texel. (Past what counts as the
/// frame's edge.)
fn margin(fmt: &Format, px: f64) -> f64 {
    slack(fmt) + 1.0 + 2.0 * px
}

/// What the warp `node` reads for `at` of a scene drawn in one go, where that is
/// past the frame: a canvas ends where nothing asks for more. (All else either
/// goes on or is cut at the frame, as ever.) None for the others.
fn asks_of_a_scene(node: &Node, name: &str, at: Rect, lt: f64, fmt: &Format, px: f64) -> Option<Need> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let pair = |k: &str, or: [f64; 2]| match param(node, k, lt) {
        Some(v) if v.len() > 1 => [v[0], v[1]],
        _ => or,
    };
    let more = margin(fmt, px);
    Some(match name {
        "corner_pin" => {
            let Some(pin) = ops::pin(node, fmt, lt) else {
                return Some(Need::UNREAD);
            };
            let [[x0, y0], _, [x1, y1], _] = pin.source;
            let (x0, x1, y0, y1) = (x0.min(x1), x0.max(x1), y0.min(y1), y0.max(y1));
            let (w, h) = (x1 - x0, y1 - y0);
            // Half a texel out of each corner. (Toward the horizon that can be
            // any distance.)
            let mut r = [x0, y0, x1, y1];
            for [x, y] in pin.quad {
                for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    let (x, y) = (x + dx * px / 2.0, y + dy * px / 2.0);
                    let row = |k: usize| pin.back[k] * x + pin.back[k + 1] * y + pin.back[k + 2];
                    let far = row(6);
                    if far > 1e-6 {
                        let (u, v) = (row(0) / far, row(3) / far);
                        let (u, v) = (u.clamp(x0 - w, x1 + w), v.clamp(y0 - h, y1 + h));
                        r = [r[0].min(u), r[1].min(v), r[2].max(u), r[3].max(v)];
                    }
                }
            }
            Need::exact(grow(r, more, more))
        }
        // Turns what is in a circle.
        "twirl" => {
            let [x, y] = pair("center", [w / 2.0, h / 2.0]);
            let r = num(node, "radius", lt, w.min(h) / 2.0).abs();
            let all = [x - r, y - r, x + r, y + r];
            let apart = all[0] >= at[2] || all[1] >= at[3] || all[2] <= at[0] || all[3] <= at[1];
            Need::exact(if apart { at } else { ops::union(at, all) })
        }
        "tile" => {
            let ([x, y], [w, h]) = (pair("origin", [0.0; 2]), pair("size", [w, h]));
            Need::exact(grow([x, y, x + w.max(1.0), y + h.max(1.0)], more, more))
        }
        _ => return None,
    })
}

/// What a transform (evaluated over `at`) reads of its input. `back`: what undoes
/// it, if it can be undone.
fn moved_back(at: Rect, back: Option<ops::Affine>) -> Need {
    let Some(inv) = back else {
        // At zero scale nothing is read.
        return Need::UNREAD;
    };
    let pts = [(at[0], at[1]), (at[2], at[1]), (at[0], at[3]), (at[2], at[3])].map(|(x, y)| inv.apply(x, y));
    let mut r = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for (x, y) in pts {
        r = [r[0].min(x), r[1].min(y), r[2].max(x), r[3].max(y)];
    }
    // Taps spread over the pixel's footprint in the source.
    let [a, b, c, d, ..] = inv.0;
    let foot = (a.abs() + c.abs()).max(b.abs() + d.abs());
    let m = 2.0 + 2.0 * foot;
    Need::exact(grow(r, m, m))
}

/// What `node`, any other (evaluated over `at`, at local time `lt`), reads of the
/// input on `port`.
fn asks(node: &Node, form: Form, name: &str, port: usize, at: Rect, lt: f64, fmt: &Format) -> Need {
    match form {
        Form::Map => Need::exact(at),
        // The map is read in place; the source displaced by up to `amount`.
        Form::Displace if port == 1 => Need::exact(at),
        Form::Displace => {
            let a = param(node, "amount", lt).unwrap_or_else(|| ultrafast_graph::Vals::from_slice(&[20.0, 20.0]));
            let ax = a.first().copied().unwrap_or(20.0).abs();
            let ay = a.get(1).copied().unwrap_or(ax).abs();
            Need::exact(grow(at, ax + 2.0, ay + 2.0))
        }
        Form::Custom => match transitions::reads(node, at, fmt) {
            Some(r) => Need::exact(r),
            None => Need::around(at),
        },
        Form::Warp if name == "twirl" => Need::around(at),
        // Moves each point at most its amplitude across its direction.
        Form::Warp if name == "wave" => {
            let a = num(node, "amplitude", lt, 10.0).abs() + 2.0;
            Need::exact(grow(at, a, a))
        }
        _ => Need::around([0.0, 0.0, fmt.width as f64, fmt.height as f64]),
    }
}

/// Where a fused group is drawn when `core` of it is read outside the frame:
/// wherever it is read (`ask`, with what blurs spread into there), up to
/// four frames' area of it, the nearest to the frame. A canvas has a texture
/// only as large as what it holds there (see [`held`]), so it is told all of
/// it. `still`: what of `core` is read of it as it is, not moved from where it
/// was drawn. `px`: frame px per texel. `goes`: it is moved: what is at the
/// frame's edge comes in.
fn elsewhere(kind: GroupKind, ask: Need, core: Need, still: Need, fmt: &Format, px: f64, goes: bool) -> Option<Rect> {
    // (A canvas ends where nothing asks for more; what a kernel evaluates goes on.)
    let edge = if goes || kind == GroupKind::Canvas || core != still {
        0.0
    } else {
        slack(fmt)
    };
    if within(core.all()?, fmt, edge) {
        return None;
    }
    // Only for being moved, or by a hair: the frame cuts it as ever, just so
    // much farther out.
    let ask = match in_frame(still.all()?, fmt) {
        true => {
            let mut all = Need::exact(near(0.0, fmt));
            all.join(core);
            all
        }
        false => ask,
    };
    let r = union(ask.exact, ask.around.map(|r| steps(r, fmt)))?;
    if kind == GroupKind::Canvas {
        // (So far away nothing is whole anyway.)
        let (w, h) = (16.0 * f64::from(fmt.width), 16.0 * f64::from(fmt.height));
        return Some([r[0].max(-w), r[1].max(-h), r[2].min(w), r[3].min(h)]).filter(|r| r[0] < r[2] && r[1] < r[3]);
    }
    let frame = frame_texels(fmt, px);
    let most = four_frames(frame);
    let t = texels(r, px);
    if fits([t[2] - t[0], t[3] - t[1]], frame, most) {
        return Some(r);
    }
    Some(held(t, [0, 0, frame[0], frame[1]], most).map(|v| v as f64 * px))
}

/// What is read of each group at a frame.
#[derive(Clone, Default)]
pub(crate) struct Reach {
    /// The rect (frame px) its output may be read in, or `None` when it may
    /// be read anywhere or is not read.
    pub needs: Vec<Option<Rect>>,
    /// Where a fused group draws instead of the frame: a camera over it, or
    /// a warp, reads it out there. (What a blur spreads in from past the
    /// frame is left out, as ever, unless the blur was pushed under a
    /// camera: then the frame cuts through what it blurs.)
    pub regions: Vec<Option<Rect>>,
    /// Whether what a blur would spread in from past that is left out: nothing
    /// may lie there.
    cuts: Vec<bool>,
    /// The most a vector layer, copies or particles with several readers are
    /// enlarged by one of them (1 for everything else).
    zooms: Vec<f64>,
    /// How many times larger the frame shows each group than it is drawn, by
    /// the transforms after it (0 where it doesn't).
    larger: Vec<f64>,
}

impl Reach {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Where group `g` may be read ([`Reach::needs`]).
    pub fn get(&self, g: usize) -> Option<&Option<Rect>> {
        self.needs.get(g)
    }

    /// Where fused group `g` draws instead of the frame, if it does.
    pub fn region(&self, g: usize) -> Option<Rect> {
        self.regions.get(g).copied().flatten()
    }

    /// Where what group `g` shows ends, if it draws elsewhere than the frame
    /// and something looks farther ([`Reach::regions`]).
    pub fn cut(&self, g: usize) -> Option<Rect> {
        self.region(g).filter(|_| self.cuts[g])
    }

    /// How much bigger than it is drawn group `g`, of a vector layer, copies or
    /// particles, is shown when several readers share it: by the one that shows
    /// it biggest.
    pub fn zoom(&self, g: usize) -> f64 {
        self.zooms.get(g).copied().unwrap_or(1.0)
    }

    /// How many times larger than it is drawn the frame shows group `g`: where
    /// it does so the most.
    pub fn larger(&self, g: usize) -> f64 {
        self.larger.get(g).copied().unwrap_or(1.0)
    }
}

/// What is read of a node, at an instant or at all of them.
#[derive(Debug, Clone, Copy)]
struct Asked {
    /// Everything.
    all: Need,
    /// What is read for itself rather than to be spread by a blur.
    core: Need,
    /// That, but for its being moved from where it was drawn.
    still: Need,
    /// How much what reads it enlarges it.
    zoom: f64,
    /// How much all that is after it enlarges it on the frame.
    larger: f64,
}

impl Asked {
    const NOTHING: Asked = Asked {
        all: Need::UNREAD,
        core: Need::UNREAD,
        still: Need::UNREAD,
        zoom: 0.0,
        larger: 0.0,
    };

    fn join(&mut self, o: &Asked) {
        self.all.join(o.all);
        self.core.join(o.core);
        self.still.join(o.still);
        self.zoom = self.zoom.max(o.zoom);
        self.larger = self.larger.max(o.larger);
    }
}

/// No node, or none that is looked at.
const NONE: u32 = u32::MAX;

/// What a node is, looked up once: a long film's names are long.
#[derive(Clone, Copy)]
struct Is {
    /// It is in the document.
    there: bool,
    /// A transform, and one that undoes what its params say.
    camera: bool,
    undoes: bool,
}

/// Finds where the groups of a plan are read, frame after frame.
#[derive(Default)]
pub(crate) struct Reads {
    /// The document and plan that what is below is of.
    of: Option<(u64, u64, u64)>,
    /// The nodes that are looked at, the last first: those groups come of that
    /// may show, and what is between them and the picture. (A long film has
    /// hundreds of thousands of nodes, and a frame shows a few of them.)
    list: Vec<u32>,
    /// From when to when (the times of frames) it is these.
    holds: (f64, f64),
    /// What there is to know of each of those.
    is: Vec<Is>,
    /// The groups that are vector layers by themselves on a canvas.
    alone: Vec<bool>,
    /// Where each node is among them ([`NONE`]: nowhere).
    place: Vec<u32>,
    /// What is read of each of those at an instant, and at all of them.
    now: Vec<Asked>,
    all: Vec<Asked>,
}

impl Reads {
    /// Finds the nodes to look at for the frame at `t`. A picture that only
    /// canvases show, in layers that are outside their windows then, is drawn
    /// for nothing: what is read of it is asked by nobody, but where it is
    /// made of what shows elsewhere.
    fn find(&mut self, plan: &Plan, doc: &Document, canvases: &[Arc<Canvas>], t: f64) {
        let of = Some((doc.instance, doc.revision, plan.signature));
        if self.of == of && self.place.len() == plan.nodes.len() && self.holds.0 <= t && t < self.holds.1 {
            return;
        }
        let mut holds = (f64::NEG_INFINITY, f64::INFINITY);
        // (A simulation goes on unseen.)
        let mut shows = vec![plan.groups.iter().any(|g| g.kind == GroupKind::Sim); plan.nodes.len()];
        let mut todo: Vec<usize> = plan.nodes.len().checked_sub(1).into_iter().collect();
        while let Some(i) = todo.pop() {
            if std::mem::replace(&mut shows[i], true) {
                continue;
            }
            let canvas = (plan.nodes[i].def.form == Form::Canvas)
                .then(|| canvases.get(canvas::number(plan, doc, i)?))
                .flatten();
            for (k, &s) in plan.links.inputs(i).iter().enumerate() {
                let (from, to) = canvas.map_or((f64::NEG_INFINITY, f64::INFINITY), |c| c.inputs[k].shows);
                for at in [from, to] {
                    match at <= t {
                        true => holds.0 = holds.0.max(at),
                        false => holds.1 = holds.1.min(at),
                    }
                }
                if from <= t && t < to {
                    todo.push(s as usize);
                }
            }
        }
        // (Nodes come after what they read.)
        for i in 0..shows.len() {
            shows[i] &= plan.group_of[i] < plan.groups.len();
            shows[i] |= plan.links.inputs(i).iter().any(|&s| shows[s as usize]);
        }
        self.list.clear();
        self.list
            .extend(plan.open.iter().rev().filter(|&&i| shows[i]).map(|&i| i as u32));
        let is = |&i: &u32| {
            let pn = &plan.nodes[i as usize];
            let node = doc.nodes.get(&pn.id);
            Is {
                there: node.is_some(),
                camera: node.is_some() && pn.def.form == Form::Warp && pn.def.name == "transform",
                undoes: node.is_some_and(ops::undoes),
            }
        };
        self.is.clear();
        self.is.extend(self.list.iter().map(is));
        let own = |g: &Group| doc.nodes.get(&plan.nodes[g.canvas.as_ref()?.node].id);
        self.alone.clear();
        self.alone
            .extend(plan.groups.iter().map(|g| own(g).is_some_and(canvas::alone)));
        self.place.clear();
        self.place.resize(plan.nodes.len(), NONE);
        for (k, &i) in self.list.iter().enumerate() {
            self.place[i as usize] = k as u32;
        }
        (self.of, self.holds) = (of, holds);
    }

    /// `what` of node `i` is read at the instant.
    fn reads(&mut self, i: usize, what: &Asked) {
        if let Some(now) = self.now.get_mut(self.place[i] as usize) {
            now.join(what);
        }
    }

    /// Where each group's output may be read at any of `times` (instants of the
    /// frame at `frame_t`, that itself first). `px`: frame px per device texel.
    /// `carried`: the groups that are not drawn at all of them, but moved.
    /// `canvases`: those of the document, and `moves` its transforms. (Of a group
    /// that can't show then it may say that nothing reads it.)
    #[allow(clippy::too_many_arguments)]
    pub fn needs(
        &mut self,
        plan: &Plan,
        doc: &Document,
        canvases: &[Arc<Canvas>],
        moves: &mut Moves,
        times: &[f64],
        frame_t: f64,
        px: f64,
        carried: &Carried,
    ) -> Reach {
        self.find(plan, doc, canvases, frame_t);
        self.all.clear();
        self.all.resize(self.list.len(), Asked::NOTHING);
        let n = plan.nodes.len();
        let frame: Rect = [0.0, 0.0, doc.format.width as f64, doc.format.height as f64];
        let kind = |i: Option<&usize>| Some(plan.groups.get(plan.group_of[*i?])?.kind);
        let scenes = plan.groups.iter().any(|g| g.kind == GroupKind::Canvas);
        // What is read of those that are moved, where they were drawn, and (`still`)
        // what it would be if they weren't. They are looked at when they are drawn:
        // those that are drawn the most times first, since they may show the
        // others, and at last what is drawn at the frame's own time.
        let mut was = match carried.any() {
            true => vec![Asked::NOTHING; plan.groups.len()],
            false => Vec::new(),
        };
        let mut when: Vec<(f64, usize)> = times[1..].iter().rev().map(|&t| (t, 0)).collect();
        for k in carried.counts() {
            when.extend(carried.times(k).iter().map(|&t| (t, k)));
        }
        when.extend(times.first().map(|&t| (t, 1)));
        for (t, drawn) in when {
            let t = At { t, frame: frame_t };
            self.now.clear();
            self.now.resize(self.list.len(), Asked::NOTHING);
            if let Some(last) = n.checked_sub(1) {
                let whole = Need::exact(frame);
                self.reads(
                    last,
                    &Asked {
                        all: whole,
                        core: whole,
                        still: whole,
                        zoom: 1.0,
                        larger: 1.0,
                    },
                );
            }
            for (g, what) in was.iter().enumerate() {
                if what.all != Need::UNREAD && carried.pieces(g) == drawn {
                    self.reads(plan.groups[g].root, what);
                }
            }
            // (Nodes come after what they read: each is looked at once all that
            // reads it was.)
            for at in 0..self.list.len() {
                let what = self.now[at];
                if what.all == Need::UNREAD {
                    continue;
                }
                self.all[at].join(&what);
                let (ask, core, still) = (what.all, what.core, what.still);
                let (i, is) = (self.list[at] as usize, self.is[at]);
                if !is.there {
                    continue;
                }
                let pn = &plan.nodes[i];
                let node = || &doc.nodes[&pn.id];
                let (lt, on) = local_time(pn, t);
                let spread =
                    (pn.def.form == Form::Blur).then(|| Spread::of(pn, doc, t, num(node(), "radius", lt, 8.0)));
                // Where the node is evaluated: a fused group fills the frame, or
                // where it is read; a blur draws as far past the frame as it
                // spreads.
                let root = plan.group_of.get(i).copied().filter(|&g| g < plan.groups.len());
                let fused = root.is_some_and(|g| plan.groups[g].kind == GroupKind::Fused);
                let stack = root.filter(|&g| matches!(plan.groups[g].kind, GroupKind::Stack | GroupKind::Canvas));
                let (at, at_core, at_still) = match root.map(|g| plan.groups[g].kind) {
                    Some(kind @ (GroupKind::Fused | GroupKind::Stack | GroupKind::Canvas)) => {
                        let goes = root.is_some_and(|g| carried.get(g).is_some());
                        let r = Need::exact(elsewhere(kind, ask, core, still, &doc.format, px, goes).unwrap_or(frame));
                        let at_frame = core != still && still.all().is_some_and(|r| in_frame(r, &doc.format));
                        (r, r, if at_frame { Need::exact(frame) } else { r })
                    }
                    // (Out of its window it shows its source as it is.)
                    Some(GroupKind::Blur) if on => {
                        let reach = spread.expect("blur").reach();
                        let asked = ask.drawn([0.0, 0.0], &doc.format);
                        let of = kind(pn.inputs.first());
                        let r = match window(asked, reach, of, None, &doc.format, px) {
                            // Too much for any other picture; a vector layer is
                            // drawn only as far as it goes.
                            (_, false) if of.is_some_and(as_large_as_it_holds) => {
                                let asked = asked.map(|r| grow(r, reach, reach));
                                union(Some(near(reach, &doc.format)), asked).expect("a rect")
                            }
                            (r, _) => r,
                        };
                        (Need::exact(r), core, still)
                    }
                    _ => (ask, core, still),
                };
                // A fused group that only passes an input through now (a layer
                // out of its window, an `over` with nothing to lay) is that
                // input's texture as it is, past the frame too.
                if fused {
                    let mut cur = i;
                    loop {
                        let c = &plan.nodes[cur];
                        let next = if c.gated && !local_time(c, t).1 {
                            ops::passthrough(c.def, c.inputs.len())
                        } else {
                            (c.def.name == "over" && c.inputs.len() == 2).then_some(1)
                        };
                        let Some(k) = next else { break };
                        cur = c.inputs[k];
                        if plan.group_of[cur] < plan.groups.len() {
                            self.reads(cur, &Asked { zoom: 0.0, ..what });
                            break;
                        }
                    }
                }
                // What a kernel evaluates is drawn at the size the frame has.
                let here = if fused || stack.is_some() { 1.0 } else { what.zoom };
                // A stack or a canvas reads its pictures wherever it is drawn (what
                // else is in it is looked at nowhere), but those it puts on quads:
                // what of them that shows.
                if let Some(g) = stack {
                    // (What such a picture holds goes on past the quad's edges,
                    // the frame's too: they are smoothed over a texel.)
                    let past = margin(&doc.format, px);
                    let own = plan.groups[g]
                        .canvas
                        .as_ref()
                        .filter(|_| !plan.groups[g].textures.is_empty());
                    let own = own.and_then(|c| canvases.get(canvas::number(plan, doc, c.node)?));
                    for (k, tex) in plan.groups[g].textures.iter().enumerate() {
                        let TexSource::Group(from) = tex else { continue };
                        let on_quads = own.and_then(|c| c.inputs.get(k)?.on_quads);
                        let mut want = Asked {
                            all: at,
                            core: at_core,
                            still: at_still,
                            zoom: here,
                            larger: what.larger,
                        };
                        if let Some(r) = on_quads {
                            let all = Need::exact(grow(r, past, past));
                            (want.all, want.core, want.still) = (all, all, all);
                        }
                        if let Some(back) = carried.back(*from, t.t, px) {
                            // (Between its texels, so a little farther.)
                            let of = |r: Rect| Need::exact(grow(carry::moved(&back, r), BETWEEN * px, BETWEEN * px));
                            want.all = want.all.each(of);
                            want.core = want.all;
                            was[*from].join(&want);
                            if carried.pieces(*from) != drawn {
                                continue;
                            }
                            want = was[*from];
                        }
                        self.reads(plan.groups[*from].root, &want);
                    }
                    continue;
                }
                // Outside its window only the input it passes through shows.
                let through = (pn.gated && !on).then(|| ops::passthrough(pn.def, pn.inputs.len()));
                // A move is worked out once for all that depends on it here.
                let moved = (is.camera && through.is_none()).then(|| moves.at(plan, doc, i, lt));
                let back = moved.and_then(|m| m.inverse());
                for (port, &src) in pn.inputs.iter().enumerate() {
                    if let Some(k) = through
                        && k != Some(port)
                    {
                        continue;
                    }
                    let (want, want_core, want_still) = match (through, spread) {
                        (Some(_), _) => (at, at_core, at_still),
                        (None, Some(spread)) => {
                            let past = |n: Need, by: f64| n.each(|r| Need::exact(grow(r, by, by)));
                            let room = source_reach(px);
                            let core = |n: Need| match pn.under.is_empty() {
                                true => n,
                                false => past(n, spread.reach() + room),
                            };
                            // (The frame cuts it, there if what is blurred is
                            // read a hair past its edge, and so much farther out
                            // as that is moved.)
                            let over = past_the_edge(at_still, &doc.format);
                            let cut = |n: Need, by: f64| n.each(|r| Need::exact(without(r, over.map(|v| v + by))));
                            let still = cut(at_still, 0.0);
                            let mut shown = still;
                            if at_core != at_still {
                                shown.join(cut(at_core, BETWEEN * px));
                            }
                            (past(at, room), core(shown), core(still))
                        }
                        (None, None) if is.camera => {
                            let of = |n: Need| n.each(|r| moved_back(r, back));
                            let (want, want_core) = (of(at), of(at_core));
                            let want_still = if at_still == at_core { want_core } else { of(at_still) };
                            (want, want_core, want_still)
                        }
                        (None, None) => {
                            let node = node();
                            let (form, name, fmt) = (pn.def.form, pn.def.name, &doc.format);
                            let of = |n: Need| {
                                n.each(|r| {
                                    (scenes && form == Form::Warp)
                                        .then(|| asks_of_a_scene(node, name, r, lt, fmt, px))
                                        .flatten()
                                        .unwrap_or_else(|| asks(node, form, name, port, r, lt, fmt))
                                })
                            };
                            // A transition's own spread (its streaks, say) is cut
                            // off at the frame.
                            let core = |n: Need| match pn.def.form == Form::Custom && transitions::is_shader(node) {
                                true => n,
                                false => of(n),
                            };
                            let (want, want_core) = (of(at), core(at_core));
                            let want_still = if at_still == at_core { want_core } else { core(at_still) };
                            (want, want_core, want_still)
                        }
                    };
                    let by = match (pn.def.form, moved) {
                        (Form::Warp, Some(m)) => {
                            let (most, least) = m.stretch();
                            if is.undoes { least } else { most }
                        }
                        _ => 1.0,
                    };
                    let shows = match pn.def.form {
                        Form::Map | Form::Displace => here,
                        Form::Warp if matches!(pn.def.name, "wave" | "transform") => here * by,
                        _ => 1.0,
                    };
                    let want = Asked {
                        all: want,
                        core: want_core,
                        still: want_still,
                        zoom: shows,
                        larger: what.larger * by,
                    };
                    self.reads(src, &want);
                }
            }
        }
        let at = |i: usize| self.all.get(self.place[i] as usize).copied().unwrap_or(Asked::NOTHING);
        let mut cuts = vec![false; plan.groups.len()];
        let out = Reach {
            needs: plan
                .groups
                .iter()
                .map(|g| {
                    // (What looks around may look a frame away.)
                    let past = match g.kind {
                        GroupKind::Blur => [0.0, 0.0],
                        _ => [frame[2], frame[3]],
                    };
                    at(g.root).all.drawn(past, &doc.format)
                })
                .collect(),
            regions: plan
                .groups
                .iter()
                .enumerate()
                .map(|(gi, g)| match g.kind {
                    GroupKind::Fused | GroupKind::Stack | GroupKind::Canvas => {
                        let goes = carried.get(gi).is_some();
                        let what = at(g.root);
                        // (A vector layer is there for a blur past the frame, too.)
                        let (core, still) = match self.alone[gi] {
                            true => (what.all, what.all),
                            false => (what.core, what.still),
                        };
                        let ask = what.all;
                        cuts[gi] = ask != core && still.all().is_some_and(|r| in_frame(r, &doc.format));
                        elsewhere(g.kind, ask, core, still, &doc.format, px, goes)
                    }
                    _ => None,
                })
                .collect(),
            zooms: plan
                .groups
                .iter()
                .map(|g| {
                    let any = matches!(g.kind, GroupKind::Raster | GroupKind::Particles);
                    match at(g.root).zoom {
                        z if z > 0.0 && any && plan.readers[g.root] > 1 => z,
                        _ => 1.0,
                    }
                })
                .collect(),
            larger: plan.groups.iter().map(|g| at(g.root).larger).collect(),
            cuts,
        };
        if std::env::var_os("ULTRAFAST_DEBUG_REACH").is_some() {
            for (gi, g) in plan.groups.iter().enumerate() {
                if g.kind == GroupKind::Raster || out.regions[gi].is_some() {
                    eprintln!(
                        "t={:.3} g{gi} {:?} {}: {:?}{}",
                        times[0],
                        g.kind,
                        plan.nodes[g.root].id,
                        at(g.root).all,
                        if out.regions[gi].is_some() { " drawn there" } else { "" }
                    );
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TALL: [i64; 4] = [0, 0, 2160, 3840];

    /// What a texture holds is held whole, wherever it is; of more, the part
    /// around the frame.
    #[test]
    fn what_is_too_much_is_cut_around_the_frame() {
        let most = nine_frames([2160, 3840]);
        for whole in [
            // Three frames of a 4K short, one above and one below it.
            [0, -3840, 2160, 7680],
            // Far from the frame.
            [40_000, 9000, 42_000, 21_000],
            [-300, 0, -290, 16_000],
        ] {
            assert_eq!(held(whole, TALL, most), whole);
        }
        // Longer than a texture's side: as much above the frame as below it.
        let [x0, y0, x1, y1] = held([100, -50_000, 200, 50_000], TALL, most);
        assert_eq!((x0, x1), (100, 200));
        assert!(y1 - y0 <= MOST_SIDE - 128 && y1 - y0 > 16_000, "{y0} {y1}");
        assert!((y0 + y1 - 3840).abs() <= 1, "{y0} {y1}");
        // Only below it: from its top.
        let [_, y0, _, y1] = held([100, 1000, 200, 50_000], TALL, most);
        assert_eq!((y0, y1 - y0), (1000, MOST_SIDE - 128));
        // Too much both ways: as many frames each way.
        let r = held([-90_000, -90_000, 90_000, 90_000], TALL, most);
        let (w, h) = (r[2] - r[0], r[3] - r[1]);
        assert!(w * h <= most && w * h > most * 9 / 10, "{r:?}");
        assert!((w * 16 - h * 9).abs() < 32, "{r:?}");
        // Wide, but no taller than that: all of its height.
        let r = held([-90_000, 100, 90_000, 5100], TALL, most);
        assert_eq!((r[1], r[3]), (100, 5100));
        assert!((r[2] - r[0]) * 5000 <= most && r[2] - r[0] > 13_000, "{r:?}");
    }

    /// A blur is drawn over the frame and where it is read while both fit a
    /// texture, then only where it is read; and as far around as it spreads.
    #[test]
    fn a_blur_is_drawn_where_it_is_read() {
        let doc = r#"{"version": 1, "output": "a", "nodes": {"a": {"op": "solid"}},
            "format": {"width": 1080, "height": 1920, "fps": 60, "duration": 1}}"#;
        let fmt = Document::from_json(doc).unwrap().format;
        let frame = |y: f64| Some([0.0, y, 1080.0, y + 1920.0]);
        let at = |of, y: f64| window(frame(y), 100.0, Some(of), None, &fmt, 0.5);
        for of in [GroupKind::Raster, GroupKind::Fused] {
            assert_eq!(at(of, 0.0), ([-100.0, -100.0, 1180.0, 2020.0], true));
            assert_eq!(at(of, 3000.0), ([-100.0, -100.0, 1180.0, 5020.0], true));
            assert_eq!(at(of, 9000.0), ([-100.0, 8900.0, 1180.0, 11020.0], true));
        }
        // (A picture drawn all over has fewer texels than a vector layer may.)
        assert_eq!(at(GroupKind::Raster, 5500.0), ([-100.0, -100.0, 1180.0, 7520.0], true));
        assert_eq!(at(GroupKind::Fused, 5500.0), ([-100.0, 5400.0, 1180.0, 7520.0], true));
        // More than a texture takes: what is around the frame, unless what it
        // makes is less.
        let all = |holds| {
            let r = [-9000.0, -9000.0, 9000.0, 9000.0];
            window(Some(r), 100.0, Some(GroupKind::Raster), holds, &fmt, 0.5)
        };
        let (r, whole) = all(None);
        assert!(
            !whole && r[0] < -900.0 && r[1] < -1700.0 && r[2] > 1980.0 && r[3] > 3620.0,
            "{r:?}"
        );
        assert!(all(Some([500.0, -4000.0, 520.0, 4000.0])).1);
    }
}
