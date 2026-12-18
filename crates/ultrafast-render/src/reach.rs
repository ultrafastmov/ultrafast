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

use crate::plan::{GroupKind, Plan, TexSource};
use crate::{At, Spread, local_time, transitions};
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

/// Reads on the frame's very edge, and what resampling takes there, are of
/// the frame.
fn in_frame(r: Rect, fmt: &Format) -> bool {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let slack = 2.0 + 0.002 * w.max(h);
    r[0] >= -slack && r[1] >= -slack && r[2] <= w + slack && r[3] <= h + slack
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

/// A blur of `sigma` frame px: what its taps and the resampling around a
/// reduced-resolution pass (texels up to 8 view texels wide) reach.
fn blur_reach(sigma: f64, px: f64) -> f64 {
    3.0 * sigma + 4.0 + 32.0 * px.max(1.0)
}

/// How far past where it is drawn a blur that reaches `pad` px reads what
/// it blurs, `px` frame px a device texel.
pub(crate) fn source_reach(pad: f64, px: f64) -> f64 {
    blur_reach(pad / 3.0, px)
}

/// The frame, and as far past it as a blur that reaches `pad` px spreads.
fn near(pad: f64, fmt: &Format) -> Rect {
    grow([0.0, 0.0, fmt.width as f64, fmt.height as f64], pad, pad)
}

/// The area of the frame's plane a blur that reaches `pad` px is drawn over
/// when `ask` is read of it: the frame and as far past it as it spreads, and
/// wherever else it is read. What it makes there (all of it lies in `holds`,
/// as far as that is known) is no more than three frames each way: when that
/// is too far apart, only where it is read, and when that is too wide, around
/// the frame. The frame and where it is read elsewhere are drawn together
/// only when what is blurred, read `room` px past them (see
/// [`source_reach`]), is no wider than a vector layer is drawn, three frames:
/// a wider one is cut around the frame, away from where it is read (see
/// `Renderer::raster_region`).
pub(crate) fn window(ask: Option<Rect>, pad: f64, room: f64, holds: Option<Rect>, fmt: &Format) -> Rect {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let near = near(pad, fmt);
    let Some(r) = ask else { return near };
    let both = union(Some(near), Some(r)).expect("two rects");
    if both == near {
        return near;
    }
    let fits = |r: Rect, past: f64| {
        let wide = |k: usize| match holds {
            Some(of) => r[k + 2].min(of[k + 2]) - r[k].max(of[k]),
            None => r[k + 2] - r[k],
        };
        wide(0) <= 3.0 * w + past && wide(1) <= 3.0 * h + past
    };
    if fits(both, -2.0 * room) {
        both
    } else if fits(r, 2.0 * pad) {
        r
    } else {
        near
    }
}

/// What `node` (evaluated over `at`, at local time `lt`) reads of the input
/// on `port`. `back`: what undoes it, if it is a transform that can be undone.
fn asks(
    node: &Node,
    form: Form,
    name: &str,
    port: usize,
    at: Rect,
    lt: f64,
    back: Option<ops::Affine>,
    fmt: &Format,
) -> Need {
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
        Form::Warp if name == "transform" => {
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
/// four frames' area.
fn elsewhere(ask: Need, core: Need, fmt: &Format) -> Option<Rect> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    if in_frame(core.all()?, fmt) {
        return None;
    }
    let r = union(ask.exact, ask.around.map(|r| steps(r, fmt)))?;
    let (rw, rh) = (r[2] - r[0], r[3] - r[1]);
    if rw <= 3.0 * w && rh <= 3.0 * h && rw * rh <= 4.0 * w * h {
        return Some(r);
    }
    let near = [
        r[0].max(-0.5 * w),
        r[1].max(-0.5 * h),
        r[2].min(1.5 * w),
        r[3].min(1.5 * h),
    ];
    (near[0] < near[2] && near[1] < near[3]).then_some(near)
}

/// What is read of each group at a frame.
#[derive(Default)]
pub(crate) struct Reach {
    /// The rect (frame px) its output may be read in, or `None` when it may
    /// be read anywhere or is not read.
    pub needs: Vec<Option<Rect>>,
    /// Where a fused group draws instead of the frame: a camera over it, or
    /// a warp, reads it out there. (What a blur spreads in from past the
    /// frame is left out, as ever, unless the blur was pushed under a
    /// camera: then the frame cuts through what it blurs.)
    pub regions: Vec<Option<Rect>>,
    /// The most a vector layer with several readers is enlarged by one of
    /// them (1 for everything else).
    zooms: Vec<f64>,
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

    /// How much bigger than it is drawn vector group `g` is shown, when
    /// several readers share it: by the one that shows it biggest.
    pub fn zoom(&self, g: usize) -> f64 {
        self.zooms.get(g).copied().unwrap_or(1.0)
    }
}

/// Where each group's output may be read at any of `times` (instants of the
/// frame at `frame_t`). `px`: frame px per device texel.
pub(crate) fn needs(plan: &Plan, doc: &Document, times: &[f64], frame_t: f64, px: f64) -> Reach {
    SCRATCH.with_borrow_mut(|s| {
        // (As it was left by a frame that ended half way, too.)
        s.clear();
        s.fit(plan.nodes.len());
        let out = needs_in(s, plan, doc, times, frame_t, px);
        s.clear();
        out
    })
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// What [`needs`] works with, kept from frame to frame: a long film has
/// hundreds of thousands of nodes, and a frame reads a few of them. Only
/// what was read is put back.
#[derive(Default)]
struct Scratch {
    /// Everything read of a node at any instant, and what is read for
    /// itself rather than to be spread by a blur; and how much it is
    /// enlarged.
    all: Vec<Need>,
    all_core: Vec<Need>,
    all_zoom: Vec<f64>,
    /// The same, at one of the instants.
    need: Vec<Need>,
    cores: Vec<Need>,
    zoom: Vec<f64>,
    /// Those read at the instant, and those read at all.
    read: Vec<usize>,
    seen: Vec<usize>,
    /// Whether a node is among them.
    in_read: Vec<bool>,
    in_seen: Vec<bool>,
    /// Where a node that was seen is among those looked up (set as it is
    /// seen first).
    slot: Vec<u32>,
    /// What is still to be looked at, the last first.
    todo: std::collections::BinaryHeap<usize>,
}

impl Scratch {
    fn fit(&mut self, n: usize) {
        if self.need.len() != n {
            *self = Scratch {
                all: vec![Need::UNREAD; n],
                all_core: vec![Need::UNREAD; n],
                all_zoom: vec![0.0; n],
                need: vec![Need::UNREAD; n],
                cores: vec![Need::UNREAD; n],
                zoom: vec![0.0; n],
                in_read: vec![false; n],
                in_seen: vec![false; n],
                slot: vec![0; n],
                ..Scratch::default()
            };
        }
    }

    /// Nothing read at the instant.
    fn next_instant(&mut self) {
        for i in self.read.drain(..) {
            (self.need[i], self.cores[i], self.zoom[i]) = (Need::UNREAD, Need::UNREAD, 0.0);
            self.in_read[i] = false;
        }
        self.todo.clear();
    }

    /// Nothing read at all.
    fn clear(&mut self) {
        self.next_instant();
        for i in self.seen.drain(..) {
            (self.all[i], self.all_core[i], self.all_zoom[i]) = (Need::UNREAD, Need::UNREAD, 0.0);
            self.in_seen[i] = false;
        }
    }

    /// Node `i` is read at the instant, while node `from` is looked at: it
    /// is looked at after it (if it is one that is looked at at all), as
    /// every node before it in the plan is.
    fn reads(&mut self, plan: &Plan, i: usize, from: usize) {
        if !std::mem::replace(&mut self.in_read[i], true) {
            self.read.push(i);
            if i < from && plan.open.binary_search(&i).is_ok() {
                self.todo.push(i);
            }
        }
    }
}

fn needs_in(s: &mut Scratch, plan: &Plan, doc: &Document, times: &[f64], frame_t: f64, px: f64) -> Reach {
    let n = plan.nodes.len();
    let frame: Rect = [0.0, 0.0, doc.format.width as f64, doc.format.height as f64];
    let vector = |i: Option<&usize>| {
        let g = i.and_then(|&i| plan.groups.get(plan.group_of[i]));
        g.is_some_and(|g| g.kind == GroupKind::Raster)
    };
    // Each node seen is looked up once for all the instants, and a camera's
    // params found once (a long film's names are long, and a camera pushed
    // down onto every layer is thousands of them, each read at every sample
    // of the blur).
    let mut looked: Vec<(Option<&Node>, Option<ops::Transform>)> = Vec::new();
    for &t in times {
        let t = At { t, frame: frame_t };
        s.next_instant();
        if let Some(last) = n.checked_sub(1) {
            s.reads(plan, last, n);
            s.need[last] = Need::exact(frame);
            s.cores[last] = Need::exact(frame);
            s.zoom[last] = 1.0;
        }
        // (Nodes come after what they read: each is looked at once all that
        // reads it was.)
        while let Some(i) = s.todo.pop() {
            let (ask, core) = (s.need[i], s.cores[i]);
            if ask == Need::UNREAD {
                continue;
            }
            let pn = &plan.nodes[i];
            if !std::mem::replace(&mut s.in_seen[i], true) {
                s.seen.push(i);
                s.slot[i] = looked.len() as u32;
                let node = doc.nodes.get(&pn.id);
                let camera = pn.def.form == Form::Warp && pn.def.name == "transform";
                let moves = node.filter(|_| camera).map(|n| ops::Transform::of(n, &doc.format));
                looked.push((node, moves));
            }
            s.all[i].join(ask);
            s.all_core[i].join(core);
            s.all_zoom[i] = s.all_zoom[i].max(s.zoom[i]);
            let (node, moves) = &looked[s.slot[i] as usize];
            let Some(node) = *node else {
                continue;
            };
            let (lt, on) = local_time(pn, t);
            let spread = (pn.def.form == Form::Blur).then(|| Spread::of(pn, doc, t, num(node, "radius", lt, 8.0)));
            // Where the node is evaluated: a fused group fills the frame, or
            // where it is read; a blur draws as far past the frame as it
            // spreads.
            let root = plan.group_of.get(i).copied().filter(|&g| g < plan.groups.len());
            let fused = root.is_some_and(|g| plan.groups[g].kind == GroupKind::Fused);
            let stack = root.filter(|&g| plan.groups[g].kind == GroupKind::Stack);
            let (at, at_core) = match root.map(|g| plan.groups[g].kind) {
                Some(GroupKind::Fused | GroupKind::Stack) => {
                    let r = Need::exact(elsewhere(ask, core, &doc.format).unwrap_or(frame));
                    (r, r)
                }
                // (Out of its window it shows its source as it is.)
                Some(GroupKind::Blur) if on => {
                    let reach = spread.expect("blur").reach();
                    let asked = ask.drawn([0.0, 0.0], &doc.format);
                    let r = match window(asked, reach, source_reach(reach, px), None, &doc.format) {
                        // Too wide for any other picture; a vector layer is
                        // drawn only as far as it goes.
                        r if r == near(reach, &doc.format) && vector(pn.inputs.first()) => {
                            union(Some(r), asked).expect("a rect")
                        }
                        r => r,
                    };
                    (Need::exact(r), core)
                }
                _ => (ask, core),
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
                        s.reads(plan, cur, i);
                        s.need[cur].join(ask);
                        s.cores[cur].join(core);
                        break;
                    }
                }
            }
            // What a kernel evaluates is drawn at the size the frame has.
            let here = if fused || stack.is_some() { 1.0 } else { s.zoom[i] };
            // A stack reads its pictures wherever it is drawn (what else is
            // in it is looked at nowhere).
            if let Some(g) = stack {
                for t in &plan.groups[g].textures {
                    let TexSource::Group(from) = t else { continue };
                    let src = plan.groups[*from].root;
                    s.reads(plan, src, i);
                    s.need[src].join(at);
                    s.cores[src].join(at_core);
                    s.zoom[src] = s.zoom[src].max(here);
                }
                continue;
            }
            // Outside its window only the input it passes through shows.
            let through = (pn.gated && !on).then(|| ops::passthrough(pn.def, pn.inputs.len()));
            // A move is worked out once for all that depends on it here.
            let moved = moves.as_ref().filter(|_| through.is_none()).map(|m| m.at(lt));
            let back = moved.and_then(|m| m.inverse());
            for (port, &src) in pn.inputs.iter().enumerate() {
                if let Some(k) = through
                    && k != Some(port)
                {
                    continue;
                }
                let (want, want_core) = match (through, spread) {
                    (Some(_), _) => (at, at_core),
                    (None, Some(spread)) => {
                        let far = source_reach(spread.reach(), px);
                        let spread = |n: Need| n.each(|r| Need::exact(grow(r, far, far)));
                        let core = if pn.under.is_empty() { at_core } else { spread(at_core) };
                        (spread(at), core)
                    }
                    (None, None) => {
                        let of =
                            |n: Need| n.each(|r| asks(node, pn.def.form, pn.def.name, port, r, lt, back, &doc.format));
                        // A transition's own spread (its streaks, say) is cut
                        // off at the frame.
                        let core = if pn.def.form == Form::Custom && transitions::is_shader(node) {
                            at_core
                        } else {
                            of(at_core)
                        };
                        (of(at), core)
                    }
                };
                s.reads(plan, src, i);
                s.need[src].join(want);
                s.cores[src].join(want_core);
                let shows = match (pn.def.form, moved) {
                    (Form::Map | Form::Displace, _) => here,
                    (Form::Warp, _) if pn.def.name == "wave" => here,
                    (Form::Warp, Some(m)) => {
                        let (most, least) = m.stretch();
                        here * if ops::undoes(node) { least } else { most }
                    }
                    (Form::Warp, None) if pn.def.name == "transform" => here,
                    _ => 1.0,
                };
                s.zoom[src] = s.zoom[src].max(shows);
            }
        }
    }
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
                s.all[g.root].drawn(past, &doc.format)
            })
            .collect(),
        regions: plan
            .groups
            .iter()
            .map(|g| match g.kind {
                GroupKind::Fused | GroupKind::Stack => elsewhere(s.all[g.root], s.all_core[g.root], &doc.format),
                _ => None,
            })
            .collect(),
        zooms: plan
            .groups
            .iter()
            .map(|g| match s.all_zoom[g.root] {
                z if z > 0.0 && g.kind == GroupKind::Raster && plan.readers[g.root] > 1 => z,
                _ => 1.0,
            })
            .collect(),
    };
    if std::env::var_os("ULTRAFAST_DEBUG_REACH").is_some() {
        for (gi, g) in plan.groups.iter().enumerate() {
            if g.kind == GroupKind::Raster || out.regions[gi].is_some() {
                eprintln!(
                    "t={:.3} g{gi} {:?} {}: {:?}{}",
                    times[0],
                    g.kind,
                    plan.nodes[g.root].id,
                    s.all[g.root],
                    if out.regions[gi].is_some() { " drawn there" } else { "" }
                );
            }
        }
    }
    out
}
