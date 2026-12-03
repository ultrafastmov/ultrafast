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

/// The frame, and as far past it as a blur that reaches `pad` px spreads.
fn near(pad: f64, fmt: &Format) -> Rect {
    grow([0.0, 0.0, fmt.width as f64, fmt.height as f64], pad, pad)
}

/// The area of the frame's plane a blur that reaches `pad` px is drawn over
/// when `ask` is read of it: the frame and as far past it as it spreads, and
/// wherever else it is read. What it makes there (all of it lies in `holds`,
/// as far as that is known) is no more than three frames each way: when that
/// is too far apart, only where it is read, and when that is too wide, around
/// the frame.
pub(crate) fn window(ask: Option<Rect>, pad: f64, holds: Option<Rect>, fmt: &Format) -> Rect {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let near = near(pad, fmt);
    let Some(r) = ask else { return near };
    let both = union(Some(near), Some(r)).expect("two rects");
    let fits = |r: Rect| {
        let wide = |k: usize| match holds {
            Some(of) => r[k + 2].min(of[k + 2]) - r[k].max(of[k]),
            None => r[k + 2] - r[k],
        };
        wide(0) <= 3.0 * w + 2.0 * pad && wide(1) <= 3.0 * h + 2.0 * pad
    };
    if fits(both) {
        both
    } else if fits(r) {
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
    let n = plan.nodes.len();
    let frame: Rect = [0.0, 0.0, doc.format.width as f64, doc.format.height as f64];
    let vector = |i: Option<&usize>| {
        let g = i.and_then(|&i| plan.groups.get(plan.group_of[i]));
        g.is_some_and(|g| g.kind == GroupKind::Raster)
    };
    let mut all = vec![Need::UNREAD; n];
    let mut all_core = vec![Need::UNREAD; n];
    let mut all_zoom = vec![0.0f64; n];
    // Everything read of a node, and what is read for itself rather than to
    // be spread by a blur, at one of the instants.
    let mut need = vec![Need::UNREAD; n];
    let mut cores = vec![Need::UNREAD; n];
    let mut zoom = vec![0.0f64; n];
    for &t in times {
        let t = At { t, frame: frame_t };
        for &i in &plan.open {
            (need[i], cores[i], zoom[i]) = (Need::UNREAD, Need::UNREAD, 0.0);
        }
        if let Some(last) = n.checked_sub(1) {
            need[last] = Need::exact(frame);
            cores[last] = Need::exact(frame);
            zoom[last] = 1.0;
        }
        for &i in plan.open.iter().rev() {
            let (ask, core) = (need[i], cores[i]);
            if ask == Need::UNREAD {
                continue;
            }
            all[i].join(ask);
            all_core[i].join(core);
            all_zoom[i] = all_zoom[i].max(zoom[i]);
            let pn = &plan.nodes[i];
            let Some(node) = doc.nodes.get(&pn.id) else {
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
                    let r = match window(asked, reach, None, &doc.format) {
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
                        need[cur].join(ask);
                        cores[cur].join(core);
                        break;
                    }
                }
            }
            // What a kernel evaluates is drawn at the size the frame has.
            let here = if fused || stack.is_some() { 1.0 } else { zoom[i] };
            // A stack reads its pictures wherever it is drawn (what else is
            // in it is looked at nowhere).
            if let Some(g) = stack {
                for t in &plan.groups[g].textures {
                    let TexSource::Group(s) = t else { continue };
                    let src = plan.groups[*s].root;
                    need[src].join(at);
                    cores[src].join(at_core);
                    zoom[src] = zoom[src].max(here);
                }
                continue;
            }
            // Outside its window only the input it passes through shows.
            let through = (pn.gated && !on).then(|| ops::passthrough(pn.def, pn.inputs.len()));
            // A move is worked out once for all that depends on it here.
            let moved = (pn.def.form == Form::Warp && pn.def.name == "transform" && through.is_none())
                .then(|| ops::transform_affine(node, &doc.format, lt));
            let back = moved.and_then(|m| m.inverse());
            for (port, &src) in pn.inputs.iter().enumerate() {
                if let Some(k) = through
                    && k != Some(port)
                {
                    continue;
                }
                let (want, want_core) = match (through, spread) {
                    (Some(_), _) => (at, at_core),
                    (None, Some(s)) => {
                        let far = blur_reach(s.reach() / 3.0, px);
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
                need[src].join(want);
                cores[src].join(want_core);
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
                zoom[src] = zoom[src].max(shows);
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
                all[g.root].drawn(past, &doc.format)
            })
            .collect(),
        regions: plan
            .groups
            .iter()
            .map(|g| match g.kind {
                GroupKind::Fused | GroupKind::Stack => elsewhere(all[g.root], all_core[g.root], &doc.format),
                _ => None,
            })
            .collect(),
        zooms: plan
            .groups
            .iter()
            .map(|g| match all_zoom[g.root] {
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
                    all[g.root],
                    if out.regions[gi].is_some() { " drawn there" } else { "" }
                );
            }
        }
    }
    out
}
