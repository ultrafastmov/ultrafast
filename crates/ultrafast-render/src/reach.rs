//! Where each group's output is read this frame, so a vector layer is
//! rasterized only as far past the frame as something can see.
//!
//! Fused groups draw the frame, so whatever they read is seen at the frame's
//! pixels, moved by the warps they evaluate inline; but one that a camera
//! reads elsewhere is drawn there (see [`Reach::regions`]). A blur
//! sees as far past what it is asked for as its kernel reaches, a
//! transition as far as its kind moves the shots (and only while it runs),
//! a camera (`transform`) over the area it maps into the frame. Anything
//! else that samples freely (agent shaders, 3D materials, particle sprites,
//! simulations, non-affine warps) may look anywhere.

use crate::plan::{GroupKind, Plan};
use crate::{At, Spread, local_time, transitions};
use ultrafast_graph::{Document, Format, Node};
use ultrafast_ops::ops::{self, Form, Rect};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Need {
    /// Nothing reads it now.
    Unread,
    /// Read only inside this rect (frame px).
    Rect(Rect),
    /// May be read anywhere.
    Any,
}

impl Need {
    fn join(&mut self, o: Need) {
        *self = match (*self, o) {
            (Need::Unread, x) | (x, Need::Unread) => x,
            (Need::Any, _) | (_, Need::Any) => Need::Any,
            (Need::Rect(a), Need::Rect(b)) => {
                Need::Rect([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
            }
        };
    }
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

/// The area of the frame's plane a blur that reaches `pad` px is drawn over
/// (whatever it has to blur there) when `ask` is read of it: the frame and
/// as far past it as it spreads, and wherever else it is read. No more than
/// three frames each way: when that is too far apart, only where it is read,
/// and when that is too wide, around the frame.
pub(crate) fn window(ask: Option<Rect>, pad: f64, fmt: &Format) -> Rect {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let near = grow([0.0, 0.0, w, h], pad, pad);
    let Some(r) = ask else { return near };
    let both = [
        near[0].min(r[0]),
        near[1].min(r[1]),
        near[2].max(r[2]),
        near[3].max(r[3]),
    ];
    let fits = |r: Rect| r[2] - r[0] <= 3.0 * w + 2.0 * pad && r[3] - r[1] <= 3.0 * h + 2.0 * pad;
    if fits(both) {
        both
    } else if fits(r) {
        r
    } else {
        near
    }
}

/// What `node` (evaluated over `at`, at local time `lt`) reads of the input
/// on `port`.
fn asks(node: &Node, form: Form, name: &str, port: usize, at: Rect, lt: f64, fmt: &Format) -> Need {
    match form {
        Form::Map => Need::Rect(at),
        // The map is read in place; the source displaced by up to `amount`.
        Form::Displace if port == 1 => Need::Rect(at),
        Form::Displace => {
            let a = param(node, "amount", lt).unwrap_or_else(|| ultrafast_graph::Vals::from_slice(&[20.0, 20.0]));
            let ax = a.first().copied().unwrap_or(20.0).abs();
            let ay = a.get(1).copied().unwrap_or(ax).abs();
            Need::Rect(grow(at, ax + 2.0, ay + 2.0))
        }
        Form::Warp if name == "transform" => {
            let Some(inv) = ops::transform_affine(node, fmt, lt).inverse() else {
                // At zero scale nothing is read.
                return Need::Unread;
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
            Need::Rect(grow(r, m, m))
        }
        Form::Custom => match transitions::reads(node, at, fmt) {
            Some(r) => Need::Rect(r),
            None => Need::Any,
        },
        // Moves each point at most its amplitude across its direction.
        Form::Warp if name == "wave" => {
            let a = num(node, "amplitude", lt, 10.0).abs() + 2.0;
            Need::Rect(grow(at, a, a))
        }
        _ => Need::Any,
    }
}

/// Where a fused group is drawn when `core` of it is read outside the frame:
/// wherever it is read (`ask`, with what blurs spread into there), up to
/// four frames' area.
fn elsewhere(ask: Need, core: Need, fmt: &Format) -> Option<Rect> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let (Need::Rect(r), Need::Rect(c)) = (ask, core) else {
        return None;
    };
    // (Reads on the frame's very edge, and what resampling takes there.)
    let slack = 2.0 + 0.002 * w.max(h);
    if c[0] >= -slack && c[1] >= -slack && c[2] <= w + slack && c[3] <= h + slack {
        return None;
    }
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
}

/// Where each group's output may be read at any of `times` (instants of the
/// frame at `frame_t`). `px`: frame px per device texel.
pub(crate) fn needs(plan: &Plan, doc: &Document, times: &[f64], frame_t: f64, px: f64) -> Reach {
    let n = plan.nodes.len();
    let frame: Rect = [0.0, 0.0, doc.format.width as f64, doc.format.height as f64];
    let mut all = vec![Need::Unread; n];
    let mut all_core = vec![Need::Unread; n];
    for &t in times {
        let t = At { t, frame: frame_t };
        // Everything read of a node, and what is read for itself rather
        // than to be spread by a blur.
        let mut need = vec![Need::Unread; n];
        let mut cores = vec![Need::Unread; n];
        if let Some(last) = n.checked_sub(1) {
            need[last] = Need::Rect(frame);
            cores[last] = Need::Rect(frame);
        }
        for i in (0..n).rev() {
            let (ask, core) = (need[i], cores[i]);
            if ask == Need::Unread {
                continue;
            }
            all[i].join(ask);
            all_core[i].join(core);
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
            let (at, at_core) = match root.map(|g| plan.groups[g].kind) {
                Some(GroupKind::Fused) => match elsewhere(ask, core, &doc.format) {
                    Some(r) => (Need::Rect(r), Need::Rect(r)),
                    None => (Need::Rect(frame), Need::Rect(frame)),
                },
                // (Out of its window it shows its source as it is.)
                Some(GroupKind::Blur) if on => {
                    let ask = match ask {
                        Need::Rect(r) => Some(r),
                        _ => None,
                    };
                    let reach = spread.expect("blur").reach();
                    (Need::Rect(window(ask, reach, &doc.format)), core)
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
            // Outside its window only the input it passes through shows.
            let through = (pn.gated && !on).then(|| ops::passthrough(pn.def, pn.inputs.len()));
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
                        let spread = |n: Need| match n {
                            Need::Rect(r) => Need::Rect(grow(r, far, far)),
                            n => n,
                        };
                        let core = if pn.under.is_empty() { at_core } else { spread(at_core) };
                        (spread(at), core)
                    }
                    (None, None) => {
                        let of = |n: Need| match n {
                            Need::Rect(r) => asks(node, pn.def.form, pn.def.name, port, r, lt, &doc.format),
                            n => n,
                        };
                        // A shader's own spread (a transition's streaks, say)
                        // is cut off at the frame.
                        let core = match (pn.def.form, of(at_core)) {
                            (Form::Custom, Need::Rect(_)) => at_core,
                            (_, n) => n,
                        };
                        (of(at), core)
                    }
                };
                need[src].join(want);
                cores[src].join(want_core);
            }
        }
    }
    let rect = |n: Need| match n {
        Need::Rect(r) => Some(r),
        _ => None,
    };
    let out = Reach {
        needs: plan.groups.iter().map(|g| rect(all[g.root])).collect(),
        regions: plan
            .groups
            .iter()
            .map(|g| match g.kind {
                GroupKind::Fused => elsewhere(all[g.root], all_core[g.root], &doc.format),
                _ => None,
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
