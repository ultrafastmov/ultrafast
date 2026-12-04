//! Where what a figure does goes, when that isn't in the shot.

use super::places::{Laid, Scene, When, local};
use super::{Kind, Line, Mover, Problem};
use ultrafast_graph::computed::Motion;
use ultrafast_graph::rig::{Rig, goes_by, handled};
use ultrafast_graph::snap::{To, unscoped};
use ultrafast_graph::{Format, Node, NodeId, Param};

/// What messages call a line that says where something a figure does goes:
/// `man#take` for its param of `man`.
pub(super) fn called(figure: String, n: &Node, key: &str) -> String {
    match goes_by(n, key) {
        Some((label, _)) => format!("{figure}#{label}"),
        None => figure,
    }
}

/// What to say of a line whose other end can't be found, and the key of what a
/// figure does that names it. None when nothing is wrong: that is in another
/// shot, and no frame of this one shows the figure go to it.
pub(super) fn missing(
    laid: &Laid,
    m: &Mover,
    l: &Line,
    me: &str,
    why: String,
) -> Option<(Option<&'static str>, String)> {
    let (scene, n) = (laid.scene, laid.scene.node(m.graph, &m.id));
    let (Kind::Param(param), To::Named(name)) = (&m.kind, &l.hold.to) else {
        return Some((None, why));
    };
    let Some((_, key)) = n.and_then(|n| goes_by(n, param)) else {
        return Some((None, why));
    };
    if !elsewhere(scene, l.graph, name) {
        return Some((Some(key), why));
    }
    let fmt = &scene.doc.format;
    let frames = goes(laid, m, param, me)?;
    let (first, last) = (fmt.time_of(frames.0), fmt.time_of(frames.1 + 1));
    Some((
        Some(key),
        format!(
            "`{name}` is not in this shot, and from {first:.1} to {last:.1} s `{}` moves for it: show it here too, or cut the shot before or after that",
            m.id
        ),
    ))
}

/// Things of graph `g` that figures are to take, put down or throw and that are
/// nowhere in the film: the figure of each, and what to say.
pub(super) fn nowhere(scene: &Scene, g: usize) -> Vec<(usize, NodeId, Problem)> {
    let mut out = Vec::new();
    let prefix = &scene.graphs[g].prefix;
    for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "rig") {
        for (label, s) in handled(n) {
            // (Named from outside, it is there.)
            let (at, name) = match unscoped(s) {
                Some((p, name)) => (scene.graphs.iter().position(|x| x.prefix == p).unwrap_or(g), name),
                None => (g, s),
            };
            if let Err(why) = scene.find(at, name)
                && !elsewhere(scene, at, name)
            {
                let problem = Problem {
                    node: format!("{prefix}{id}#{label}"),
                    message: format!("`what`: {why}"),
                    error: true,
                };
                out.push((g, id.clone(), problem));
            }
        }
    }
    out
}

/// The graph that what is in graph `g` was written in: shots and groups are
/// made of what is around them.
fn written(scene: &Scene, mut g: usize) -> usize {
    let made = |g: usize| {
        let of = scene.graphs[g].component.as_ref();
        of.is_some_and(|c| c.starts_with("sequence:"))
    };
    while let Some((up, _)) = scene.graphs[g].of.as_ref().filter(|_| made(g)) {
        g = *up;
    }
    g
}

/// Whether a name means something in another shot of the same film, or
/// outside them all.
fn elsewhere(scene: &Scene, g: usize, name: &str) -> bool {
    let root = written(scene, g);
    let found = |k: usize| k != g && written(scene, k) == root && scene.find(k, name).is_ok();
    (0..scene.graphs.len()).any(found)
}

/// The first and last frames that show a figure move for what its param `key`
/// says: that would be others with it elsewhere.
fn goes(laid: &Laid, m: &Mover, key: &str, me: &str) -> Option<(u64, u64)> {
    const FAR: f64 = 1e4;
    let n = laid.scene.node(m.graph, &m.id)?;
    let with = |at: f64| {
        // (What else isn't known yet is left out.)
        let mut n = n.clone();
        n.params.retain(|_, p| !matches!(p, Param::Computed(_)));
        n.params.insert(key.to_string(), Param::Vector(vec![at, at]));
        Rig::of(&n).0
    };
    let (a, b) = (with(-FAR)?, with(FAR)?);
    let clock = laid.scene.clock(m.graph, &m.id);
    let fmt = laid.scene.doc.format;
    let differs = |f: &u64| {
        let t = local(&clock, fmt.time_of(*f));
        a.at(t).iter().zip(b.at(t)).any(|(a, b)| (a - b).abs() > 1e-6)
    };
    let frames: Vec<u64> = shown(laid, me, fmt).collect();
    // (Nothing it does is over in a tenth of a second: more is looked at only
    // once there is something.)
    let step = ((fmt.fps * 0.1) as u64).max(1);
    let next = |k: usize| frames.get(k + 1) == Some(&(frames[k] + 1));
    let ends = |k: usize| k == 0 || !next(k - 1) || !next(k);
    let some = (0..frames.len()).filter(|k| ends(*k) || frames[*k] % step == 0);
    if !some.map(|k| &frames[k]).any(differs) {
        return None;
    }
    let (first, last) = (frames.iter().find(|f| differs(f)), frames.iter().rfind(|f| differs(f)));
    first.copied().zip(last.copied())
}

/// The frames a node is seen in.
fn shown(laid: &Laid, id: &str, fmt: Format) -> impl Iterator<Item = u64> {
    let ways: Vec<_> = (0..laid.seen(id))
        .map(|k| (laid.windows(id, k), laid.fades(id, k)))
        .collect();
    (0..fmt.frame_count()).filter(move |f| {
        let when = When::at(fmt.time_of(*f));
        ways.iter().any(|(windows, fades)| {
            let open = windows.iter().all(|c| ultrafast_graph::resolve_chain(c, when.frame).is_some());
            open && fades.iter().all(|(p, clock)| {
                let v = p.eval(local(clock, when.t)).and_then(|v| v.first().copied());
                v.is_none_or(|v| v > 0.02)
            })
        })
    })
}
