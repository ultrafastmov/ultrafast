//! Stacks: many shapes laid over one another, drawn by the GPU in one go.
//!
//! An illustrated shot is thousands of paths under a few cameras, joined by
//! `over`. Drawn one by one, each needs a texture of its own, and a frame
//! with motion blur needs all of them again for every sample. A stack is a
//! whole tree of them as one group: the GPU moves the outlines, sorts their
//! edges into small tiles, and paints every tile from the top down, all the
//! blur's samples at once. What it paints is the same as before: exact area
//! coverage, premultiplied `over` in linear light.
//!
//! This file finds the stacks of a plan.

use crate::ops;
use crate::plan::{PlanNode, RasterChain};
use crate::texture;
use std::hash::{Hash, Hasher};
use ultrafast_graph::{Document, Node};

/// The fewest paths worth a stack: with fewer, one kernel can read each
/// path's texture.
pub const MIN_PATHS: usize = 8;
/// The most other pictures one stack reads.
pub const MAX_PICTURES: usize = 14;
/// How deep layers may lie inside layers (an `over` in the foreground of an
/// `over`), and fades and masks inside one another.
const MAX_DEPTH: usize = 48;
pub const MAX_SCOPES: usize = 4;

/// Whether plans may hold stacks (ULTRAFAST_NO_STACK=1: every shape is drawn
/// into a texture of its own, as before; for comparing the two).
pub fn wanted() -> bool {
    std::env::var_os("ULTRAFAST_NO_STACK").is_none_or(|v| v == "0")
}

/// One step of drawing a stack; the bottom layer comes first.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// A shape: an index into [`Tree::shapes`].
    Shape(usize),
    /// Another group's picture: its texture binding.
    Picture(usize),
    /// One color all over (a `solid` node).
    Fill(usize),
    /// What the `over` `node` lays on top: the steps after this one, up to
    /// `end`.
    Layer { node: usize, end: usize },
    /// What the `opacity` `node` fades.
    Fade { node: usize, end: usize },
    /// What the `mask` `node` shows: its source up to `matte`, then its
    /// matte up to `end`.
    Mask { node: usize, matte: usize, end: usize },
}

/// What a stack draws.
#[derive(Debug, Clone, Default)]
pub struct Tree {
    pub steps: Vec<Step>,
    pub shapes: Vec<RasterChain>,
}

/// Which nodes are drawn by stacks.
pub struct Found {
    /// Per node: the root of the stack that draws it (`usize::MAX`: none).
    pub root: Vec<usize>,
}

impl Found {
    pub fn none(n: usize) -> Self {
        Found {
            root: vec![usize::MAX; n],
        }
    }

    /// Whether `i` is the top of a stack.
    pub fn is_root(&self, i: usize) -> bool {
        self.root[i] == i
    }

    /// Whether `i` is drawn by a stack, at its top or inside it.
    pub fn holds(&self, i: usize) -> bool {
        self.root[i] != usize::MAX
    }
}

/// How a node takes part in a stack.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    No,
    /// The end of a path's chain of transforms.
    Shape,
    Fill,
    Over,
    Fade,
    Mask,
}

/// Whether path `n` is drawn in one flat color.
fn flat(n: &Node) -> bool {
    n.op == "path" && !texture::on(n)
}

/// Whether composite `n` adds light up.
fn linear(n: &Node) -> bool {
    ops::text(n, "space").unwrap_or("linear") == "linear"
}

/// Whether mask `n` goes by its matte's alpha.
fn by_alpha(n: &Node) -> bool {
    matches!(
        ops::text(n, "mode").unwrap_or("alpha"),
        "alpha" | "alpha_inverted" | "inverted"
    )
}

/// What of a node's params decides how it takes part in a stack.
pub fn signature(n: &Node, h: &mut impl Hasher) {
    match n.op.as_str() {
        "path" => flat(n).hash(h),
        "over" => (linear(n), fades(n)).hash(h),
        "mask" => by_alpha(n).hash(h),
        _ => {}
    }
}

fn part(doc: &Document, nodes: &[PlanNode], chain_head: &[usize], i: usize) -> Part {
    let pn = &nodes[i];
    if chain_head[i] != usize::MAX {
        let r = &nodes[chain_head[i]];
        return match doc.nodes.get(&r.id) {
            Some(n) if flat(n) && r.lit.is_none() => Part::Shape,
            _ => Part::No,
        };
    }
    let Some(n) = doc.nodes.get(&pn.id) else {
        return Part::No;
    };
    match pn.def.name {
        "solid" => Part::Fill,
        "over" if pn.inputs.len() == 2 && linear(n) => Part::Over,
        "opacity" if pn.inputs.len() == 1 => Part::Fade,
        "mask" if pn.inputs.len() == 2 && by_alpha(n) => Part::Mask,
        _ => Part::No,
    }
}

/// Whether a composite may need a scope of its own: `n`'s opacity can be
/// anything but 1.
fn fades(n: &Node) -> bool {
    n.params
        .get("opacity")
        .is_some_and(|p| p.is_animated() || p.eval(0.0).is_some_and(|v| v.first().is_some_and(|o| *o != 1.0)))
}

/// The stacks of a plan. `chain_head`: the path (or text) whose chain of
/// transforms ends at each node. `apart`: a node that must stay a picture of
/// its own.
pub fn find(
    doc: &Document,
    nodes: &[PlanNode],
    consumers: &[Vec<usize>],
    chain_head: &[usize],
    in_chain: &[bool],
    apart: Option<usize>,
) -> Found {
    let n = nodes.len();
    let mut found = Found::none(n);
    let parts: Vec<Part> = (0..n)
        .map(|i| match in_chain[i] {
            true => Part::No,
            false => part(doc, nodes, chain_head, i),
        })
        .collect();
    // Composites a stack can hold, with what each holds so far.
    let mut holds = vec![false; n];
    let mut paths = vec![0usize; n];
    let mut pictures = vec![0usize; n];
    let mut depth = vec![0usize; n];
    let mut scopes = vec![0usize; n];
    // Drawn inside the composite that reads it.
    let mut inside = vec![false; n];
    for i in 0..n {
        match parts[i] {
            Part::No => continue,
            Part::Shape => {
                (holds[i], paths[i]) = (true, 1);
                continue;
            }
            Part::Fill => {
                holds[i] = true;
                continue;
            }
            _ => {}
        }
        let pn = &nodes[i];
        // What it could take in: a layer only it reads, unless that stays
        // a picture of its own (one that never changes is drawn once).
        let takes = |s: usize| {
            holds[s]
                && consumers[s].len() == 1
                && apart != Some(s)
                && !(nodes[s].is_static && !pn.is_static && paths[s] >= MIN_PATHS)
        };
        let mut takes: Vec<bool> = pn.inputs.iter().map(|&s| takes(s)).collect();
        let deep = |k: usize| match (parts[i], k) {
            (Part::Over, 1) => 0,
            _ => 1,
        };
        let scoped = |k: usize| match (parts[i], k) {
            (Part::Over, 0) => fades(&doc.nodes[&pn.id]) as usize,
            (Part::Over, _) => 0,
            (Part::Mask, _) => 2,
            _ => 1,
        };
        for (k, &s) in pn.inputs.iter().enumerate() {
            takes[k] &= depth[s] + deep(k) <= MAX_DEPTH && scopes[s] + scoped(k) <= MAX_SCOPES;
        }
        // Too many pictures for one stack: the layer with the most is drawn
        // on its own.
        let count = |takes: &[bool]| -> usize {
            pn.inputs
                .iter()
                .zip(takes)
                .map(|(&s, &t)| if t { pictures[s] } else { 1 })
                .sum()
        };
        while count(&takes) > MAX_PICTURES {
            let most = (0..takes.len())
                .filter(|&k| takes[k] && pictures[pn.inputs[k]] > 1)
                .max_by_key(|&k| pictures[pn.inputs[k]]);
            match most {
                Some(k) => takes[k] = false,
                None => break,
            }
        }
        let ok = match parts[i] {
            Part::Over => takes.iter().any(|&t| t),
            // What a fade or a mask shows is drawn by the stack.
            _ => takes[0],
        };
        if !ok || count(&takes) > MAX_PICTURES {
            continue;
        }
        holds[i] = true;
        paths[i] = 0;
        for (k, &s) in pn.inputs.iter().enumerate() {
            inside[s] = takes[k];
            if takes[k] {
                paths[i] += paths[s];
                depth[i] = depth[i].max(depth[s] + deep(k));
                scopes[i] = scopes[i].max(scopes[s] + scoped(k));
            }
        }
        pictures[i] = count(&takes);
    }
    // The tops, and everything under each.
    for top in 0..n {
        if !holds[top] || inside[top] || parts[top] == Part::Shape || paths[top] < MIN_PATHS {
            continue;
        }
        let mut stack = vec![top];
        while let Some(i) = stack.pop() {
            found.root[i] = top;
            if parts[i] == Part::Shape {
                // Its transforms and the path itself.
                let mut c = i;
                while c != chain_head[i] {
                    c = nodes[c].inputs[0];
                    found.root[c] = top;
                }
                continue;
            }
            stack.extend(nodes[i].inputs.iter().copied().filter(|&s| inside[s]));
        }
    }
    found
}

/// The steps of the stack at `top`, with the node of every picture it reads
/// (in the order of their bindings).
pub fn tree(nodes: &[PlanNode], found: &Found, chain_head: &[usize], top: usize) -> (Tree, Vec<usize>) {
    let mut t = Tree::default();
    let mut pictures = Vec::new();
    emit(nodes, found, chain_head, top, top, &mut t, &mut pictures);
    (t, pictures)
}

fn emit(
    nodes: &[PlanNode],
    found: &Found,
    chain_head: &[usize],
    top: usize,
    i: usize,
    t: &mut Tree,
    pictures: &mut Vec<usize>,
) {
    // Down through the backgrounds: there can be thousands.
    let mut overs = Vec::new();
    let mut at = i;
    while found.root[at] == top && chain_head[at] == usize::MAX && nodes[at].def.name == "over" {
        overs.push(at);
        at = nodes[at].inputs[1];
    }
    if found.root[at] != top {
        let b = pictures.iter().position(|&p| p == at).unwrap_or_else(|| {
            pictures.push(at);
            pictures.len() - 1
        });
        t.steps.push(Step::Picture(b));
    } else if nodes[at].def.name == "solid" {
        t.steps.push(Step::Fill(at));
    } else if chain_head[at] != usize::MAX {
        let node = chain_head[at];
        let mut transforms = Vec::new();
        let mut c = at;
        while c != node {
            transforms.push(c);
            c = nodes[c].inputs[0];
        }
        transforms.reverse();
        t.steps.push(Step::Shape(t.shapes.len()));
        t.shapes.push(RasterChain { node, transforms });
    } else {
        let start = t.steps.len();
        let mask = nodes[at].def.name == "mask";
        t.steps.push(Step::Fade { node: at, end: 0 });
        emit(nodes, found, chain_head, top, nodes[at].inputs[0], t, pictures);
        let matte = t.steps.len();
        if mask {
            emit(nodes, found, chain_head, top, nodes[at].inputs[1], t, pictures);
        }
        let end = t.steps.len();
        t.steps[start] = match mask {
            true => Step::Mask { node: at, matte, end },
            false => Step::Fade { node: at, end },
        };
    }
    for o in overs.into_iter().rev() {
        let start = t.steps.len();
        t.steps.push(Step::Layer { node: o, end: 0 });
        emit(nodes, found, chain_head, top, nodes[o].inputs[0], t, pictures);
        let end = t.steps.len();
        t.steps[start] = Step::Layer { node: o, end };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{GroupKind, Plan, compile_with};

    fn plan(nodes: &str, out: &str, blur: bool) -> Plan {
        let mb = if blur {
            r#","motion_blur":{"samples":4,"shutter":0.5}"#
        } else {
            ""
        };
        let doc = Document::from_json(&format!(
            r##"{{"version":1,"format":{{"width":64,"height":36,"fps":30,"duration":1{mb}}},"output":"{out}","nodes":{{{nodes}}}}}"##
        ))
        .unwrap();
        compile_with(&doc, None, true).unwrap()
    }

    /// `n` paths over a background, the last one (`top`) at the top.
    fn pile(n: usize, extra: &str) -> String {
        let mut s = String::from(r##""bg":{"op":"solid","params":{"color":"#ffffff"}}"##);
        for i in 0..n {
            let below = if i == 0 { "bg".into() } else { format!("o{}", i - 1) };
            s += &format!(
                r##","p{i}":{{"op":"path","params":{{"d":"M0 0L9 0L9 9Z"{extra}}}}},"o{i}":{{"op":"over","inputs":{{"fg":"p{i}","bg":"{below}"}}}}"##
            );
        }
        s
    }

    fn stacks(p: &Plan) -> Vec<&crate::plan::Group> {
        p.groups.iter().filter(|g| g.kind == GroupKind::Stack).collect()
    }

    #[test]
    fn a_pile_of_paths_is_one_stack_with_motion_blur() {
        let moving = r#","position":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let p = plan(&pile(30, moving), "o29", true);
        assert_eq!(p.groups.len(), 1, "{}", p.describe());
        let s = stacks(&p);
        let tree = s[0].stack.as_ref().unwrap();
        assert_eq!(tree.shapes.len(), 30);
        assert_eq!(tree.steps.len(), 1 + 30 * 2);
        assert!(matches!(tree.steps[0], Step::Fill(_)));
        // Bottom first.
        assert_eq!(p.nodes[tree.shapes[0].node].id, "p0");
        assert_eq!(p.nodes[tree.shapes[29].node].id, "p29");
        assert!(s[0].textures.is_empty());
        // None without motion blur, and none for a few shapes.
        assert!(stacks(&plan(&pile(30, moving), "o29", false)).is_empty());
        assert!(
            stacks(&plan(
                &pile(MIN_PATHS - 1, moving),
                &format!("o{}", MIN_PATHS - 2),
                true
            ))
            .is_empty()
        );
    }

    #[test]
    fn a_pile_larger_than_any_kernel_is_still_one_stack() {
        // What limits a kernel's size never cuts a stack: it is drawn by a
        // kernel of its own, whatever it holds.
        let moving = r#","position":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let p = plan(&pile(600, moving), "o599", true);
        assert_eq!(p.groups.len(), 1, "{}", p.describe());
        assert_eq!(stacks(&p)[0].stack.as_ref().unwrap().shapes.len(), 600);
        // Not stacked, the same pile is cut into several kernels.
        assert!(plan(&pile(600, moving), "o599", false).groups.len() > 1);
    }

    #[test]
    fn shapes_lit_textured_shared_or_blended_stay_out() {
        let moving = r#","position":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let nodes = pile(20, moving)
            + r##","tx":{"op":"path","params":{"d":"M0 0L9 0L9 9Z","texture":"paper"}},
              "x0":{"op":"over","inputs":{"fg":"tx","bg":"o19"}},
              "two":{"op":"path","params":{"d":"M0 0L9 0L9 9Z"}},
              "x1":{"op":"over","inputs":{"fg":"two","bg":"x0"}},
              "x2":{"op":"over","inputs":{"fg":"two","bg":"x1"}},
              "x3":{"op":"blend","params":{"mode":"multiply"},"inputs":{"fg":"pb","bg":"x2"}},
              "pb":{"op":"path","params":{"d":"M0 0L9 0L9 9Z"}}"##;
        let p = plan(&nodes, "x3", true);
        let s = stacks(&p);
        assert_eq!(s.len(), 1, "{}", p.describe());
        let tree = s[0].stack.as_ref().unwrap();
        assert_eq!(tree.shapes.len(), 20);
        // The texture and the shared path are pictures it reads.
        let rasters = p.groups.iter().filter(|g| g.kind == GroupKind::Raster).count();
        assert_eq!(rasters, 3, "{}", p.describe());
        assert_eq!(s[0].textures.len(), 2);
    }

    #[test]
    fn too_many_pictures_make_more_stacks() {
        let moving = r#","position":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let mut nodes = pile(20, moving);
        let mut below = "o19".to_string();
        for i in 0..40 {
            nodes += &format!(
                r##","pic{i}":{{"op":"shader","params":{{"code":"float4 shade(float2 p, float px) {{ return float4(p.x * {i}, 0, 0, 1); }}"}}}},
                "a{i}":{{"op":"over","inputs":{{"fg":"pic{i}","bg":"{below}"}}}},
                "q{i}":{{"op":"path","params":{{"d":"M0 0L9 0L9 9Z"{moving}}}}},
                "b{i}":{{"op":"over","inputs":{{"fg":"q{i}","bg":"a{i}"}}}}"##
            );
            below = format!("b{i}");
        }
        let p = plan(&nodes, &below, true);
        for s in stacks(&p) {
            assert!(s.textures.len() <= MAX_PICTURES, "{}", p.describe());
        }
        let shapes: usize = stacks(&p).iter().map(|s| s.stack.as_ref().unwrap().shapes.len()).sum();
        let rasters = p.groups.iter().filter(|g| g.kind == GroupKind::Raster).count();
        assert_eq!(shapes + rasters, 60, "every path is drawn once: {}", p.describe());
        assert!(shapes >= 40, "{shapes}");
    }

    #[test]
    fn fades_and_masks_are_steps() {
        let moving = r#","position":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let nodes = pile(10, moving)
            + r##","f":{"op":"opacity","params":{"opacity":0.5},"inputs":{"source":"o9"}},
              "src":{"op":"path","params":{"d":"M0 0L9 0L9 9Z"}},
              "mat":{"op":"path","params":{"d":"M0 0L9 0L9 9Z"}},
              "m":{"op":"mask","inputs":{"source":"src","matte":"mat"}},
              "top":{"op":"over","inputs":{"fg":"m","bg":"f"}}"##;
        let p = plan(&nodes, "top", true);
        let s = stacks(&p);
        assert_eq!(s.len(), 1, "{}", p.describe());
        let steps = &s[0].stack.as_ref().unwrap().steps;
        assert!(matches!(steps[0], Step::Fade { end: 22, .. }), "{steps:?}");
        assert!(matches!(steps[22], Step::Layer { end: 26, .. }), "{steps:?}");
        assert!(matches!(steps[23], Step::Mask { matte: 25, end: 26, .. }), "{steps:?}");
        assert!(matches!(steps[24], Step::Shape(10)), "{steps:?}");
    }
}
