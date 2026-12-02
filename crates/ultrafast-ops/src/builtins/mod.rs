//! Built-in components: common effects expressed as ultrafast graphs, available
//! to every document by op name (a document's own component of the same
//! name wins). They expand like any component, so they fuse with the rest
//! of the graph and stay fully editable when copied into a document.

use std::sync::OnceLock;
use ultrafast_graph::{Component, Document};

/// Every built-in: its name, what it does (one line, for the op vocabulary)
/// and its graph.
const SOURCES: &[(&str, &str, &str)] = &[
    (
        "drop_shadow",
        "soft shadow under the source (color, opacity, offset, radius)",
        include_str!("drop_shadow.json"),
    ),
    ("glow", "soft colored glow around the source", include_str!("glow.json")),
    (
        "vignette",
        "darkened edges (inner, outer colors)",
        include_str!("vignette.json"),
    ),
    (
        "stroke_outline",
        "solid outline around the source's shape (color, width px)",
        include_str!("stroke_outline.json"),
    ),
    (
        "bloom",
        "light bleeding from bright areas (threshold, radius, intensity, wide)",
        include_str!("bloom.json"),
    ),
    ("grain", "animated film grain (amount)", include_str!("grain.json")),
    (
        "aberration",
        "chromatic fringes toward the edges",
        include_str!("aberration.json"),
    ),
    (
        "repeater",
        "count copies, each moved by (dx, dy), turned by rotate degrees and scaled by scale about (cx, cy), fading by fade: trails, radial arrays, tunnels",
        include_str!("repeater.json"),
    ),
    (
        "chroma_key",
        "keys out a green (or any) screen: key color r, g, b (sRGB 0..1), tolerance, softness, spill",
        include_str!("chroma_key.json"),
    ),
    (
        "halftone",
        "riso halftone dots of one ink (cell, angle, r, g, b): sized by the source's coverage, or with tone 1 by how dark it is (to screen footage)",
        include_str!("halftone.json"),
    ),
    (
        "glitch",
        "digital glitch: slices, offsets, color splits",
        include_str!("glitch.json"),
    ),
    (
        "crt",
        "CRT screen: curvature, scanlines, aperture grille",
        include_str!("crt.json"),
    ),
    (
        "dot_matrix",
        "LED dot-matrix resampling",
        include_str!("dot_matrix.json"),
    ),
    (
        "glass_pane",
        "frosted, refracting glass pane over what is beneath",
        include_str!("glass_pane.json"),
    ),
    (
        "marble",
        "flowing marble/ink generator (half resolution by default)",
        include_str!("marble.json"),
    ),
    (
        "starfield",
        "drifting starfield generator",
        include_str!("starfield.json"),
    ),
    (
        "grade",
        "color grade looks 0..4 (look, amount)",
        include_str!("grade.json"),
    ),
    (
        "lens_flare",
        "lens flare from a light at (x, y)",
        include_str!("lens_flare.json"),
    ),
    (
        "light_leak",
        "warm film light leaks drifting over the frame",
        include_str!("light_leak.json"),
    ),
    (
        "film_look",
        "lens and film over the source: red halation, a hair of softness, grit, lifted blacks, grade, fringes, vignette, grain (hides the tells of plain 3D)",
        include_str!("film_look.json"),
    ),
    (
        "engrave",
        "copperplate engraving: tone to hatching, contours inked, dark backdrop left as paper (spacing, backdrop, ink_*, paper_*)",
        include_str!("engrave.json"),
    ),
];

/// One line on what a built-in does, for the op vocabulary.
pub fn summary(name: &str) -> &'static str {
    SOURCES
        .iter()
        .find(|(n, ..)| *n == name)
        .map_or("built-in component", |(_, s, _)| s)
}

pub fn components() -> &'static [(String, Component)] {
    static C: OnceLock<Vec<(String, Component)>> = OnceLock::new();
    C.get_or_init(|| {
        SOURCES
            .iter()
            .map(|(name, _, src)| {
                (
                    name.to_string(),
                    serde_json::from_str(src).expect("built-in component parses"),
                )
            })
            .collect()
    })
}

/// Whether `doc` uses a built-in it does not define itself.
pub fn used_by(doc: &Document) -> bool {
    let uses = |nodes: &std::collections::BTreeMap<String, ultrafast_graph::Node>| {
        nodes
            .values()
            .any(|n| components().iter().any(|(name, _)| *name == n.op) && !doc.components.contains_key(&n.op))
    };
    uses(&doc.nodes) || doc.components.values().any(|c| uses(&c.nodes))
}

/// `doc` with the built-ins it uses added to its components.
pub fn with_builtins(doc: &Document) -> Document {
    let mut d = doc.clone();
    for (name, c) in components() {
        d.components.entry(name.clone()).or_insert_with(|| c.clone());
    }
    d
}
