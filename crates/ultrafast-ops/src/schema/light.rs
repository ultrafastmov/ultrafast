//! Light on drawn shapes: the illustrated-film pack, looked up by name and
//! left out of the list agents read first.

use super::{OpSchema, P};

pub(super) const TONES_IN: P = (
    "tones_in",
    "enum(day|morning|golden|dusk|fire|cave|night|flat)",
    "",
    "the mood its `tones` were mixed for: under another each of them changes as a color does; left out, they stay the same in every mood",
);

/// How a path takes the light it is under.
pub(super) const UNDER_LIGHT: &[P] = &[
    (
        "tones",
        "text",
        "",
        "under `toon`: its own base, shade and lit colors instead of the mood's, \"#a5543d #62304a #ffaa6e\"",
    ),
    TONES_IN,
    (
        "warm_shade",
        "bool",
        "false",
        "under `toon`: its shade turns no further than a warm brown (gold, brass, straw, bread), where a yellow's turns to brick red on its way to the mood's violet",
    ),
    ("toon", "bool", "true", "false: no light falls on it"),
    (
        "limb",
        "text",
        "",
        "under `toon`: paths with one name are shaded as one outline, so joints show no seams",
    ),
    (
        "lit_width",
        "number",
        "the light's",
        "under `toon`: width of its lit edge px",
    ),
    (
        "shade_width",
        "number",
        "the light's",
        "under `toon`: width of its shaded edge px",
    ),
];

pub(super) const OPS: &[OpSchema] = &[
    OpSchema {
        name: "toon",
        summary: "flat light on every path and shape under it: a base, a lit edge toward the light and a shaded edge away from it, right as shapes turn; the nearest one to a shape lights it",
        ports: &["source"],
        params: &[
            (
                "kind",
                "enum(direction|point)",
                "direction",
                "light from far away, or from a point",
            ),
            (
                "angle",
                "number",
                "-120",
                "direction: where the light comes from, degrees (-90 above, 0 right)",
            ),
            ("light", "vec2", "frame center", "point: where the light is, px"),
            (
                "reach",
                "number",
                "0",
                "point: the lit edges fade out by this far from it, px; 0 = never",
            ),
            ("flicker", "number", "0", "0..1, how much the lit edges waver"),
            (
                "mood",
                "enum(day|morning|golden|dusk|fire|cave|night|flat)",
                "day",
                "how a color splits into base, lit and shade",
            ),
            (
                "mood_b",
                "enum(day|morning|golden|dusk|fire|cave|night|flat)",
                "day",
                "the mood `mood_mix` blends toward",
            ),
            ("mood_mix", "number", "0", "0 = mood, 1 = mood_b; animate it to relight"),
            (
                "lit_width",
                "number",
                "6.5",
                "width of lit edges px, in each shape's own space",
            ),
            ("shade_width", "number", "12", "width of shaded edges px"),
            ("lit", "number", "1", "0..1, strength of the lit edges"),
            ("shade", "number", "1", "0..1, strength of the shaded edges"),
        ],
        extra: &[],
        items: &[],
    },
    OpSchema {
        name: "relight",
        summary: "everything under it fades toward a color, as a scene does at night; its darks and lights stay apart",
        ports: &["source"],
        params: &[
            ("color", "color", "#1c2456", "the color it fades toward"),
            (
                "amount",
                "number",
                "0.5",
                "0 = as it was, 1 = all that color; animate it",
            ),
        ],
        extra: &[],
        items: &[],
    },
    OpSchema {
        name: "light_pool",
        summary: "light on the ground in flat bands, brightest in the middle",
        ports: &[],
        params: &[
            ("center", "vec2", "frame center", "its middle px"),
            ("radius", "number", "400", "its outer edge px"),
            ("steps", "number", "5", "bands, 1..16"),
            (
                "squash",
                "number",
                "0.31",
                "height over width: 1 a circle, less lies flatter on the ground",
            ),
            (
                "color",
                "color",
                "#ff9a4a",
                "the light's color; its alpha is the middle's strength",
            ),
            ("flicker", "number", "0", "0..1, how much its size wavers"),
        ],
        extra: &[],
        items: &[],
    },
    OpSchema {
        name: "cast_shadow",
        summary: "the flat shadow its source casts on the ground (the shadow alone: lay it under the source)",
        ports: &["source"],
        params: &[
            (
                "foot",
                "vec2",
                "[w/2, 0.8h]",
                "where the source stands px: the shadow starts there",
            ),
            (
                "light",
                "vec2",
                "[w/4, 0.6h]",
                "the light on screen px: the shadow falls away from it",
            ),
            ("length", "number", "0.5", "shadow length over the source's height"),
            ("color", "color", "#1b0d2080", "shadow color, its alpha the strength"),
        ],
        extra: &[],
        items: &[],
    },
];
