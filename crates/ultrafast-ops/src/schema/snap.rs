//! Things that stay where they touch.

use super::{OpSchema, P};

const ENDS: &[P] = &[
    (
        "what",
        "text",
        "",
        "what is stuck: a thing (`cup`; a `transform` by its `anchor`), a point of it (`cup.handle`), a bone (`man#hand_near`) or a param that is a point (`light.center`)",
    ),
    (
        "at",
        "vec2",
        "",
        "where on it px, as it is drawn, when its name doesn't say",
    ),
    (
        "to",
        "text|number[]",
        "",
        "what it is stuck to, named the same way (shown in more than one place: the one in the same picture, else the one on top), or a place [x, y] where it is drawn",
    ),
    ("to_at", "vec2", "", "where on that, when its name doesn't say"),
    (
        "from",
        "number",
        "",
        "from when, seconds or a word cue; a hand it is stuck to gets to it by then, and brings it to where the next line puts it, so it doesn't jump",
    ),
    ("until", "number", "", "until when"),
    (
        "along",
        "number",
        "the nearest place",
        "0..1, how far along, when it is stuck to a line (a rope, an edge)",
    ),
    ("offset", "vec2", "[0,0]", "px from there"),
];

pub(super) const OPS: &[OpSchema] = &[
    OpSchema {
        name: "snap",
        summary: "things that stay where they touch, a line each: a point of one stuck to a point of another (a cup in a hand, a foot on a rung, a shadow under its owner, a camera's look on a hoof) through any camera, depth and blur; a hand that takes or leaves a thing gets there by itself, and doesn't swing while it holds; nothing reads it",
        ports: &[],
        params: &[],
        extra: &[],
        items: &[
            ENDS[0],
            ENDS[1],
            ENDS[2],
            ENDS[3],
            ENDS[4],
            ENDS[5],
            ENDS[6],
            ENDS[7],
            (
                "before",
                "number",
                "0 (an arm or leg 0.3)",
                "seconds it takes to get there, until `from` (a thing a hand takes floats there: leave it out and the hand gets to it)",
            ),
            (
                "after",
                "number",
                "0 (an arm or leg 0.3)",
                "seconds it takes to let go, from `until`",
            ),
            ("arc", "number", "0", "px it rises on its way there"),
            (
                "turn",
                "bool|number",
                "false (true when both points face a way)",
                "it turns with what it is stuck to, and by these degrees more",
            ),
            (
                "size",
                "bool",
                "false",
                "it takes the size of what it is stuck to (else it keeps the size it had when taken)",
            ),
            (
                "then",
                "enum(stay|back)",
                "stay (a limb or a param: back)",
                "let go, it stays where it was left or goes back to where it is drawn",
            ),
        ],
    },
    OpSchema {
        name: "touch",
        summary: "points that should meet, a line each: moves nothing, `check` says where and when one misses and by how many px; nothing reads it",
        ports: &[],
        params: &[],
        extra: &[],
        items: &[
            ENDS[0],
            ENDS[1],
            ENDS[2],
            ENDS[3],
            ENDS[4],
            ENDS[5],
            ENDS[6],
            ENDS[7],
            (
                "within",
                "number",
                "a hundredth of the frame's height",
                "px of the frame they may be apart",
            ),
        ],
    },
];
