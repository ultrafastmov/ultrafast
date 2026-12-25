//! Water and air: `water`, `mist`, `steam`.

use super::*;

pub(super) const SHADED: &[Shaded] = &[
    Shaded {
        op: "water",
        code: include_str!("../../shaders/effects/water.slang"),
        args: &[
            Arg::High("horizon", 0.5),
            Arg::Rgb("color", "#7fb6c8"),
            Arg::Rgb("color_near", "#2c6a8c"),
            Arg::Rgb("light", "#e8f6f4"),
            Arg::Rgb("dark", "#1d4a6b"),
            Arg::Num("chop", 1.0),
            Arg::Num("flow", 30.0),
            Arg::Num("view", 60.0),
            Arg::Num("sparkle", 0.85),
            Arg::Num("seed", 0.0),
            Arg::Num("sun_x", 0.0),
            Arg::Num("sun_width", 0.0),
        ],
        within: |u| band(u[0] - 2.0, 1e6),
    },
    Shaded {
        op: "mist",
        code: include_str!("../../shaders/effects/mist.slang"),
        args: &[
            Arg::High("top", 0.5),
            Arg::High("bottom", 0.8),
            Arg::Rgb("color", "#9fb8c8"),
            Arg::Alpha("opacity", 0.25, "color"),
            Arg::Num("speed", 18.0),
            Arg::Num("steps", 3.0),
            Arg::Num("seed", 0.0),
        ],
        within: |u| band(u[0], u[1].max(u[0] + 1.0)),
    },
    Shaded {
        op: "steam",
        code: include_str!("../../shaders/effects/smoke.slang"),
        args: &[
            Arg::At("position", 0.5, 0.6),
            Arg::Num("size", 0.5),
            Arg::Num("lean", 40.0),
            Arg::Num("rise", 300.0),
            Arg::Rgb("color", "#fff6ea"),
            Arg::Alpha("opacity", 0.3, "color"),
            Arg::Num("warm", 0.0),
            Arg::Rgb("warm_color", "#ffd9a0"),
            Arg::Num("speed", 1.3),
            Arg::Num("seed", 0.0),
            Arg::Num("puffs", 7.0),
        ],
        within: super::fire::smoke_within,
    },
];
