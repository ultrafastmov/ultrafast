//! Snow: `snowfall`, `spindrift`, `breath`, `frost`.

use super::*;

pub(super) const SHADED: &[Shaded] = &[
    Shaded {
        op: "snowfall",
        code: include_str!("../../shaders/effects/snowfall.slang"),
        args: &[
            Arg::Num("size", 6.0),
            Arg::Num("speed", 90.0),
            Arg::Num("density", 0.5),
            Arg::Num("wind", 40.0),
            Arg::Num("sway", 10.0),
            Arg::Rgb("color", "#e6eeff"),
            Arg::Alpha("opacity", 0.9, "color"),
            Arg::Num("spacing", 70.0),
            Arg::Num("softness", 0.2),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
    Shaded {
        op: "spindrift",
        code: include_str!("../../shaders/effects/spindrift.slang"),
        args: &[
            Arg::High("top", 0.65),
            Arg::High("bottom", 0.85),
            Arg::Num("speed", 420.0),
            Arg::Rgb("color", "#c8dcff"),
            Arg::Alpha("opacity", 0.5, "color"),
            Arg::Num("steps", 4.0),
            Arg::Num("seed", 0.0),
        ],
        within: |u| band(u[0], u[1].max(u[0] + 1.0) + 40.0),
    },
    Shaded {
        op: "frost",
        code: include_str!("../../shaders/effects/frost.slang"),
        args: &[
            Arg::Num("amount", 1.0),
            Arg::Num("reach", 260.0),
            Arg::Rgb("color", "#e4f0ff"),
            Arg::Alpha("opacity", 0.9, "color"),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
];

pub(super) const MADE: &[Made] = &[Made {
    op: "breath",
    make: breath,
}];

/// Steam from a mouth: soft puffs that drift up and away.
fn breath(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let s = num(n, "size", 1.0);
    let v = |a: f64, b: f64| Param::Vector(vec![a, b]);
    let color = Color::of(n, "color", "#dfe8ff");
    let opacity = num(n, "opacity", 0.44);
    let p = particles(
        n,
        vec![
            (
                "position",
                or(n, "position", v(0.5 * fmt.width as f64, 0.4 * fmt.height as f64)),
            ),
            ("direction", or(n, "direction", Param::Number(-20.0))),
            ("rate", or(n, "rate", Param::Number(7.0))),
            ("seed", or(n, "seed", Param::Number(3.0))),
            ("color_start", Param::Text(color.hex(Some(opacity)))),
            ("color_end", Param::Text(color.hex(Some(0.0)))),
            ("life", v(1.0, 1.7)),
            ("emitter_size", v(4.0 * s, 3.0 * s)),
            ("spread", Param::Number(26.0)),
            ("speed", v(18.0 * s, 40.0 * s)),
            ("gravity", v(6.0 * s, -14.0 * s)),
            ("drag", Param::Number(0.9)),
            ("size", v(6.0 * s, 24.0 * s)),
            ("size_jitter", Param::Number(0.4)),
            ("fade_in", Param::Number(0.15)),
            ("fade_out", Param::Number(0.6)),
            ("emit_start", Param::Number(-3.0)),
        ],
    );
    Ok(one(id, p))
}
