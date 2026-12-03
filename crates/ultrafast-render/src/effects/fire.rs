//! Fire: `fire`, `torch`, `smoke`, `embers`.

use super::*;

pub(super) const SHADED: &[Shaded] = &[
    Shaded {
        op: "fire",
        code: include_str!("../../shaders/effects/fire.slang"),
        args: &[
            Arg::At("position", 0.5, 0.75),
            Arg::Num("height", 1.0),
            Arg::Num("size", 1.0),
            Arg::Num("seed", 0.0),
            Arg::Rgb("color", "#ed5429"),
            Arg::Rgb("color_mid", "#ff9429"),
            Arg::Rgb("color_inner", "#ffd64d"),
            Arg::Rgb("color_core", "#fffae0"),
            Arg::Num("glow", 1.0),
            Arg::Rgb("glow_color", "#ff7333"),
            Arg::Num("lean", 0.0),
        ],
    },
    Shaded {
        op: "torch",
        code: include_str!("../../shaders/effects/torch.slang"),
        args: &[
            Arg::At("position", 0.5, 0.6),
            Arg::Num("height", 60.0),
            Arg::Num("sway", 1.0),
            Arg::Num("lean", 0.0),
            Arg::Rgb("color", "#fa7329"),
            Arg::Rgb("color_inner", "#ffc74d"),
            Arg::Rgb("color_core", "#fff7d9"),
            Arg::Num("glow", 1.0),
            Arg::Rgb("glow_color", "#ff7333"),
            Arg::Num("seed", 0.0),
        ],
    },
    Shaded {
        op: "smoke",
        code: include_str!("../../shaders/effects/smoke.slang"),
        args: &[
            Arg::At("position", 0.5, 0.7),
            Arg::Num("size", 1.0),
            Arg::Num("lean", 150.0),
            Arg::Num("rise", 430.0),
            Arg::Rgb("color", "#78578c"),
            Arg::Alpha("opacity", 0.16, "color"),
            Arg::Num("warm", 0.0),
            Arg::Rgb("warm_color", "#ffb06e"),
            Arg::Num("speed", 1.0),
            Arg::Num("seed", 0.0),
            Arg::Num("puffs", 9.0),
        ],
    },
];

pub(super) const MADE: &[Made] = &[Made {
    op: "embers",
    make: embers,
}];

/// Sparks that rise and die.
fn embers(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let s = num(n, "size", 1.0);
    let at = [0.5 * fmt.width as f64, 0.7 * fmt.height as f64];
    let v = |a: f64, b: f64| Param::Vector(vec![a, b]);
    let p = particles(
        n,
        vec![
            ("position", or(n, "position", v(at[0], at[1]))),
            ("rate", or(n, "rate", Param::Number(22.0))),
            ("seed", or(n, "seed", Param::Number(4.0))),
            ("color_start", or(n, "color", Param::Text("#fff1b0".into()))),
            ("color_end", or(n, "color_end", Param::Text("#ff5a24".into()))),
            ("life", v(0.9, 1.9)),
            ("emitter_size", v(70.0 * s, 30.0 * s)),
            ("direction", Param::Number(-90.0 + num(n, "lean", 0.0))),
            ("spread", Param::Number(28.0)),
            ("speed", v(90.0 * s, 230.0 * s)),
            ("gravity", v(0.0, -40.0 * s)),
            ("drag", Param::Number(0.7)),
            ("size", v(5.5 * s, 1.5 * s)),
            ("size_jitter", Param::Number(0.4)),
            ("fade_in", Param::Number(0.05)),
            ("fade_out", Param::Number(0.5)),
            ("blend", Param::Text("add".into())),
            ("emit_start", Param::Number(-2.0)),
        ],
    );
    Ok(one(id, p))
}
