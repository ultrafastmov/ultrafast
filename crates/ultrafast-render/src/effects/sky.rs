//! Skies: `sky`, `clouds`, `stars`, `moon`, `milky_way`, `aurora`.

use super::*;

pub(super) const SHADED: &[Shaded] = &[
    Shaded {
        op: "clouds",
        code: include_str!("../../shaders/effects/clouds.slang"),
        args: &[
            Arg::High("top", 0.06),
            Arg::High("bottom", 0.3),
            Arg::Num("size", 1.0),
            Arg::Num("density", 0.6),
            Arg::Num("speed", 12.0),
            Arg::Rgb("color", "#fffaf2"),
            Arg::Rgb("shade", "#d9cfe0"),
            Arg::Alpha("opacity", 0.95, "color"),
            Arg::Num("seed", 1.0),
            Arg::Num("shade_width", 1.0),
        ],
        within: |u| {
            band(
                u[0] - 416.0 * u[2].max(0.05),
                u[1].max(u[0] + 1.0) + 260.0 * u[2].max(0.05),
            )
        },
    },
    Shaded {
        op: "stars",
        code: include_str!("../../shaders/effects/stars.slang"),
        args: &[
            Arg::Num("opacity", 1.0),
            Arg::Num("density", 1.0),
            Arg::Num("size", 1.0),
            Arg::Num("twinkle", 0.6),
            Arg::Num("turn", 0.0),
            Arg::At("pole", 0.5, -0.8),
            Arg::Num("horizon", 0.0),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
    Shaded {
        op: "moon",
        code: include_str!("../../shaders/effects/moon.slang"),
        args: &[
            Arg::At("center", 0.25, 0.2),
            Arg::Num("radius", 40.0),
            Arg::Num("phase", 0.0),
            Arg::Num("tilt", -20.0),
            Arg::Rgb("color", "#faecd0"),
            Arg::Num("halo", 1.0),
            Arg::Alpha("opacity", 1.0, "color"),
        ],
        within: |u| {
            let r = 3.3 * u[2].max(0.0) + 2.0;
            around(u, [-r, -r, r, r])
        },
    },
    Shaded {
        op: "milky_way",
        code: include_str!("../../shaders/effects/milky_way.slang"),
        args: &[
            Arg::At("center", 0.62, 0.12),
            Arg::Num("angle", 31.0),
            Arg::Num("width", 170.0),
            Arg::Num("strength", 1.0),
            Arg::Rgb("color", "#463c78"),
            Arg::Rgb("color_bright", "#aa96c8"),
            Arg::Num("horizon", 0.0),
            Arg::Num("turn", 0.0),
            Arg::At("pole", 0.5, -0.8),
        ],
        within: anywhere,
    },
    Shaded {
        op: "aurora",
        code: include_str!("../../shaders/effects/aurora.slang"),
        args: &[
            Arg::High("y", 0.35),
            Arg::Num("height", 170.0),
            Arg::Num("strength", 1.0),
            Arg::Num("speed", 1.0),
            Arg::Rgb("color", "#6effbe"),
            Arg::Rgb("color_mid", "#3cd6c4"),
            Arg::Rgb("color_top", "#8c64e2"),
            Arg::Num("steps", 6.0),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
];

pub(super) const MADE: &[Made] = &[Made { op: "sky", make: sky }];

/// Colors of a sky: (k, color) from the top of the frame (0) to the horizon
/// (1) and a little past it, each easing into the next.
type Stops = &'static [(f64, &'static str)];

pub(crate) const PALETTES: &[(&str, Stops)] = &[
    (
        "day",
        &[(0.0, "#3b86c8"), (0.6, "#7dbbe0"), (0.95, "#cfe6e6"), (1.05, "#f4ecd2")],
    ),
    (
        "morning",
        &[(0.0, "#4f7fc4"), (0.45, "#8fb4e0"), (0.8, "#f3cdb4"), (1.04, "#fff0cf")],
    ),
    (
        "dawn",
        &[
            (0.0, "#2a3a7a"),
            (0.45, "#5a6fae"),
            (0.75, "#e3a0a0"),
            (0.92, "#ffc58e"),
            (1.04, "#fff0c4"),
        ],
    ),
    (
        "predawn",
        &[
            (0.0, "#0f1236"),
            (0.5, "#232a5e"),
            (0.82, "#4b4880"),
            (0.95, "#8a6a92"),
            (1.04, "#d39a8e"),
        ],
    ),
    (
        "sunset",
        &[
            (0.0, "#261c5a"),
            (0.38, "#603284"),
            (0.62, "#b84c88"),
            (0.8, "#ef766e"),
            (0.93, "#ffae68"),
            (1.03, "#ffe09e"),
        ],
    ),
    (
        "dusk",
        &[
            (0.0, "#1a1440"),
            (0.45, "#3b2366"),
            (0.75, "#7a3a78"),
            (0.95, "#c4607a"),
            (1.05, "#e88f7c"),
        ],
    ),
    ("night", &[(0.0, "#0c081e"), (0.9, "#1b1038"), (1.05, "#34204f")]),
    ("deep_night", &[(0.0, "#07051a"), (0.8, "#120c2c"), (1.05, "#1f1438")]),
    (
        "winter_night",
        &[(0.0, "#060824"), (0.55, "#0e1440"), (0.9, "#1b2560"), (1.0, "#2c3a78")],
    ),
    (
        "winter_day",
        &[(0.0, "#7fa4cf"), (0.4, "#a8c4e0"), (0.75, "#d2e2ee"), (1.0, "#f2ead8")],
    ),
    (
        "city_night",
        &[(0.0, "#0d0b22"), (0.6, "#2a1f45"), (0.9, "#6a3f5a"), (1.04, "#b9705c")],
    ),
    ("overcast", &[(0.0, "#7c8b9c"), (0.6, "#9fb0bc"), (1.0, "#c8d2d4")]),
    ("storm", &[(0.0, "#3a4466"), (0.5, "#566082"), (1.0, "#8d97b1")]),
];

const STOPS: usize = 8;

/// Colors at the shader's eight places (linear light).
fn sampled(stops: &[(f64, [f64; 4])]) -> [[f64; 3]; STOPS] {
    let lin = |c: &[f64; 4]| [0, 1, 2].map(|i| ops::srgb_to_linear(c[i]));
    std::array::from_fn(|i| {
        let k = 1.05 * i as f64 / (STOPS - 1) as f64;
        let mut c = lin(&stops[0].1);
        for w in stops.windows(2) {
            let u = ((k - w[0].0) / (w[1].0 - w[0].0).max(1e-9)).clamp(0.0, 1.0);
            let u = u * u * (3.0 - 2.0 * u);
            let to = lin(&w[1].1);
            c = std::array::from_fn(|j| c[j] + (to[j] - c[j]) * u);
        }
        c
    })
}

fn palette(name: &str) -> Option<[[f64; 3]; STOPS]> {
    let stops = PALETTES.iter().find(|(n, _)| *n == name)?.1;
    let stops: Vec<_> = stops
        .iter()
        .map(|(k, c)| (*k, ops::parse_hex(c).expect("palette color")))
        .collect();
    Some(sampled(&stops))
}

/// Colors of one's own, top to horizon, evenly apart.
fn own(text: &str) -> Option<[[f64; 3]; STOPS]> {
    let colors: Option<Vec<_>> = text
        .split([' ', ','])
        .filter(|s| !s.is_empty())
        .map(ops::parse_hex)
        .collect();
    let colors = colors.filter(|c| !c.is_empty())?;
    let last = (colors.len() - 1).max(1) as f64;
    let stops: Vec<_> = colors.iter().enumerate().map(|(i, c)| (i as f64 / last, *c)).collect();
    Some(sampled(&stops))
}

fn sky(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let of = |key: &str, default: [[f64; 3]; STOPS]| match ops::text(n, key) {
        None => Ok(default),
        Some(name) => palette(name).ok_or_else(|| {
            let names: Vec<&str> = PALETTES.iter().map(|(n, _)| *n).collect();
            format!("unknown {key} `{name}` ({})", names.join(" | "))
        }),
    };
    let mut a = of("palette", palette("day").expect("day"))?;
    if let Some(text) = ops::text(n, "colors").filter(|t| !t.trim().is_empty()) {
        a = own(text).ok_or_else(|| format!("colors `{text}`: hex colors, top to horizon, with spaces between"))?;
    }
    let b = of("palette_b", a)?;
    let h = fmt.height as f64;
    let mix = Value::of(n, "mix", &[0.0]);
    let horizon = Value::of(n, "horizon", &[0.62 * h]);
    let sun = Value::of(n, "sun", &[0.7 * fmt.width as f64, 0.45 * h]);
    let radius = Value::of(n, "sun_radius", &[0.0]);
    let grain = Value::of(n, "grain", &[0.02]);
    let core = Color::of(n, "sun_color", "#fff8e2");
    let glow = Color::of(n, "sun_glow", "#ffd292");
    let moves =
        [&mix, &horizon, &sun, &radius, &grain].iter().any(|v| v.animated()) || core.animated() || glow.animated();
    let values = move |t: f64| {
        let m = mix.num(t).clamp(0.0, 1.0);
        let mut out: Vec<f64> = (0..STOPS)
            .map(|i| {
                let c: [f64; 3] = std::array::from_fn(|j| crate::light::to_srgb(a[i][j] + (b[i][j] - a[i][j]) * m));
                packed([c[0], c[1], c[2], 1.0])
            })
            .collect();
        let s = sun.at(t);
        out.extend([horizon.num(t), s[0], s[1], radius.num(t)]);
        out.extend([packed(core.at(t)), packed(glow.at(t)), grain.num(t)]);
        out
    };
    let code = include_str!("../../shaders/effects/sky.slang");
    Ok(one(id, shader_of(n, code, moves, STOPS + 7, values)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_are_the_listed_ones() {
        let vocab = crate::schema::vocabulary();
        let sky = vocab.as_array().unwrap().iter().find(|o| o["op"] == "sky").unwrap();
        let names: Vec<&str> = PALETTES.iter().map(|(n, _)| *n).collect();
        for p in ["palette", "palette_b"] {
            let of = sky["params"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["name"] == p)
                .unwrap();
            assert_eq!(of["type"], format!("enum({})", names.join("|")), "{p}");
        }
    }

    #[test]
    fn a_sky_goes_from_one_palette_to_another() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":4},"output":"s","nodes":{
            "s":{"op":"sky","params":{"palette":"day","palette_b":"night","mix":{"keys":[[0,0],[2,1]]}}},
            "own":{"op":"sky","params":{"colors":"#ff0000 #0000ff"}},"bad":{"op":"sky","params":{"palette":"noon"}}}}"##,
        )
        .unwrap();
        let (d, problems) = expand(&doc);
        assert_eq!(problems.len(), 1);
        assert!(problems[0].1.contains("day | morning"), "{problems:?}");
        let s = &d.nodes["s"];
        let top = |t: f64| s.params["u0"].eval(t).unwrap()[0] as u32;
        assert_eq!((top(0.0), top(2.0)), (0x3b86c8, 0x0c081e));
        let own = |k: &str| d.nodes["own"].params[k].eval(0.0).unwrap()[0] as u32;
        assert_eq!((own("u0"), own("u7")), (0xff0000, 0x0000ff));
    }
}
