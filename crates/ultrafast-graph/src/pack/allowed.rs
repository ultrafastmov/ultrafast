//! What packs may use, and nothing else: the ops that draw from numbers,
//! colors and shapes alone, and the settings of theirs that may hold words.
//! An op or a setting that isn't here is refused. So one that is added to
//! ultrafast later is refused too, until someone has looked at it and put it
//! on the list.

use std::collections::BTreeSet;

/// What the words in a setting must be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Words {
    /// Colors: `#aabbcc`, several of them, or each at its place
    /// (`0:#fff, 1:#000`).
    Color,
    /// A plain word or a few (modes, palettes): nothing that a path or an
    /// address is made of.
    Word,
    /// The name of a thing of the scene, or of a point or a bone of it
    /// (`log`, `log.grip`, `man#hand_near`), or a plain word. (Only in the
    /// items of figures, which read no files.)
    Name,
    /// The commands of a path.
    Path,
    /// The commands of paths to morph through, `|` between them.
    Paths,
    /// Letters that are drawn, of those the fonts that come with ultrafast
    /// have: others would have a font looked for, or fetched.
    Letters,
    /// A font that comes with ultrafast: another one would be looked for,
    /// or fetched.
    Font,
    /// Nothing: it names a file, and only the film may do that.
    FilmsOwn,
    /// Nothing: it takes numbers.
    Nothing,
}

const FONTS: &[&str] = &[
    "",
    "ultrafast:sans",
    "ultrafast:mono",
    "ultrafast:serif",
    "ultrafast:display",
    "ultrafast:wide",
];

impl Words {
    /// Whether `s` is such words.
    pub fn fit(self, s: &str) -> bool {
        match self {
            Words::Color => s.split([' ', ',']).all(is_color_at),
            Words::Word => s.len() <= 200 && s.chars().all(|c| c.is_ascii_alphanumeric() || "_ ,#+-".contains(c)),
            Words::Name => Words::Word.fit(s) || is_name_of_a_thing(s),
            Words::Path => {
                s.chars()
                    .all(|c| "MmLlHhVvCcSsQqTtAaZz0123456789eE+-., \n\r\t".contains(c))
                    && crate::path_text::largest_number(s) <= super::rules::MOST_NUMBER
            }
            Words::Paths => s.split('|').all(|p| Words::Path.fit(p)),
            Words::Letters => s.chars().all(is_letter),
            Words::Font => FONTS.contains(&s),
            Words::FilmsOwn | Words::Nothing => s.is_empty(),
        }
    }

    /// What they must be, as a message says it.
    pub fn needs(self) -> &'static str {
        match self {
            Words::Color => "it may hold colors (#aabbcc) and nothing else",
            Words::Word => "it may hold a plain word and nothing else",
            Words::Name => {
                "it may hold a plain word, or the name of a thing (log.grip, man#hand_near), and nothing else"
            }
            Words::Path => "it may hold a path's commands, with numbers up to 1,000,000, and nothing else",
            Words::Paths => {
                "it may hold paths' commands, `|` between them, with numbers up to 1,000,000, and nothing else"
            }
            Words::Letters => "it may hold plain letters and nothing else (no styling, no emoji)",
            Words::Font => {
                "names a font that doesn't come with ultrafast: only those that do (ultrafast:sans, mono, serif, \
                            display, wide) may be named, or a setting with no default, for the film to name one"
            }
            Words::FilmsOwn => "names a file: packs read none. Let a setting with no default name it",
            Words::Nothing => "may hold no words",
        }
    }
}

/// `#aabbcc`, or `0.5:#aabbcc`, or nothing.
fn is_color_at(s: &str) -> bool {
    let color = match s.split_once(':') {
        Some((at, color)) if !at.is_empty() && at.chars().all(|c| c.is_ascii_digit() || c == '.') => color,
        Some(_) => return false,
        None => s,
    };
    color.is_empty()
        || color
            .strip_prefix('#')
            .is_some_and(|h| matches!(h.len(), 3 | 4 | 6 | 8) && h.chars().all(|c| c.is_ascii_hexdigit()))
}

/// `thing`, `thing.point` or `thing#bone`: plain names, with one `.` or `#`
/// between two, and nothing that could be a file.
fn is_name_of_a_thing(s: &str) -> bool {
    let plain =
        |n: &str| !n.is_empty() && n.len() <= 48 && n.chars().all(|c| c.is_ascii_alphanumeric() || "_-".contains(c));
    let parts: Vec<&str> = s.split(['.', '#']).collect();
    let last = parts.last().unwrap_or(&"").to_ascii_lowercase();
    let file = FILES.contains(&last.as_str());
    (1..=3).contains(&parts.len()) && parts.iter().all(|n| plain(n)) && !(file && s.contains('.'))
}

/// Endings of files: no point of a thing is called so.
const FILES: &[&str] = &[
    "ttf", "otf", "ttc", "otc", "woff", "woff2", "dfont", "json", "png", "jpg", "jpeg", "webp", "gif", "svg", "mp4",
    "mov", "webm", "mkv", "wav", "mp3", "ogg", "flac", "aac", "m4a", "glb", "gltf", "obj", "cube", "srt", "vtt", "txt",
    "pdf", "exe", "dll", "so", "sh",
];

/// A letter that the fonts that come with ultrafast have, and that styles
/// nothing.
fn is_letter(c: char) -> bool {
    match c {
        '{' | '}' => false,
        '\n' | ' '..='~' => true,
        '\u{a1}'..='\u{17f}' => true,
        '\u{2010}'..='\u{2015}' | '\u{2018}'..='\u{201e}' | '\u{2022}' | '\u{2026}' | '\u{20ac}' => true,
        _ => false,
    }
}

/// Ops whose items packs may give, with plain words in them.
pub const WITH_ITEMS: &[&str] = &["hand", "rig", "scene2d"];

/// The ops packs may use, each with its settings that may hold words:
/// C colors, W a word, P a path, M paths to morph through, T letters, F a
/// font, X a file of the film's.
/// (A test keeps this to what ops really have.)
pub const OPS: &[(&str, &str)] = &[
    ("aberration", ""),
    ("adjust", ""),
    ("aurora", "color:C color_mid:C color_top:C"),
    ("blend", "mode:W space:W"),
    (
        "block",
        "accent:C align:W author:T color:C colors:C cta:T display_font:F ink:C kicker:T kind:W label:T labels:T logo:X mono_font:F muted:C name:T number:T number_font:F prefix:T quote:T role:T subtitle:T suffix:T tagline:T text_font:F title:T title_font:F",
    ),
    ("bloom", ""),
    ("blur", ""),
    ("breath", "color:C"),
    ("camera2d", "haze:C"),
    ("cast_shadow", "color:C"),
    ("checker", "a:C b:C"),
    ("chroma_key", ""),
    ("clouds", "color:C shade:C"),
    ("color_matrix", ""),
    ("composite", "operator:W"),
    ("corner_pin", ""),
    ("crop", ""),
    ("crt", ""),
    ("displace", ""),
    ("dot_matrix", ""),
    ("drip_curtain", "color:C d:P"),
    ("drop_shadow", "color:C"),
    ("embers", "color:C color_end:C"),
    ("engrave", ""),
    ("film_look", "vignette:C"),
    ("fire", "color:C color_core:C color_inner:C color_mid:C glow_color:C"),
    ("frost", "color:C"),
    ("glass_pane", ""),
    ("glitch", ""),
    ("glow", ""),
    ("grade", ""),
    ("gradient", "a:C b:C kind:W space:W stops:C"),
    ("grain", ""),
    ("group", ""),
    ("halftone", ""),
    (
        "hand",
        "cuff:C in_front:W layer:W limb:W line:C nail:C point:W pose:W side:W skin:C sleeve:C tones:C tones_in:W",
    ),
    ("image", "fit:W space:W src:X"),
    ("instances", "along:P colors:C inside:P"),
    ("invert", ""),
    ("lens_flare", ""),
    ("levels", ""),
    ("light_leak", ""),
    ("light_pool", "color:C"),
    ("lightning", "color:C glow_color:C"),
    ("marble", ""),
    ("mask", "mode:W"),
    ("milky_way", "color:C color_bright:C"),
    ("mist", "color:C"),
    ("mix", ""),
    ("moon", "color:C"),
    ("noise", "a:C b:C"),
    ("opacity", ""),
    ("over", "space:W"),
    (
        "particles",
        "blend:W box:W color_end:C color_start:C emitter:P landing:W shape:W",
    ),
    (
        "path",
        "cap:W color:C d:P fill_rule:W join:W kind:W limb:W mix:M stroke_color:C texture:W texture_color:C to:M tones:C tones_in:W",
    ),
    ("rain", "color:C"),
    ("relight", "color:C"),
    ("repeater", ""),
    ("rig", "elbows:W gait:W view:W"),
    ("ripples", "color:C"),
    ("scene2d", ""),
    ("shape", "color:C kind:W limb:W tones:C tones_in:W"),
    ("sky", "colors:C palette:W palette_b:W sun_color:C sun_glow:C"),
    ("smoke", "color:C warm_color:C"),
    ("snowfall", "color:C"),
    ("solid", "color:C"),
    ("spindrift", "color:C"),
    ("splashes", "color:C"),
    ("starfield", ""),
    ("stars", ""),
    ("steam", "color:C warm_color:C"),
    ("stroke_outline", "color:C"),
    (
        "text",
        "align:W cap:W color:C em_color:C em_font:F em_highlight:C em_style:W em_underline_color:C features:W fill_rule:W font:F join:W on_path:P prefix:T scramble_chars:T stagger_order:W style:W suffix:T text:T thousands:T valign:W variations:W",
    ),
    ("threshold", ""),
    ("tile", ""),
    ("tint", "dark:C light:C"),
    ("toon", "kind:W mood:W mood_b:W"),
    ("torch", "color:C color_core:C color_inner:C glow_color:C"),
    ("transform", ""),
    ("twirl", ""),
    ("vignette", "inner:C outer:C"),
    ("water", "color:C color_near:C dark:C light:C"),
    ("wave", ""),
];

/// Whether packs may use an op.
pub fn op(name: &str) -> bool {
    OPS.iter().any(|(op, _)| *op == name)
}

/// What words an op's setting may hold.
pub fn words(name: &str, key: &str) -> Words {
    let of = OPS.iter().find(|(op, _)| *op == name).map_or("", |(_, w)| w);
    let kind = of.split(' ').filter_map(|w| w.split_once(':')).find(|(k, _)| *k == key);
    match kind.map(|(_, kind)| kind) {
        Some("C") => Words::Color,
        Some("W") => Words::Word,
        Some("P") => Words::Path,
        Some("M") => Words::Paths,
        Some("T") => Words::Letters,
        Some("F") => Words::Font,
        Some("X") => Words::FilmsOwn,
        _ => Words::Nothing,
    }
}

/// What the words at several places must be: all of it.
pub fn misfit(kinds: &BTreeSet<Words>, s: &str) -> Option<Words> {
    kinds.iter().copied().find(|k| !k.fit(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever a path or an address could look like, on any system.
    const PATHS: &[&str] = &[
        "/etc/passwd",
        "../secret.ttf",
        "./x.otf",
        "~/x.ttc",
        "x.ttf",
        "C:\\Windows\\Fonts\\x.ttf",
        "C:x.ttf",
        "\\\\server\\share\\x.ttf",
        "//server/share/x.ttf",
        "file:///etc/x.ttf",
        "https://example.com/x.ttf",
        "data:font/ttf;base64,AA",
        "gs://b/x.ttf#1",
        "Inter, /any/x.ttf",
        "'Inter', '/any/x.ttf'",
        "\"/any/x.ttf\"",
        "%2Fetc%2Fx.ttf",
        "\u{2215}etc\u{2215}x.ttf",
        "x\0.ttf",
        "$HOME/x.ttf",
        "%APPDATA%\\x.ttf",
        "Inter",
        "Noto Sans",
    ];

    #[test]
    fn no_words_are_a_path_an_address_or_a_font_to_fetch() {
        for kind in [Words::Color, Words::Font, Words::FilmsOwn, Words::Nothing] {
            for p in PATHS {
                assert!(!kind.fit(p), "{kind:?}: {p}");
            }
        }
        for p in PATHS.iter().filter(|p| !matches!(**p, "Inter" | "Noto Sans")) {
            assert!(
                !Words::Word.fit(p) && !Words::Path.fit(p) && !Words::Paths.fit(p),
                "{p}"
            );
        }
        for p in PATHS.iter().filter(|p| !matches!(**p, "Inter" | "Noto Sans")) {
            assert!(!Words::Name.fit(p), "{p}");
        }
        for not in [
            "..", ".", "a..b", "a.", ".a", "a/b", "a.b.c.d", "a.TTF", "a#b.otf", "~.x", "a.b c", "a:b", "a.b\n",
        ] {
            assert!(!Words::Name.fit(not), "{not:?}");
        }
        for name in [
            "log",
            "log.grip",
            "man#hand_near",
            "stool.top",
            "cup#handle.rim",
            "wood-pile.top",
            "pick_up",
            "",
        ] {
            assert!(Words::Name.fit(name), "{name}");
        }
        // Numbers that no drawing needs.
        for path in [
            "M0 0L1000001 0",
            "M0 0C1e30 0 5 5 0 5Z",
            "M1e7 0h1",
            "M0 0L-2e6 0",
            "m0 0 L1e999 1",
        ] {
            assert!(!Words::Path.fit(path) && !Words::Paths.fit(path), "{path}");
            assert!(!Words::Paths.fit(&format!("M0 0H9|{path}")), "{path}");
        }
        for styled in [
            "[x]{font=\"/a.ttf\"}",
            "[x]{font='Inter, /a.ttf'}",
            "{}",
            "\u{1f600}",
            "\u{4e2d}",
            "a\u{202e}b",
            "a\0",
        ] {
            assert!(!Words::Letters.fit(styled), "{styled:?}");
        }
    }

    #[test]
    fn what_drawings_hold_fits() {
        for (kind, s) in [
            (Words::Color, "#aabbcc"),
            (Words::Color, "#fff #000, #12345678"),
            (Words::Color, "0:#04081e, 0.5:#0a1638, 1:#8d4"),
            (Words::Color, ""),
            (Words::Word, "day"),
            (Words::Word, "winter_night"),
            (Words::Path, "M-10.5 0L4e-2,3z"),
            (Words::Path, "M0 0L1000000 -1e6"),
            (Words::Paths, "M0 0H10V10H0Z|M0 0H20V10H0Z | M0 0H30V10H0Z"),
            (Words::Paths, "M-10.5 0L4e-2,3z"),
            (
                Words::Letters,
                "Caf\u{e9}, \u{20ac}5 \u{2014} \u{201c}hi\u{201d} 50% [x]",
            ),
            (Words::Font, "ultrafast:sans"),
            (Words::FilmsOwn, ""),
        ] {
            assert!(kind.fit(s), "{kind:?}: {s}");
        }
    }

    /// Nothing that reads a file, runs code, sounds or is no flat picture.
    #[test]
    fn only_flat_drawings_are_on_the_list() {
        for no in [
            "shader",
            "feedback",
            "raymarch",
            "video",
            "audio",
            "svg",
            "lottie",
            "lut",
            "mesh",
            "light",
            "camera",
            "render3d",
            "pin3d",
            "swarm",
            "fluid",
            "captions",
            "code",
            "clip_camera",
            "sequence",
            "transition",
            "stack",
        ] {
            assert!(!op(no), "{no}");
        }
        let fonts = OPS.iter().flat_map(|(op, w)| w.split(' ').map(move |w| (*op, w)));
        for (op, w) in fonts.filter(|(_, w)| w.contains("font")) {
            assert!(w.ends_with(":F"), "{op} {w}");
        }
    }
}
