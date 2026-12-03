//! Scenes, cameras and shots.

use super::OpSchema;

pub(super) const OPS: &[OpSchema] = &[
    OpSchema {
        name: "scene2d",
        summary: "a world of flat layers at different depths, listed back to front, for `camera2d` to look at",
        ports: &[],
        params: &[],
        extra: &[],
        items: &[
            ("source", "node", "", "the layer, drawn in world px (the frame at rest)"),
            (
                "parallax",
                "number",
                "1",
                "its depth: 1 the subject, below 1 farther, above 1 nearer, 0 fixed to the screen",
            ),
            (
                "mode",
                "enum(normal|multiply|screen|overlay|darken|lighten|color_dodge|color_burn|hard_light|soft_light|difference|exclusion|hue|saturation|color|luminosity|add|subtract|divide)",
                "normal",
                "how it blends with the layers behind it",
            ),
        ],
    },
    OpSchema {
        name: "camera2d",
        summary: "a camera over a `scene2d`: layers slide and zoom by their depth, paths stay sharp, shaders follow; a cut-in is one more camera on the same scene",
        ports: &["scene"],
        params: &[
            (
                "look",
                "vec2",
                "frame center",
                "the world point at the frame's center px",
            ),
            ("zoom", "number", "1", "keys of it move by ratio, so a push feels even"),
            ("roll", "number", "0", "degrees"),
            ("drift", "number", "0", "slow wander px, keeps a still shot alive"),
            (
                "shake",
                "number",
                "0",
                "handheld or impact shake px; animate it down to 0",
            ),
            ("seed", "number", "1", "another drift and shake"),
            (
                "haze",
                "color",
                "",
                "air: layers farther than the subject fade toward it",
            ),
            ("haze_amount", "number", "0.35", "0..1, how far the farthest fades"),
            ("focus", "number", "1", "the depth that is sharp"),
            ("aperture", "number", "0", "blur px per unit of depth away from `focus`"),
        ],
        extra: &[],
        items: &[],
    },
    OpSchema {
        name: "sequence",
        summary: "shots one after another, each on a clock that starts at 0: moving a shot moves all of it, sounds too; cuts land on whole frames",
        ports: &[],
        params: &[],
        extra: &[],
        items: &[
            ("source", "node", "", "what the shot shows"),
            (
                "start",
                "number",
                "where the shot before it ends",
                "seconds, or a word cue; the shot before it ends here",
            ),
            (
                "duration",
                "number",
                "",
                "seconds; without it the shot lasts until the next one",
            ),
            (
                "end",
                "number",
                "",
                "in place of `duration`: when it ends, seconds or a word cue",
            ),
            ("from", "number", "0", "what its own clock reads when it starts"),
            ("speed", "number", "1", "how fast its clock runs"),
            (
                "over",
                "bool",
                "false",
                "a cut-in: lies over the shot under it, which goes on",
            ),
            ("sounds", "nodes", "", "`audio` nodes that play on the shot's clock"),
            (
                "transition",
                "enum(cut|cover|crossfade|dip|wipe|push|slide|iris|zoom|dissolve|glitch|blur)",
                "cut",
                "how it takes over; `cover`: `with` passes over the cut",
            ),
            ("transition_time", "number", "0.5", "seconds the transition takes"),
            (
                "with",
                "node",
                "",
                "cover: what passes over the cut, halfway through at it",
            ),
            ("direction", "number", "0", "wipe, push, slide: degrees"),
            ("softness", "number", "", "as `transition` takes it"),
            ("color", "color", "", "as `transition` takes it"),
        ],
    },
    OpSchema {
        name: "group",
        summary: "part of a picture on its own clock: its `timing` (window, offset, speed, loop) reaches everything under it",
        ports: &["source"],
        params: &[],
        extra: &[],
        items: &[],
    },
];
