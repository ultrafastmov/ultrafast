//! Op registry: how each document op maps onto the Slang op library, which
//! image ports it has, and how its params pack into the fixed-size float
//! block the shader reads.
//!
//! Packing runs every frame for animated groups, so it is plain arithmetic
//! into a reused buffer.

use crate::OpsError;
use ultrafast_graph::{Format, Node, Nums, Param};

pub use ultrafast_geom::{Affine, parse_hex, srgb_to_linear, text};

/// How an op participates in code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// `g_<fn>(ctx, o)`: produces a color from a position.
    Gen,
    /// `g_<fn>(ctx, o, T)`: like `Gen`, sampling an external resource texture.
    GenResource,
    /// `f_<fn>(ctx, inputs..., o)`: combines inputs evaluated at the same ctx.
    Map,
    /// `w_<fn>(ctx, o)`: remaps the context its single input is evaluated in.
    Warp,
    /// Evaluates `map` at ctx, then `source` at a displaced ctx.
    Displace,
    /// Multi-tap op that must read materialized textures (blur).
    Blur,
    /// Agent-written Slang. Inputs are materialized and sampled freely.
    Custom,
    /// Vector geometry rasterized by the GPU coverage rasterizer (paths,
    /// text). Absorbs downstream transforms so geometry stays sharp.
    Raster,
    /// Scene data (meshes, lights, cameras): not an image. Consumed by
    /// `render3d`.
    Object,
    /// Renders connected 3D objects into an image.
    Render3D,
    /// Deterministic particle system drawn as sprites.
    Particles,
    /// Stateful simulation stepped once per frame (fluid, feedback):
    /// materialized, with its own persistent state textures.
    Sim,
    /// A scene the renderer draws in one go, in place of the nodes it is made
    /// of. Its inputs are the pictures it shows.
    Canvas,
}

#[derive(Debug)]
pub struct OpDef {
    /// Document op name.
    pub name: &'static str,
    /// Slang function suffix (`g_`/`f_`/`w_` + this).
    pub func: &'static str,
    pub form: Form,
    /// Image input ports, in evaluation order.
    pub ports: &'static [&'static str],
    /// Packed param floats.
    pub params: usize,
}

macro_rules! op {
    ($name:literal, $func:literal, $form:ident, [$($p:literal),*], $n:expr) => {
        OpDef { name: $name, func: $func, form: Form::$form, ports: &[$($p),*], params: $n }
    };
}

/// The op of a node that shows a scene drawn in one go. (No document may say
/// it, so [`resolve`] knows nothing of it: the renderer puts such nodes in
/// what it laid out.)
pub static CANVAS: OpDef = op!("_canvas", "_canvas", Canvas, ["*"], 0);
/// A param of such a node: nothing of what it shows ever changes.
pub const STILL: &str = "still";

/// What cuts a blurred outline to an edge again: the shader of a
/// `stroke_outline`, in the renderer's own words.
pub static EDGE: OpDef = op!("_edge", "edge", Map, ["source"], 0);

/// The ops that no document may say.
pub static HIDDEN: [&OpDef; 2] = [&CANVAS, &EDGE];

pub static OPS: &[OpDef] = &[
    op!("solid", "solid", Gen, [], 4),
    op!("gradient", "gradient_linear", Gen, [], GRADIENT_PARAMS),
    op!("gradient", "gradient_radial", Gen, [], GRADIENT_PARAMS),
    op!("gradient", "gradient_conic", Gen, [], GRADIENT_PARAMS),
    op!("shape", "shape", Gen, [], 13),
    op!("checker", "checker", Gen, [], 9),
    op!("noise", "noise", Gen, [], 14),
    op!("image", "image", GenResource, [], 10),
    op!("video", "image", GenResource, [], 10),
    op!("opacity", "opacity", Map, ["source"], 1),
    op!("over", "over", Map, ["fg", "bg"], 2),
    op!("blend", "blend", Map, ["fg", "bg"], 3),
    op!("composite", "composite", Map, ["fg", "bg"], 1),
    op!("mask", "mask", Map, ["source", "matte"], 1),
    op!("mix", "mix", Map, ["a", "b"], 1),
    op!("adjust", "adjust", Map, ["source"], 6),
    op!("levels", "levels", Map, ["source"], 5),
    op!("color_matrix", "color_matrix", Map, ["source"], 20),
    op!("lut", "lut", Map, ["source"], 3),
    op!("invert", "invert", Map, ["source"], 1),
    op!("tint", "tint", Map, ["source"], 8),
    op!("relight", "relight", Map, ["source"], 4),
    op!("threshold", "threshold", Map, ["source"], 2),
    op!("crop", "crop", Map, ["source"], 5),
    op!("transform", "transform", Warp, ["source"], 7),
    op!("corner_pin", "corner_pin", Warp, ["source"], 22),
    op!("wave", "wave", Warp, ["source"], 4),
    op!("twirl", "twirl", Warp, ["source"], 4),
    op!("tile", "tile", Warp, ["source"], 4),
    op!("displace", "displace", Displace, ["source", "map"], 2),
    op!("blur", "blur", Blur, ["source"], 4),
    op!("shader", "shader", Custom, ["in0", "in1", "in2", "in3"], 17),
    op!("path", "path", Raster, [], 5),
    op!("text", "text", Raster, [], 5),
    op!("mesh", "mesh", Object, ["texture"], 0),
    op!("light", "light", Object, [], 0),
    op!("camera", "camera", Object, [], 0),
    // Sound: mixed into exports, not part of the image graph.
    op!("audio", "audio", Object, [], 0),
    op!("render3d", "render3d", Render3D, ["*"], 0),
    op!("particles", "particles", Particles, ["sprite"], 0),
    op!("swarm", "particles", Particles, [], 0),
    op!("instances", "particles", Particles, ["source"], 0),
    op!("fluid", "fluid", Sim, ["dye", "stir"], 0),
    op!("feedback", "feedback", Sim, ["in0", "in1", "in2", "in3"], 0),
];

/// Ops whose kernel variant depends on a param.
pub fn resolve(id: &str, node: &Node) -> Result<&'static OpDef, OpsError> {
    // Only gradients pick among several kernels by param; every other op
    // name maps to exactly one definition.
    let func = match node.op.as_str() {
        "gradient" => Some(match text(node, "kind").unwrap_or("linear") {
            "linear" => "gradient_linear",
            "radial" => "gradient_radial",
            "conic" => "gradient_conic",
            other => {
                return Err(bad(id, "kind", format!("unknown gradient kind `{other}`")));
            }
        }),
        _ => None,
    };
    OPS.iter()
        .find(|d| d.name == node.op && func.is_none_or(|f| d.func == f))
        .ok_or_else(|| OpsError::UnknownOp {
            node: id.to_string(),
            op: node.op.clone(),
        })
}

/// Ports actually connected for this node. Custom shaders take any subset
/// of their ports; every other op requires all of them.
pub fn connected_ports(def: &OpDef, id: &str, node: &Node) -> Result<Vec<String>, OpsError> {
    // `*`: any input names (render3d takes any number of objects).
    if def.ports == ["*"] {
        return Ok(node.inputs.keys().cloned().collect());
    }
    let mut out = Vec::new();
    for p in def.ports {
        if node.inputs.contains_key(*p) {
            out.push(p.to_string());
        } else if !matches!(def.form, Form::Custom | Form::Object | Form::Particles | Form::Sim) {
            return Err(OpsError::MissingPort {
                node: id.to_string(),
                port: p.to_string(),
            });
        }
    }
    Ok(out)
}

/// Ops that sample an external resource texture (bound after their inputs).
pub fn uses_resource(def: &OpDef) -> bool {
    def.form == Form::GenResource || def.name == "lut"
}

/// Extra identity that changes the generated code (beyond op and wiring).
pub fn variant_key(def: &OpDef, node: &Node) -> String {
    match def.form {
        Form::Custom | Form::Sim => text(node, "code").unwrap_or("").to_string(),
        // Resource identity: kind and source. Video decoders are per node
        // (each node has its own playhead).
        Form::GenResource => format!("{}:{}", node.op, text(node, "src").unwrap_or("")),
        _ if uses_resource(def) => format!("{}:{}", node.op, text(node, "src").unwrap_or("")),
        Form::Canvas if node.params.contains_key(STILL) => STILL.to_string(),
        _ => String::new(),
    }
}

/// The input an inactive node (outside its timing window) passes through:
/// the destination of a composite, the source of an effect. Generators have
/// none and go transparent. This gives layer semantics: a layer outside its
/// window leaves what is under it untouched. `connected` is the number of
/// connected inputs (custom shaders may leave ports open).
pub fn passthrough(def: &OpDef, connected: usize) -> Option<usize> {
    // Simulations show nothing outside their window (their state holds);
    // particles neither (their input is a sprite, not a layer to show).
    if matches!(def.form, Form::Sim | Form::Particles | Form::Canvas) {
        return None;
    }
    let i = match def.name {
        "over" | "blend" | "composite" => 1,
        _ => 0,
    };
    (i < connected).then_some(i)
}

/// A shader node's `resolution` below 1: it renders at that fraction of
/// the frame size and is upscaled (for soft, expensive procedural looks).
pub fn render_scale(node: &Node) -> Option<f64> {
    if node.op != "shader" {
        return None;
    }
    let r = node.params.get("resolution")?.eval(0.0)?.first().copied()?;
    (r < 0.999).then_some(r.clamp(0.1, 1.0))
}

/// A shader that asks to be sampled under motion blur (`motion_blur:
/// true`: it moves things), instead of holding at the frame's time.
pub fn samples_motion(node: &Node) -> bool {
    matches!(node.params.get("motion_blur"), Some(Param::Bool(true)))
}

/// Ops whose output changes with time even when no param is animated.
pub fn time_varying(def: &OpDef, node: &Node) -> bool {
    def.name == "video"
        || def.name == "particles"
        || def.name == "swarm"
        || def.name == "instances"
        || def.form == Form::Sim
        || (def.form == Form::Canvas && !node.params.contains_key(STILL))
        // A shader that reads the clock animates by itself.
        || (def.name == "shader" && text(node, "code").is_some_and(|c| c.contains("time(")))
        // A rough edge that is drawn again and again.
        || (def.name == "path" && node.params.contains_key("rough") && node.params.contains_key("boil"))
        || (def.name == "image" && text(node, "src").is_some_and(|s| s.contains("{frame")))
}

/// Resolves an image-sequence path: `{frame}` or `{frame:05}` becomes the
/// frame number at local time `t` (`fps` param, default the document's).
pub fn sequence_path(src: &str, node: &Node, t: f64, doc_fps: f64) -> String {
    let Some(start) = src.find("{frame") else {
        return src.to_string();
    };
    let Some(end) = src[start..].find('}').map(|e| start + e) else {
        return src.to_string();
    };
    let fps = Packer { id: "", node, t }.num("fps", doc_fps);
    let first = Packer { id: "", node, t }.num("first_frame", 0.0);
    // Local times land a hair under a frame boundary after offsets
    // ((t - offset) * fps = 9.999999...): count those as the boundary.
    let frame = ((t * fps + 1e-6).floor() + first).max(0.0) as u64;
    let spec = &src[start + 6..end];
    let width: usize = spec
        .strip_prefix(':')
        .and_then(|w| w.trim_start_matches('0').parse().ok())
        .unwrap_or(0);
    format!("{}{:0width$}{}", &src[..start], frame, &src[end + 1..], width = width)
}

/// Source time of a `video` node at composition time `t`: the `time` param
/// if set (animate it for time remapping), else `start + t * speed`.
/// `loop` wraps at the source duration; otherwise the last frame holds.
pub fn video_time(node: &Node, t: f64, duration: f64) -> f64 {
    let p = Packer { id: "", node, t };
    let raw = if node.params.contains_key("time") {
        p.num("time", 0.0)
    } else {
        p.num("start", 0.0) + t * p.num("speed", 1.0)
    };
    let looping = matches!(node.params.get("loop"), Some(Param::Bool(true)));
    if looping && duration > 0.0 {
        raw.rem_euclid(duration)
    } else {
        raw.clamp(0.0, duration.max(0.0))
    }
}

/// Size of a resource the op samples, needed to pack placement params.
#[derive(Debug, Clone, Copy)]
pub struct ResourceInfo {
    pub width: u32,
    pub height: u32,
}

pub fn pack(
    def: &OpDef,
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    res: Option<ResourceInfo>,
    out: &mut Vec<f32>,
) -> Result<(), OpsError> {
    let start = out.len();
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let center = [w / 2.0, h / 2.0];
    let p = Packer { id, node, t };
    match def.func {
        "solid" => p.color(out, "color", [0.0, 0.0, 0.0, 1.0])?,
        "gradient_linear" | "gradient_radial" | "gradient_conic" => {
            let (a, b) = if def.func == "gradient_radial" {
                ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0])
            } else {
                ([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0])
            };
            p.gradient(out, def.func, a, b, center, h)?;
        }
        "shape" => {
            p.color(out, "color", [1.0, 1.0, 1.0, 1.0])?;
            fade(out, p.num("opacity", 1.0));
            p.vec(out, "center", &center);
            // `scale` about the center scales the size, corners and stroke.
            let sc = p.vecn("scale", &[1.0, 1.0]);
            let k = (sc[0].abs() + sc[1].abs()) / 2.0;
            let size = p.vecn("size", &[w / 4.0, w / 4.0]);
            out.extend([
                (size[0] * sc[0].abs() / 2.0) as f32,
                (size[1] * sc[1].abs() / 2.0) as f32,
            ]);
            out.push((p.num("radius", 0.0) * k) as f32);
            let ellipse = match text(node, "kind").unwrap_or("rect") {
                "rect" => false,
                "ellipse" | "circle" => true,
                other => return Err(bad(id, "kind", format!("unknown shape kind `{other}`"))),
            };
            out.push(ellipse as u8 as f32);
            p.vec(out, "softness", &[1.0]);
            out.push(p.num("rotation", 0.0).to_radians() as f32);
            out.push((p.num("stroke", 0.0) * k) as f32);
        }
        "checker" => {
            p.color(out, "a", [0.2, 0.2, 0.2, 1.0])?;
            p.color(out, "b", [0.4, 0.4, 0.4, 1.0])?;
            p.vec(out, "size", &[32.0]);
        }
        "noise" => {
            p.color(out, "a", [0.0, 0.0, 0.0, 1.0])?;
            p.color(out, "b", [1.0, 1.0, 1.0, 1.0])?;
            p.vec(out, "scale", &[200.0, 200.0]);
            p.vec(out, "offset", &[0.0, 0.0]);
            p.vec(out, "evolution", &[0.0]);
            p.vec(out, "octaves", &[4.0]);
        }
        "image" => {
            let (rect, window) = placement(&p, w, h, res)?;
            out.extend(rect.iter().map(|x| *x as f32));
            out.push(p.num("opacity", 1.0) as f32);
            out.push(space(id, node)?);
            out.extend(window.iter().map(|x| *x as f32));
        }
        "opacity" => out.push(p.num("opacity", 1.0) as f32),
        "over" => {
            out.push(p.num("opacity", 1.0) as f32);
            out.push(space(id, node)?);
        }
        "blend" => {
            let mode = text(node, "mode").unwrap_or("normal");
            let m = BLEND_MODES
                .iter()
                .position(|n| *n == mode)
                .ok_or_else(|| bad(id, "mode", format!("unknown blend mode `{mode}`")))?;
            out.push(m as f32);
            out.push(p.num("opacity", 1.0) as f32);
            out.push(space(id, node)?);
        }
        "composite" => {
            let op = text(node, "operator").unwrap_or("over");
            let i = ["in", "out", "atop", "xor", "plus", "over", "multiply"]
                .iter()
                .position(|n| *n == op)
                .ok_or_else(|| bad(id, "operator", format!("unknown operator `{op}`")))?;
            out.push(i as f32);
        }
        "mask" => out.push(match text(node, "mode").unwrap_or("alpha") {
            "alpha" => 0.0,
            "alpha_inverted" | "inverted" => 1.0,
            "luma" => 2.0,
            "luma_inverted" => 3.0,
            other => return Err(bad(id, "mode", format!("unknown mask mode `{other}`"))),
        }),
        "mix" => out.push(p.num("t", 0.5) as f32),
        "adjust" => {
            out.push(p.num("exposure", 0.0) as f32);
            out.push(p.num("contrast", 1.0) as f32);
            out.push(p.num("saturation", 1.0) as f32);
            out.push(p.num("hue", 0.0).to_radians() as f32);
            out.push(p.num("brightness", 0.0) as f32);
            out.push(p.num("gamma", 1.0) as f32);
        }
        "levels" => {
            for (name, d) in [
                ("in_black", 0.0),
                ("in_white", 1.0),
                ("gamma", 1.0),
                ("out_black", 0.0),
                ("out_white", 1.0),
            ] {
                out.push(p.num(name, d) as f32);
            }
        }
        "color_matrix" => {
            let mut ident = vec![0.0; 20];
            for i in 0..4 {
                ident[i * 5 + i] = 1.0;
            }
            p.vec(out, "matrix", &ident);
        }
        "edge" => {}
        "invert" => out.push(p.num("amount", 1.0) as f32),
        "lut" => {
            out.push(p.num("amount", 1.0) as f32);
            out.push(res.map(|r| r.height as f32).unwrap_or(0.0));
            out.push(match text(node, "space").unwrap_or("srgb") {
                "srgb" => 0.0,
                "linear" => 1.0,
                o => return Err(bad(id, "space", format!("unknown space `{o}` (srgb | linear)"))),
            });
        }
        "tint" => {
            p.color(out, "dark", [0.0, 0.0, 0.0, 1.0])?;
            p.color(out, "light", [1.0, 1.0, 1.0, 1.0])?;
        }
        "relight" => {
            let mut c = Vec::new();
            p.color_straight(&mut c, "color", parse_hex(RELIGHT).unwrap_or_default())?;
            out.extend(c[..3].iter().map(|v| *v as f32));
            out.push(p.num("amount", 0.5) as f32);
        }
        "threshold" => {
            out.push(p.num("level", 0.5) as f32);
            out.push(p.num("softness", 0.01) as f32);
        }
        "crop" => {
            p.vec(out, "rect", &[0.0, 0.0, w, h]);
            p.vec(out, "softness", &[1.0]);
        }
        "transform" => match transform_affine(node, fmt, t).inverse() {
            // Pack the inverse, and its footprint scale.
            Some(inv) => {
                out.extend(inv.0.iter().map(|x| *x as f32));
                out.push(inv.det().abs().sqrt() as f32);
            }
            // At zero scale the layer has no area, so it shows nothing (a
            // layer that grows from 0 starts unseen): every point maps far
            // outside it, as a corner pin's points behind its projection do.
            None => out.extend([0.0, 0.0, 0.0, 0.0, -1e9, -1e9, 1.0]),
        },
        "corner_pin" => {
            let area = |q: &[[f64; 2]; 4]| {
                let mut a = 0.0;
                for i in 0..4 {
                    let (p0, p1) = (q[i], q[(i + 1) % 4]);
                    a += p0[0] * p1[1] - p1[0] * p0[1];
                }
                (a / 2.0).abs()
            };
            match pin(node, fmt, t) {
                Some(Pin {
                    back,
                    edges,
                    quad,
                    source,
                }) => {
                    out.extend(back.iter().map(|x| *x as f32));
                    out.push((area(&source) / area(&quad).max(1e-6)).sqrt() as f32);
                    out.extend(edges.iter().flatten().map(|x| *x as f32));
                }
                // Corners on one point or one line: no area, so nothing
                // shows (a pin that unfolds from a point starts unseen); nor
                // for corners that are not a convex quad, which no rectangle
                // in front of a camera looks like. An all-zero homography
                // maps every point behind it, and every point is far
                // outside the edges.
                None => {
                    out.extend([0.0; 9]);
                    out.push(1.0);
                    for _ in 0..4 {
                        out.extend([0.0, 0.0, -1e9]);
                    }
                }
            }
        }
        "wave" => {
            out.push(p.num("amplitude", 10.0) as f32);
            out.push(p.num("wavelength", 100.0) as f32);
            out.push(p.num("phase", 0.0).to_radians() as f32);
            out.push(p.num("direction", 0.0).to_radians() as f32);
        }
        "twirl" => {
            p.vec(out, "center", &center);
            out.push(p.num("radius", w.min(h) / 2.0) as f32);
            out.push(p.num("angle", 90.0).to_radians() as f32);
        }
        "tile" => {
            p.vec(out, "origin", &[0.0, 0.0]);
            p.vec(out, "size", &[w, h]);
        }
        "displace" => p.vec(out, "amount", &[20.0, 20.0]),
        "blur" => {
            // Packed per pass by the executor (direction varies).
            out.extend([p.num("radius", 8.0) as f32, 1.0, 0.0, 0.0]);
        }
        // Scene objects are read directly by the 3D pass.
        "mesh" | "light" | "camera" | "render3d" | "audio" | "particles" | "swarm" | "instances" | "fluid"
        | "feedback" => {}
        "shader" => {
            let mut u = p.vecn("u", &[0.0; 16]);
            for (i, slot) in u.iter_mut().enumerate() {
                const U: [&str; 16] = [
                    "u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8", "u9", "u10", "u11", "u12", "u13", "u14",
                    "u15",
                ];
                if let Some(v) = node.params.get(U[i]).and_then(|v| v.eval_vals(t)) {
                    *slot = v.first().copied().unwrap_or(0.0);
                }
            }
            out.extend(u.iter().map(|x| *x as f32));
            // The node's local time (components and timing shift it).
            out.push(t as f32);
        }
        "path" | "text" => {
            p.color(out, "color", [1.0, 1.0, 1.0, 1.0])?;
            fade(out, p.num("opacity", 1.0));
            out.push(match text(node, "fill_rule").unwrap_or("nonzero") {
                "nonzero" => 0.0,
                "evenodd" => 1.0,
                o => return Err(bad(id, "fill_rule", format!("unknown fill rule `{o}`"))),
            });
        }
        other => unreachable!("no packer for {other}"),
    }
    debug_assert_eq!(out.len() - start, def.params, "param block size for {}", def.func);
    Ok(())
}

/// A path's own `tones`: base, shade and lit (sRGB, 0..1).
pub fn tones(s: &str) -> Option<[[f64; 4]; 3]> {
    let c: Vec<[f64; 4]> = s
        .split([' ', ',', '|'])
        .filter(|p| !p.is_empty())
        .map(parse_hex)
        .collect::<Option<_>>()?;
    c.try_into().ok()
}

/// Fades the premultiplied color just packed by `opacity`.
fn fade(out: &mut [f32], opacity: f64) {
    let k = opacity.clamp(0.0, 1.0) as f32;
    let n = out.len();
    for v in &mut out[n - 4..] {
        *v *= k;
    }
}

/// The hidden param of a `shader` that draws nothing outside a rect: which (x0,
/// y0, x1, y1: px of the space it is drawn in, at its own time).
pub const WITHIN: &str = "_within";

/// The hidden param of a `transform` that undoes the move its params say
/// (the renderer adds these where it moves a layer under a warp).
pub const INVERSE: &str = "_inverse";

/// Forward matrix of a `transform` node:
/// p' = T(position) * R(rotation) * K(skew) * S(scale) * T(-anchor) * p.
pub fn transform_affine(node: &Node, fmt: &Format, t: f64) -> Affine {
    Transform::of(node, fmt).at(t)
}

/// A `transform`'s move, its params found once: for asking at many times.
#[derive(Debug, Clone)]
pub struct Transform<'a> {
    position: Nums<'a, 2>,
    anchor: Nums<'a, 2>,
    scale: Nums<'a, 2>,
    rotation: Nums<'a, 1>,
    skew: Nums<'a, 1>,
    undoes: bool,
}

impl<'a> Transform<'a> {
    pub fn of(node: &'a Node, fmt: &Format) -> Self {
        let center = [fmt.width as f64 / 2.0, fmt.height as f64 / 2.0];
        Transform {
            position: Nums::of(node, "position", center),
            anchor: Nums::of(node, "anchor", center),
            scale: Nums::of(node, "scale", [1.0, 1.0]),
            rotation: Nums::of(node, "rotation", [0.0]),
            skew: Nums::of(node, "skew", [0.0]),
            undoes: undoes(node),
        }
    }

    /// With params of its own, for keeping longer than the node.
    pub fn owned(self) -> Transform<'static> {
        Transform {
            position: self.position.owned(),
            anchor: self.anchor.owned(),
            scale: self.scale.owned(),
            rotation: self.rotation.owned(),
            skew: self.skew.owned(),
            undoes: self.undoes,
        }
    }

    /// Whether it changes over time.
    pub fn changes(&self) -> bool {
        let vectors = [&self.position, &self.anchor, &self.scale];
        vectors.iter().any(|v| v.changes()) || self.rotation.changes() || self.skew.changes()
    }

    /// Whether how large it makes things does.
    pub fn resizes(&self) -> bool {
        // (The numbers that it comes from.)
        self.scale.changes() || self.rotation.changes() || self.skew.changes()
    }

    /// At the node's own time `t`.
    pub fn at(&self, t: f64) -> Affine {
        let (pos, anchor, scale) = (self.position.at(t), self.anchor.at(t), self.scale.at(t));
        let rot = self.rotation.at(t)[0].to_radians();
        let skew = self.skew.at(t)[0].to_radians();
        let m = Affine::translate(pos[0], pos[1])
            .mul(Affine::rotate(rot))
            .mul(Affine::skew_x(skew))
            .mul(Affine::scale(scale[0], scale[1]))
            .mul(Affine::translate(-anchor[0], -anchor[1]));
        match self.undoes {
            // (At zero scale nothing shows, whatever this one does.)
            true => m.inverse().unwrap_or(Affine::IDENTITY),
            false => m,
        }
    }
}

/// Whether a `transform` undoes the move its params say ([`INVERSE`]).
pub fn undoes(node: &Node) -> bool {
    node.params.contains_key(INVERSE)
}

/// The placement params of a `shape` ([`shape_motion_px`] measures them).
pub const SHAPE_PLACEMENT: &[&str] = &["center", "size", "scale", "rotation", "radius", "stroke", "softness"];

/// How far (px, an upper bound) a `shape` node's edges move between local
/// times l0 and l1 through its placement params.
pub fn shape_motion_px(node: &Node, fmt: &Format, l0: f64, l1: f64) -> f64 {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let at = |t: f64| {
        let p = Packer { id: "", node, t };
        let c = p.vecn("center", &[w / 2.0, h / 2.0]);
        let s = p.vecn("size", &[w / 4.0, w / 4.0]);
        let k = p.vecn("scale", &[1.0, 1.0]);
        let half = [(s[0] * k[0]).abs() / 2.0, (s[1] * k[1]).abs() / 2.0];
        let extra = [p.num("radius", 0.0), p.num("stroke", 0.0), p.num("softness", 1.0)];
        (c, half, p.num("rotation", 0.0).to_radians(), extra)
    };
    let (c0, e0, r0, x0) = at(l0);
    let (c1, e1, r1, x1) = at(l1);
    (c1[0] - c0[0]).hypot(c1[1] - c0[1])
        + (e1[0] - e0[0]).abs().max((e1[1] - e0[1]).abs())
        + (r1 - r0).abs() * e0[0].hypot(e0[1]).max(e1[0].hypot(e1[1]))
        + x0.iter().zip(&x1).map(|(a, b)| (a - b).abs()).sum::<f64>()
}

/// How far (px, an upper bound) a `wave` node's displacement changes
/// between local times l0 and l1 through its amplitude and phase.
pub fn wave_motion_px(node: &Node, l0: f64, l1: f64) -> f64 {
    let at = |t: f64| {
        let p = Packer { id: "", node, t };
        (p.num("amplitude", 10.0), p.num("phase", 0.0).to_radians())
    };
    let ((a0, p0), (a1, p1)) = (at(l0), at(l1));
    (a1 - a0).abs() + a0.abs().max(a1.abs()) * (p1 - p0).abs()
}

/// Axis-aligned bounds (x0, y0, x1, y1) of where a node can be non-transparent.
pub type Rect = [f64; 4];
pub const UNBOUNDED: Rect = [-1e9, -1e9, 1e9, 1e9];
pub const EMPTY: Rect = [1e9, 1e9, -1e9, -1e9];

pub fn union(a: Rect, b: Rect) -> Rect {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

fn intersect(a: Rect, b: Rect) -> Rect {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

/// Ops whose fg input is guarded by its bounds in fused kernels: pixels
/// outside skip evaluating the fg subtree entirely.
pub fn guarded(def: &OpDef) -> bool {
    matches!(def.name, "over" | "blend")
}

/// Where an image or video frame is drawn ([x, y, w, h] px) and the part
/// of it that shows ([u0, v0, u1, v1]), by `fit` inside `rect` (a box) or
/// the frame. A picture keeps its aspect ratio unless `fit` is "fill": in
/// a box it defaults to "cover" (the box filled, the overflow cropped
/// evenly), in the frame to "contain". A box of the picture's own shape
/// draws it exactly there, as before.
fn placement(p: &Packer, w: f64, h: f64, res: Option<ResourceInfo>) -> Result<([f64; 4], [f64; 4]), OpsError> {
    let r = res.unwrap_or(ResourceInfo { width: 1, height: 1 });
    let (iw, ih) = (r.width as f64, r.height as f64);
    let boxed = p.node.params.contains_key("rect");
    let b = if boxed {
        let v = p.vecn("rect", &[0.0, 0.0, iw, ih]);
        [v[0], v[1], v[2], v[3]]
    } else {
        [0.0, 0.0, w, h]
    };
    let whole = [0.0, 0.0, 1.0, 1.0];
    let fit = text(p.node, "fit").unwrap_or(if boxed { "cover" } else { "contain" });
    // Within 1%: rounding in a box sized for the picture never crops it.
    let same_shape = res.is_some() && b[2] > 0.0 && b[3] > 0.0 && ((b[2] / b[3]) / (iw / ih) - 1.0).abs() < 1e-2;
    let centered = |sw: f64, sh: f64| [b[0] + (b[2] - sw) / 2.0, b[1] + (b[3] - sh) / 2.0, sw, sh];
    Ok(match fit {
        "fill" => (b, whole),
        _ if boxed && same_shape && fit != "none" => (b, whole),
        "none" => (centered(iw, ih), whole),
        "contain" => {
            let s = (b[2] / iw).min(b[3] / ih);
            (centered(iw * s, ih * s), whole)
        }
        // Without a box the frame crops the overflow; in a box the window does.
        "cover" if !boxed => {
            let s = (b[2] / iw).max(b[3] / ih);
            (centered(iw * s, ih * s), whole)
        }
        "cover" => {
            let s = (b[2] / iw).max(b[3] / ih);
            let (u, v) = (b[2] / (iw * s), b[3] / (ih * s));
            (b, [(1.0 - u) / 2.0, (1.0 - v) / 2.0, (1.0 + u) / 2.0, (1.0 + v) / 2.0])
        }
        other => return Err(bad(p.id, "fit", format!("unknown fit `{other}`"))),
    })
}

/// Conservative bounds of a node's output in its own coordinate space,
/// given its inputs' bounds. Anything unknown is unbounded.
pub fn bounds(def: &OpDef, node: &Node, fmt: &Format, t: f64, inputs: &[Rect], res: Option<ResourceInfo>) -> Rect {
    let p = Packer { id: "", node, t };
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let input = |i: usize| inputs.get(i).copied().unwrap_or(UNBOUNDED);
    match def.func {
        "shape" => {
            let c = p.vecn("center", &[w / 2.0, h / 2.0]);
            let sc = p.vecn("scale", &[1.0, 1.0]);
            let size = p.vecn("size", &[w / 4.0, w / 4.0]);
            let size = [size[0] * sc[0].abs(), size[1] * sc[1].abs()];
            // Bounding circle of the (possibly rotated) shape, plus room for
            // the stroke and antialiasing even under strong minification.
            let r = (size[0] * size[0] + size[1] * size[1]).sqrt() / 2.0
                + p.num("stroke", 0.0)
                + p.num("softness", 1.0).max(1.0) * 8.0;
            [c[0] - r, c[1] - r, c[0] + r, c[1] + r]
        }
        "image" => match (node.params.contains_key("rect"), text(node, "fit"), res) {
            (true, Some("none"), Some(_)) => match placement(&p, w, h, res) {
                Ok((r, _)) => [r[0] - 1.0, r[1] - 1.0, r[0] + r[2] + 1.0, r[1] + r[3] + 1.0],
                Err(_) => UNBOUNDED,
            },
            (true, Some("none"), None) => UNBOUNDED,
            (true, _, _) => {
                let r = p.vecn("rect", &[0.0, 0.0, w, h]);
                [r[0] - 1.0, r[1] - 1.0, r[0] + r[2] + 1.0, r[1] + r[3] + 1.0]
            }
            _ => UNBOUNDED,
        },
        "opacity" | "adjust" | "levels" | "lut" | "invert" | "tint" | "relight" | "threshold" | "edge" => input(0),
        // What is empty stays so, unless its alpha row adds something.
        "color_matrix" => match p.vecn("matrix", &[0.0; 20]).get(19) {
            Some(&a) if a > 0.0 || a.is_nan() => UNBOUNDED,
            _ => input(0),
        },
        // Each point moves across the wave by its amplitude at most.
        "wave" => {
            let a = p.num("amplitude", 10.0).abs() + 2.0;
            grown(input(0), a, a)
        }
        // Nothing shows outside its quad (whose edges are smoothed over a
        // texel, and one of a small preview is several px).
        "corner_pin" => {
            let b = input(0);
            match pin(node, fmt, t) {
                Some(pin) if b[0] < b[2] && b[1] < b[3] => {
                    let all = pin.quad.iter().fold(EMPTY, |r, p| union(r, [p[0], p[1], p[0], p[1]]));
                    grown(all, 8.0, 8.0)
                }
                _ => EMPTY,
            }
        }
        "crop" => {
            let r = p.vecn("rect", &[0.0, 0.0, w, h]);
            intersect(input(0), [r[0] - 1.0, r[1] - 1.0, r[0] + r[2] + 1.0, r[1] + r[3] + 1.0])
        }
        "mask" => match text(node, "mode").unwrap_or("alpha") {
            "alpha" | "luma" => intersect(input(0), input(1)),
            _ => input(0),
        },
        "over" | "blend" | "mix" => union(input(0), input(1)),
        "composite" => match text(node, "operator").unwrap_or("over") {
            "in" | "multiply" => intersect(input(0), input(1)),
            "out" => input(0),
            "atop" => input(1),
            _ => union(input(0), input(1)),
        },
        "transform" => {
            let b = input(0);
            let m = transform_affine(node, fmt, t);
            // At zero scale nothing shows (see `pack`), whatever the input.
            if m.inverse().is_none() {
                return EMPTY;
            }
            if b[0] <= -1e8 || b[0] > b[2] {
                return b;
            }
            let pts = [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])].map(|(x, y)| m.apply(x, y));
            let xs = pts.map(|p| p.0);
            let ys = pts.map(|p| p.1);
            let f = |v: [f64; 4], min: bool| {
                v.into_iter().fold(if min { f64::MAX } else { f64::MIN }, |a, b| {
                    if min { a.min(b) } else { a.max(b) }
                })
            };
            [
                f(xs, true) - 2.0,
                f(ys, true) - 2.0,
                f(xs, false) + 2.0,
                f(ys, false) + 2.0,
            ]
        }
        "shader" => match node.params.get(WITHIN).and_then(|r| r.eval_vals(t)) {
            Some(r) if r.len() == 4 => [r[0], r[1], r[2], r[3]],
            _ => UNBOUNDED,
        },
        _ => UNBOUNDED,
    }
}

/// Where a generator shows anything, `v` being its params as [`pack`] put
/// them: a radial gradient whose last stops are clear, as a glow's are, ends
/// with the first of those. (It is not in [`bounds`], as how far a layer without
/// an end goes in a shutter is looked at all over the frame.)
pub fn shown(def: &OpDef, v: &[f32]) -> Rect {
    if def.func != "gradient_radial" {
        return UNBOUNDED;
    }
    let n = (v[0].round() as usize).clamp(1, 8);
    let at = |k: usize| v[6 + 5 * k];
    let clear = |k: &usize| v[7 + 5 * k..11 + 5 * k] == [0.0; 4];
    let end = match (0..n).rev().take_while(clear).last() {
        Some(0) => return EMPTY,
        // (All that is past the radius looks as it does there: where two stops
        // meet, like the first of them.)
        Some(k) if at(k) < 1.0 || at(k) == 1.0 && at(k) - at(k - 1) >= 1e-6 => at(k) as f64,
        _ => return UNBOUNDED,
    };
    // Flat steps: the last of them is the last stop's.
    let end = if v[46].round() >= 2.0 { 1.0 } else { end.max(0.0) };
    let r = (v[4] as f64).max(1e-3) * end;
    // (A little more: the GPU's numbers are coarser.)
    let r = r * 1.0001 + 1.0;
    let (x, y) = (v[2] as f64, v[3] as f64);
    match (x + y + r).is_finite() {
        true => [x - r, y - r, x + r, y + r],
        false => UNBOUNDED,
    }
}

/// `r` a little larger: all of it, or nothing, stays that.
fn grown(r: Rect, x: f64, y: f64) -> Rect {
    match r[0] >= r[2] || r[1] >= r[3] || r[0] <= -1e8 {
        true => r,
        false => [r[0] - x, r[1] - y, r[2] + x, r[3] + y],
    }
}

/// What a `corner_pin` does at an instant (frame px).
#[derive(Debug, Clone, Copy)]
pub struct Pin {
    /// From its output to its source: a homography, row by row.
    pub back: [f64; 9],
    /// Its quad's edges as lines a*x + b*y + c, how far inside a point is:
    /// they keep it to its source rect (the plane around the quad maps to the
    /// source around the rect).
    pub edges: [[f64; 3]; 4],
    /// The corners it puts its source rect's on, and those: top left, top
    /// right, bottom right, bottom left.
    pub quad: [[f64; 2]; 4],
    pub source: [[f64; 2]; 4],
}

/// What the `corner_pin` `node` does at its own time `t`; none when it shows
/// nothing (its corners have no area, or are no convex quad).
pub fn pin(node: &Node, fmt: &Format, t: f64) -> Option<Pin> {
    let p = Packer { id: "", node, t };
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let c = p.vecn("corners", &[0.0, 0.0, w, 0.0, w, h, 0.0, h]);
    let [x, y, w, h] = pinned_rect(node, fmt, t);
    let source = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
    let quad = [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]];
    let edges = quad_edges(&quad)?;
    Some(Pin {
        back: homography(&quad, &source)?,
        edges,
        quad,
        source,
    })
}

/// The part of its source (x, y, width, height, frame px) that the
/// `corner_pin` `node` shows at its own time `t`.
pub fn pinned_rect(node: &Node, fmt: &Format, t: f64) -> [f64; 4] {
    let p = Packer { id: "", node, t };
    let v = p.vecn("source_rect", &[0.0, 0.0, fmt.width as f64, fmt.height as f64]);
    std::array::from_fn(|k| v[k])
}

/// Whether `outer` holds all of `inner` (an empty `inner` is held by
/// nothing).
pub fn contains(outer: Rect, inner: Rect) -> bool {
    inner[0] < inner[2]
        && inner[1] < inner[3]
        && outer[0] <= inner[0]
        && outer[1] <= inner[1]
        && outer[2] >= inner[2]
        && outer[3] >= inner[3]
}

/// Of two rects a layer is opaque in, the one that holds the other, else
/// the larger.
fn larger(a: Rect, b: Rect) -> Rect {
    let area = |r: Rect| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    if contains(a, b) || area(a) >= area(b) { a } else { b }
}

/// A rect that reaches past `UNBOUNDED`'s edges on every side.
fn everywhere(r: Rect) -> bool {
    r[0] <= -1e8 && r[1] <= -1e8 && r[2] >= 1e8 && r[3] >= 1e8
}

/// Where a node's output is fully opaque, in its own coordinate space,
/// given its inputs' opaque rects: a conservative rect inside which it
/// hides whatever lies under it. [`UNBOUNDED`] for a layer opaque
/// everywhere (an opaque solid or gradient, or a composite over one),
/// [`EMPTY`] for anything not known to be opaque: type and paths (their
/// counters show what is under them), pictures and footage (which may
/// carry alpha), shaders, blurs, warps.
pub fn opaque(def: &OpDef, node: &Node, fmt: &Format, t: f64, inputs: &[Rect]) -> Rect {
    let p = Packer { id: "", node, t };
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let input = |i: usize| inputs.get(i).copied().unwrap_or(EMPTY);
    let one = |v: f64| (v - 1.0).abs() <= 1e-6;
    // The packed block, as the kernel reads it (colors premultiplied, so
    // alpha already carries any `opacity`).
    let packed = || {
        let mut out = Vec::with_capacity(def.params);
        pack(def, "", node, fmt, t, None, &mut out).ok().map(|()| out)
    };
    let solid = |a: f32| a >= 1.0 - 1e-6;
    match def.func {
        "solid" => match packed() {
            Some(v) if solid(v[3]) => UNBOUNDED,
            _ => EMPTY,
        },
        "checker" | "noise" => match packed() {
            Some(v) if solid(v[3]) && solid(v[7]) => UNBOUNDED,
            _ => EMPTY,
        },
        "gradient_linear" | "gradient_radial" | "gradient_conic" => match packed() {
            Some(v) if (0..(v[0] as usize).clamp(1, 8)).all(|k| solid(v[6 + k * 5 + 4])) => UNBOUNDED,
            _ => EMPTY,
        },
        "shape" => packed().map(|v| shape_interior(&v)).unwrap_or(EMPTY),
        "opacity" if one(p.num("opacity", 1.0)) => input(0),
        "adjust" | "levels" | "lut" | "invert" | "tint" | "relight" | "threshold" | "edge" => input(0),
        // Alpha passes through when its row is the identity.
        "color_matrix" => match packed() {
            Some(v) if v[15..20] == [0.0, 0.0, 0.0, 1.0, 0.0] => input(0),
            _ => EMPTY,
        },
        "crop" => {
            let r = p.vecn("rect", &[0.0, 0.0, w, h]);
            // Its soft edge, wide enough for a minified footprint.
            let s = 2.0 * p.num("softness", 1.0).max(1.0);
            intersect(input(0), [r[0] + s, r[1] + s, r[0] + r[2] - s, r[1] + r[3] - s])
        }
        "mask" if text(node, "mode").unwrap_or("alpha") == "alpha" => intersect(input(0), input(1)),
        // Alpha adds up as it does for `over`, whatever the blend mode.
        "over" | "blend" => {
            let fg = if one(p.num("opacity", 1.0)) { input(0) } else { EMPTY };
            larger(fg, input(1))
        }
        "composite" => match text(node, "operator").unwrap_or("over") {
            "over" => larger(input(0), input(1)),
            "in" | "multiply" => intersect(input(0), input(1)),
            "atop" => input(1),
            _ => EMPTY,
        },
        "mix" => match p.num("t", 0.5) {
            k if k.abs() <= 1e-6 => input(0),
            k if one(k) => input(1),
            k if (0.0..=1.0).contains(&k) => intersect(input(0), input(1)),
            _ => EMPTY,
        },
        "transform" => {
            let b = input(0);
            let m = transform_affine(node, fmt, t);
            // At zero scale nothing shows (see `pack`).
            if m.inverse().is_none() || b[0] >= b[2] || b[1] >= b[3] {
                return EMPTY;
            }
            if everywhere(b) {
                return UNBOUNDED;
            }
            // Moved, scaled, flipped or turned a quarter: still an upright
            // rect, its edges resampled over a source pixel.
            let [a, bb, c, d, ..] = m.0;
            if !((bb.abs() < 1e-9 && c.abs() < 1e-9) || (a.abs() < 1e-9 && d.abs() < 1e-9)) {
                return EMPTY;
            }
            let (sx, sy) = ((a.abs() + c.abs()).max(1.0), (bb.abs() + d.abs()).max(1.0));
            let (p0, p1) = (m.apply(b[0], b[1]), m.apply(b[2], b[3]));
            [
                p0.0.min(p1.0) + sx,
                p0.1.min(p1.1) + sy,
                p0.0.max(p1.0) - sx,
                p0.1.max(p1.1) - sy,
            ]
        }
        _ => EMPTY,
    }
}

/// The upright rect inside a filled, opaque `shape` (from its packed
/// block: color, center, half size, corner radius, kind, softness,
/// rotation, stroke), short of its soft edge.
fn shape_interior(v: &[f32]) -> Rect {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};
    let v: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    if v[3] < 1.0 - 1e-6 || v[12] > 0.0 {
        return EMPTY;
    }
    let (cx, cy, hw, hh) = (v[4], v[5], v[6], v[7]);
    // An ellipse holds the rect touching it at 45 degrees; a rounded rect
    // the one touching its corner arcs there.
    let (ex, ey) = if v[9] > 0.5 {
        (hw * FRAC_1_SQRT_2, hh * FRAC_1_SQRT_2)
    } else {
        let k = v[8].clamp(0.0, hw.min(hh)) * (1.0 - FRAC_1_SQRT_2);
        (hw - k, hh - k)
    };
    let turn = v[11].rem_euclid(PI);
    let (ex, ey) = if turn < 1e-6 || PI - turn < 1e-6 {
        (ex, ey)
    } else if (turn - FRAC_PI_2).abs() < 1e-6 {
        (ey, ex)
    } else {
        // Any other angle: the square inside its inscribed circle.
        let m = hw.min(hh) * FRAC_1_SQRT_2;
        (m, m)
    };
    let soft = 2.0 * v[10].max(1.0);
    let (ex, ey) = (ex - soft, ey - soft);
    if ex <= 0.0 || ey <= 0.0 {
        return EMPTY;
    }
    [cx - ex, cy - ey, cx + ex, cy + ey]
}

/// Where an active composite hides its bg (its second input) entirely:
/// inside `fg`, its fg's opaque rect, when it draws the fg whole over the
/// bg (`over` or a normal `blend` at full opacity, a `composite` over).
/// Other modes and operators show the bg through, or its shape. EMPTY
/// when nothing is hidden.
pub fn hidden_bg(def: &OpDef, node: &Node, t: f64, fg: Rect) -> Rect {
    let p = Packer { id: "", node, t };
    let full = (p.num("opacity", 1.0) - 1.0).abs() <= 1e-6;
    let hides = match def.name {
        "over" => full,
        "blend" => full && text(node, "mode").unwrap_or("normal") == "normal",
        "composite" => text(node, "operator").unwrap_or("over") == "over",
        _ => false,
    };
    if hides { fg } else { EMPTY }
}

/// The color `relight` pulls toward unless told another: night.
pub const RELIGHT: &str = "#1c2456";

/// Gradient block: stop count, space, 4 geometry floats, 8 stops of
/// (position, premultiplied rgba), flat steps.
pub const GRADIENT_PARAMS: usize = 6 + 8 * 5 + 1;

/// Parses gradient stops: `"0:#ff0000, 0.5:#00ff0080, 1:#0000ff"`, or a
/// flat vector of `[pos, r, g, b, a]` groups (sRGB, straight alpha).
fn parse_stops(p: &Param, t: f64) -> Option<Vec<(f64, [f64; 4])>> {
    match p {
        Param::Text(s) => s
            .split(',')
            .map(|part| {
                let (pos, col) = part.trim().split_once(':')?;
                Some((pos.trim().parse().ok()?, parse_hex(col.trim())?))
            })
            .collect(),
        p => {
            let v = p.eval(t)?;
            (v.len() % 5 == 0 && !v.is_empty())
                .then(|| v.chunks_exact(5).map(|c| (c[0], [c[1], c[2], c[3], c[4]])).collect())
        }
    }
}

pub const BLEND_MODES: &[&str] = &[
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "color_dodge",
    "color_burn",
    "hard_light",
    "soft_light",
    "difference",
    "exclusion",
    "hue",
    "saturation",
    "color",
    "luminosity",
    "add",
    "subtract",
    "divide",
];

fn space(id: &str, node: &Node) -> Result<f32, OpsError> {
    match text(node, "space").unwrap_or("linear") {
        "linear" => Ok(0.0),
        "srgb" => Ok(1.0),
        other => Err(bad(id, "space", format!("unknown space `{other}` (linear | srgb)"))),
    }
}

fn bad(id: &str, param: &str, reason: String) -> OpsError {
    OpsError::BadParam {
        node: id.to_string(),
        param: param.to_string(),
        reason,
    }
}

struct Packer<'a> {
    id: &'a str,
    node: &'a Node,
    t: f64,
}

impl Packer<'_> {
    fn vecn(&self, name: &str, default: &[f64]) -> ultrafast_graph::Vals {
        let mut v = self
            .node
            .params
            .get(name)
            .and_then(|p| p.eval_vals(self.t))
            .unwrap_or_else(|| ultrafast_graph::Vals::from_slice(default));
        // Broadcast a scalar to the expected width; pad or truncate otherwise.
        if v.len() == 1 && default.len() > 1 {
            v = ultrafast_graph::Vals::filled(v[0], default.len());
        }
        v.resize(default.len(), 0.0);
        v
    }

    fn vec(&self, out: &mut Vec<f32>, name: &str, default: &[f64]) {
        out.extend(self.vecn(name, default).into_iter().map(|x| x as f32));
    }

    /// `name` as `N` numbers, as [`Packer::vecn`] reads it: one number stands
    /// for all of them, and what is missing is 0.
    fn arr<const N: usize>(&self, name: &str, default: [f64; N]) -> [f64; N] {
        Nums::of(self.node, name, default).at(self.t)
    }
    fn num(&self, name: &str, default: f64) -> f64 {
        self.arr(name, [default])[0]
    }

    /// Packs a gradient: stops (from `stops`, else `a`/`b`), interpolation
    /// space, and geometry for the kind.
    fn gradient(
        &self,
        out: &mut Vec<f32>,
        func: &str,
        a: [f64; 4],
        b: [f64; 4],
        center: [f64; 2],
        h: f64,
    ) -> Result<(), OpsError> {
        let mut stops = match self.node.params.get("stops") {
            Some(p) => parse_stops(p, self.t).ok_or_else(|| {
                bad(
                    self.id,
                    "stops",
                    "use \"pos:#rrggbb, ...\" or [pos, r, g, b, a, ...]".into(),
                )
            })?,
            None => {
                let mut ca = Vec::new();
                let mut cb = Vec::new();
                self.color_straight(&mut ca, "a", a)?;
                self.color_straight(&mut cb, "b", b)?;
                vec![(0.0, [ca[0], ca[1], ca[2], ca[3]]), (1.0, [cb[0], cb[1], cb[2], cb[3]])]
            }
        };
        stops.sort_by(|x, y| x.0.total_cmp(&y.0));
        stops.truncate(8);
        let encoded = match text(self.node, "space").unwrap_or("linear") {
            "linear" => false,
            "srgb" => true,
            o => return Err(bad(self.id, "space", format!("unknown space `{o}` (linear | srgb)"))),
        };
        out.push(stops.len() as f32);
        out.push(encoded as u8 as f32);
        match func {
            "gradient_linear" => {
                self.vec(out, "start", &[0.0, 0.0]);
                self.vec(out, "end", &[0.0, h]);
            }
            "gradient_radial" => {
                self.vec(out, "center", &center);
                self.vec(out, "radius", &[center[0].max(center[1])]);
                out.push(0.0);
            }
            _ => {
                self.vec(out, "center", &center);
                out.push(self.num("angle", 0.0).to_radians() as f32);
                out.push(0.0);
            }
        }
        for k in 0..8 {
            let (pos, c) = stops.get(k).copied().unwrap_or((1.0, [0.0; 4]));
            // Premultiplied, in the interpolation space.
            let al = c[3].clamp(0.0, 1.0);
            let ch = |x: f64| if encoded { x * al } else { srgb_to_linear(x) * al };
            out.extend([pos as f32, ch(c[0]) as f32, ch(c[1]) as f32, ch(c[2]) as f32, al as f32]);
        }
        out.push(self.num("steps", 0.0) as f32);
        Ok(())
    }

    /// A document color as straight sRGB (no conversion).
    fn color_straight(&self, out: &mut Vec<f64>, name: &str, default: [f64; 4]) -> Result<(), OpsError> {
        let c = match self.node.params.get(name) {
            None => default,
            Some(Param::Text(s)) => parse_hex(s).ok_or_else(|| {
                bad(
                    self.id,
                    name,
                    format!("`{s}` is not a #rgb, #rrggbb or #rrggbbaa color"),
                )
            })?,
            Some(p) => {
                let v = p.eval(self.t).unwrap_or_default();
                match v.len() {
                    3 => [v[0], v[1], v[2], 1.0],
                    4 => [v[0], v[1], v[2], v[3]],
                    _ => return Err(bad(self.id, name, "color needs 3 or 4 components".into())),
                }
            }
        };
        out.extend(c);
        Ok(())
    }

    /// Document colors are straight-alpha, sRGB-encoded: `[r,g,b(,a)]` in 0..1
    /// or `#rrggbb(aa)`. The engine works in linear premultiplied.
    fn color(&self, out: &mut Vec<f32>, name: &str, default: [f64; 4]) -> Result<(), OpsError> {
        let c = match self.node.params.get(name) {
            None => default,
            Some(Param::Text(s)) => parse_hex(s).ok_or_else(|| {
                bad(
                    self.id,
                    name,
                    format!("`{s}` is not a #rgb, #rrggbb or #rrggbbaa color"),
                )
            })?,
            Some(p) => {
                let v = p.eval(self.t).unwrap_or_default();
                match v.len() {
                    3 => [v[0], v[1], v[2], 1.0],
                    4 => [v[0], v[1], v[2], v[3]],
                    _ => return Err(bad(self.id, name, "color needs 3 or 4 components".into())),
                }
            }
        };
        let a = c[3].clamp(0.0, 1.0);
        out.extend([
            (srgb_to_linear(c[0]) * a) as f32,
            (srgb_to_linear(c[1]) * a) as f32,
            (srgb_to_linear(c[2]) * a) as f32,
            a as f32,
        ]);
        Ok(())
    }
}

/// Homography mapping 4 `from` points to 4 `to` points, row-major 3x3,
/// scaled so that w is 1 at the middle of `from` (the mean of its points).
/// Over a convex `from` quad w is then positive everywhere: all of it is in
/// front of the projection, wherever the quad sits in the frame.
pub fn homography(from: &[[f64; 2]; 4], to: &[[f64; 2]; 4]) -> Option<[f64; 9]> {
    // Each quad is moved to its middle and scaled to a size near 1, and the
    // 8x8 system is solved there with h33 = 1. Solved in frame px instead,
    // h33 = 1 fixes w = 1 at the frame's top-left corner, so w's sign over a
    // quad in perspective depended on which side of the quad's horizon that
    // corner lay: a book lying low in the frame, its horizon above it but
    // below the corner, came out wholly behind (drawn as nothing), and with
    // the horizon through the corner there was no solution.
    let (fm, tm) = (Middle::of(from)?, Middle::of(to)?);
    let (from, to) = (from.map(|p| fm.to(p)), to.map(|p| tm.to(p)));
    let mut m = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (from[i][0], from[i][1]);
        let (u, v) = (to[i][0], to[i][1]);
        m[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        m[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let piv = (col..8).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[piv][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, piv);
        for row in 0..8 {
            if row != col {
                let f = m[row][col] / m[col][col];
                for k in col..9 {
                    m[row][k] -= f * m[col][k];
                }
            }
        }
    }
    let mut h = [0.0; 9];
    for i in 0..8 {
        h[i] = m[i][8] / m[i][i];
    }
    h[8] = 1.0;
    // Back to frame px: `from`'s move and scale come first, then the
    // inverse of `to`'s (an affine, so w keeps its value).
    let (s, [cx, cy]) = (fm.scale, fm.at);
    for r in 0..3 {
        let (a, b) = (h[r * 3], h[r * 3 + 1]);
        h[r * 3] = a * s;
        h[r * 3 + 1] = b * s;
        h[r * 3 + 2] -= s * (cx * a + cy * b);
    }
    let (s, [cx, cy]) = (tm.scale, tm.at);
    for k in 0..3 {
        let w = h[6 + k];
        h[k] = h[k] / s + cx * w;
        h[3 + k] = h[3 + k] / s + cy * w;
    }
    Some(h)
}

/// The edges of a convex quad (corners in order, either way round) as lines
/// (a, b, c): a*x + b*y + c is how far (px) a point is inside that edge,
/// negative outside it, so a point is in the quad where all four are
/// positive. None when the corners are not a convex quad (crossed, dented,
/// or three on a line): a rectangle seen in perspective, all of it in front
/// of the eye, always is one.
pub fn quad_edges(q: &[[f64; 2]; 4]) -> Option<[[f64; 3]; 4]> {
    let side = |i: usize| [q[(i + 1) % 4][0] - q[i % 4][0], q[(i + 1) % 4][1] - q[i % 4][1]];
    let turns = [0, 1, 2, 3].map(|i| {
        let (a, b) = (side(i), side(i + 1));
        a[0] * b[1] - a[1] * b[0]
    });
    let way = if turns.iter().all(|t| *t > 0.0) {
        1.0
    } else if turns.iter().all(|t| *t < 0.0) {
        -1.0
    } else {
        return None;
    };
    let mut edges = [[0.0; 3]; 4];
    for (i, e) in edges.iter_mut().enumerate() {
        let d = side(i);
        let len = d[0].hypot(d[1]);
        // Its normal, turned toward the inside.
        let n = [-d[1] * way / len, d[0] * way / len];
        *e = [n[0], n[1], -(n[0] * q[i][0] + n[1] * q[i][1])];
    }
    edges.iter().flatten().all(|x| x.is_finite()).then_some(edges)
}

/// The middle of four points, and the scale that puts them 1 from it on
/// average.
struct Middle {
    at: [f64; 2],
    scale: f64,
}

impl Middle {
    /// None for points all in one place (no area).
    fn of(q: &[[f64; 2]; 4]) -> Option<Middle> {
        let at = [0, 1].map(|k| q.iter().map(|p| p[k]).sum::<f64>() / 4.0);
        let r = q.iter().map(|p| (p[0] - at[0]).hypot(p[1] - at[1])).sum::<f64>() / 4.0;
        (r > 0.0 && r.is_finite()).then(|| Middle { at, scale: 1.0 / r })
    }

    fn to(&self, p: [f64; 2]) -> [f64; 2] {
        [(p[0] - self.at[0]) * self.scale, (p[1] - self.at[1]) * self.scale]
    }
}

#[cfg(test)]
mod tests {
    fn placed(params: &str) -> ([f64; 4], [f64; 4]) {
        let node: Node =
            serde_json::from_str(&format!(r#"{{"op":"image","params":{{"src":"a.jpg"{params}}}}}"#)).unwrap();
        let p = Packer {
            id: "img",
            node: &node,
            t: 0.0,
        };
        // A portrait picture (1280x1551) on a 1080x1920 frame.
        placement(
            &p,
            1080.0,
            1920.0,
            Some(ResourceInfo {
                width: 1280,
                height: 1551,
            }),
        )
        .unwrap()
    }

    #[test]
    fn a_number_that_is_none_is_no_panic() {
        let nan = f64::NAN;
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let m = homography(&square, &[[1e300, 0.0], [1e308, -1e308], [1e308, 1e308], [nan, 1e308]]);
        assert!(m.is_none_or(|m| m.iter().any(|v| !v.is_finite())));
        assert!(homography(&square, &square).is_some_and(|m| m.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn a_glow_ends_where_it_is_clear() {
        let of = |params: &str| {
            let node: Node = serde_json::from_str(&format!(
                r#"{{"op":"gradient","params":{{"center":[100,50],{params}}}}}"#
            ))
            .unwrap();
            let def = resolve("g", &node).unwrap();
            let fmt: Format = serde_json::from_str(r#"{"width":640,"height":360,"fps":30,"duration":1}"#).unwrap();
            let mut v = Vec::new();
            pack(def, "g", &node, &fmt, 0.0, None, &mut v).unwrap();
            shown(def, &v)
        };
        let radial = |stops: &str| of(&format!(r#""kind":"radial","radius":40,"stops":"{stops}""#));
        // So far from its center, or a little more.
        let far = |r: Rect, end: f64| {
            let sides = [100.0 - r[0], 50.0 - r[1], r[2] - 100.0, r[3] - 50.0];
            sides.iter().all(|s| (end..end + 2.0).contains(s))
        };
        assert!(far(radial("0:#fff, 0.5:#ffffff80, 1:#ffffff00"), 40.0));
        assert!(far(radial("0:#fff, 0.6:#ffffff00, 1:#ffffff00"), 24.0));
        assert!(far(radial("0:#fff, 0.5:#fff, 0.5:#ffffff00"), 20.0));
        // (Its last flat step begins short of that, and is clear.)
        assert!(far(
            of(r#""kind":"radial","radius":40,"steps":4,"stops":"0:#fff, 0.5:#ffffff00, 1:#ffffff00""#),
            40.0
        ));
        let nothing = radial("0:#ffffff00, 1:#ffffff00");
        assert!(nothing[0] > nothing[2]);
        for all_over in [
            "0:#fff, 1:#000",
            "0:#ffffff00, 1:#fff",
            // Past the radius it is as at it: white.
            "0:#fff, 1:#fff, 1:#ffffff00",
            "0:#fff, 1.5:#ffffff00",
        ] {
            assert_eq!(radial(all_over), UNBOUNDED, "{all_over}");
        }
        assert_eq!(of(r#""kind":"linear","stops":"0:#fff, 1:#ffffff00""#), UNBOUNDED);
        assert_eq!(of(r#""kind":"conic","stops":"0:#fff, 1:#ffffff00""#), UNBOUNDED);
    }

    #[test]
    fn pictures_keep_their_shape_in_a_box_unless_asked_to_fill() {
        let whole = [0.0, 0.0, 1.0, 1.0];
        // Cover (the default in a box): the box filled, the sides cropped evenly.
        let (r, w) = placed(r#","rect":[40,190,1000,1560]"#);
        assert_eq!(r, [40.0, 190.0, 1000.0, 1560.0]);
        let u = (1000.0 / 1560.0) / (1280.0 / 1551.0);
        assert!(
            (w[0] - (1.0 - u) / 2.0).abs() < 1e-9
                && (w[2] - (1.0 + u) / 2.0).abs() < 1e-9
                && w[1] == 0.0
                && w[3] == 1.0,
            "{w:?}"
        );
        assert_eq!(placed(r#","rect":[40,190,1000,1560],"fit":"cover""#), (r, w));
        // Contain: the whole picture, centred in the box.
        let (r, w) = placed(r#","rect":[40,190,1000,1560],"fit":"contain""#);
        assert!(
            (r[2] - 1000.0).abs() < 1e-9 && (r[3] - 1000.0 * 1551.0 / 1280.0).abs() < 1e-9 && w == whole,
            "{r:?}"
        );
        assert!((r[1] - (190.0 + (1560.0 - r[3]) / 2.0)).abs() < 1e-9);
        // Fill stretches only when asked for.
        assert_eq!(
            placed(r#","rect":[40,190,1000,1560],"fit":"fill""#),
            ([40.0, 190.0, 1000.0, 1560.0], whole)
        );
        // A box of the picture's own shape draws it exactly there, as before.
        assert_eq!(placed(r#","rect":[0,0,640,775.5]"#), ([0.0, 0.0, 640.0, 775.5], whole));
        // Without a box nothing changes: contain in the frame by default.
        let (r, w) = placed("");
        assert!(
            (r[2] - 1080.0).abs() < 1e-9 && (r[0]).abs() < 1e-9 && w == whole,
            "{r:?}"
        );
    }

    #[test]
    fn sequence_frames_land_on_boundaries_after_offsets() {
        let node: Node =
            serde_json::from_str(r#"{"op":"image","params":{"src":"f{frame:03}.png","first_frame":5}}"#).unwrap();
        // Local times of frames under a 0.37 s offset; some land a hair
        // under their boundary (f / 30 * 30 < f).
        let under = (0..300u32)
            .filter(|&f| ((f as f64 / 30.0 + 0.37) - 0.37) * 30.0 < f as f64)
            .count();
        assert!(under > 0);
        for f in 0..300u32 {
            let lt = (f as f64 / 30.0 + 0.37) - 0.37;
            assert_eq!(
                sequence_path("f{frame}.png", &node, lt, 30.0),
                format!("f{}.png", f + 5),
                "frame {f}"
            );
        }
    }

    use super::*;

    #[test]
    fn every_op_packs_its_declared_size() {
        let fmt = Format {
            width: 64,
            height: 32,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        for def in OPS {
            let node = Node {
                op: def.name.into(),
                ..Default::default()
            };
            let mut out = Vec::new();
            pack(def, "n", &node, &fmt, 0.0, None, &mut out).unwrap();
            assert_eq!(out.len(), def.params, "{}", def.func);
        }
    }

    #[test]
    fn colors_are_linearized_and_premultiplied() {
        let mut node = Node {
            op: "solid".into(),
            ..Default::default()
        };
        node.params.insert("color".into(), Param::Text("#ffffff80".into()));
        let fmt = Format {
            width: 1,
            height: 1,
            fps: 1.0,
            duration: 1.0,
            motion_blur: None,
        };
        let mut out = Vec::new();
        pack(resolve("n", &node).unwrap(), "n", &node, &fmt, 0.0, None, &mut out).unwrap();
        let a = 128.0 / 255.0;
        assert!((out[0] - a as f32).abs() < 1e-6);
        assert!((out[3] - a as f32).abs() < 1e-6);
    }

    #[test]
    fn homography_maps_corners() {
        let from = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let to = [[1.0, 2.0], [12.0, 1.0], [11.0, 13.0], [0.0, 9.0]];
        let h = homography(&from, &to).unwrap();
        for i in 0..4 {
            let (x, y) = (from[i][0], from[i][1]);
            let w = h[6] * x + h[7] * y + h[8];
            let u = (h[0] * x + h[1] * y + h[2]) / w;
            let v = (h[3] * x + h[4] * y + h[5]) / w;
            assert!((u - to[i][0]).abs() < 1e-9 && (v - to[i][1]).abs() < 1e-9);
        }
    }

    /// A pin in perspective packs a homography that puts all of its quad in
    /// front (w > 0, as the shader asks) and inside the source, wherever the
    /// quad's horizon falls. Solved in frame px with h33 = 1, a card lying
    /// flat with its horizon below the frame's top-left corner came out
    /// wholly behind (Reel 04's book cover, horizon at y 882), and with the
    /// horizon through that corner there was no solution.
    #[test]
    fn a_pin_is_in_front_wherever_its_horizon_falls() {
        let fmt = Format {
            width: 1080,
            height: 1920,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        let book = [420.0, 1290.0, 640.0, 1282.0, 668.0, 1372.0, 398.0, 1384.0];
        // Sides meeting 40 px above the far edge: the horizon is y 0 at dy -40.
        let card = [60.0, 80.0, 100.0, 80.0, 120.0, 120.0, 40.0, 120.0];
        let mut quads = vec![];
        for dy in [-990.0, -400.0, 0.0, 300.0] {
            quads.push((book, [0.0, 0.0, 260.0, 330.0], dy));
        }
        for dy in [-60.0, -40.0, 0.0, 1000.0] {
            quads.push((card, [0.0, 0.0, 40.0, 40.0], dy));
        }
        // A source rect away from the frame's origin.
        quads.push((book, [500.0, 700.0, 260.0, 330.0], 0.0));
        for (c, src, dy) in quads {
            let c: Vec<f64> = c.iter().enumerate().map(|(i, v)| v + dy * (i % 2) as f64).collect();
            let node: Node = serde_json::from_value(serde_json::json!({"op":"corner_pin",
                "params":{"corners":c,"source_rect":src}}))
            .unwrap();
            let mut h = Vec::new();
            pack(resolve("n", &node).unwrap(), "n", &node, &fmt, 0.0, None, &mut h).unwrap();
            // As the shader reads it, in f32.
            let at = |x: f32, y: f32| {
                let q = [0, 3, 6].map(|r| h[r] * x + h[r + 1] * y + h[r + 2]);
                (q[2], q[0] / q[2], q[1] / q[2])
            };
            let mid = [0, 1].map(|k| (0..4).map(|i| c[i * 2 + k]).sum::<f64>() / 4.0);
            for i in 0..5 {
                // Each corner (pulled in a little) and the middle.
                let p = match i {
                    4 => mid,
                    _ => [0, 1].map(|k| mid[k] + (c[i * 2 + k] - mid[k]) * 0.98),
                };
                let (w, x, y) = at(p[0] as f32, p[1] as f32);
                let inside = (src[0]..=src[0] + src[2]).contains(&(x as f64))
                    && (src[1]..=src[1] + src[3]).contains(&(y as f64));
                assert!(
                    w > 1e-6 && inside,
                    "{c:?} from {src:?}, point {p:?}: w {w}, at ({x}, {y})"
                );
            }
        }
    }

    /// A pin shows its source rect only, inside its quad: the packed edges
    /// keep exactly the points the homography takes into the rect. It maps
    /// the whole plane, so without them the source around the rect showed
    /// around the quad, and a quad nearly edge-on squeezed all of it toward
    /// its horizon, in the picture beside it (Dexter's print shot). Corners
    /// that are no convex quad show nothing.
    #[test]
    fn a_pin_keeps_to_its_quad() {
        let fmt = Format {
            width: 1920,
            height: 1080,
            fps: 60.0,
            duration: 1.0,
            motion_blur: None,
        };
        let packed = |c: [f64; 8], src: [f64; 4]| {
            let node: Node = serde_json::from_value(serde_json::json!({"op":"corner_pin",
                "params":{"corners":c,"source_rect":src}}))
            .unwrap();
            let mut out = Vec::new();
            pack(resolve("n", &node).unwrap(), "n", &node, &fmt, 0.0, None, &mut out).unwrap();
            out
        };
        // How far inside the quad's edges, and where in the source (w > 0),
        // as the shader reads them, in f32.
        let inside = |h: &[f32], x: f32, y: f32| {
            (0..4)
                .map(|i| h[10 + 3 * i] * x + h[11 + 3 * i] * y + h[12 + 3 * i])
                .fold(f32::MAX, f32::min)
        };
        let maps = |h: &[f32], x: f32, y: f32| {
            let q = [0, 3, 6].map(|r| h[r] * x + h[r + 1] * y + h[r + 2]);
            (q[2] > 1e-6).then(|| (q[0] / q[2], q[1] / q[2]))
        };
        let src = [0.0, 0.0, 200.0, 300.0];
        for c in [
            // The print shot's page, turned a little.
            [800.0, 300.0, 1010.0, 290.0, 1012.0, 610.0, 800.0, 600.0],
            // Nearly edge-on, its horizon at x 710 (the ghost was between).
            [800.0, 300.0, 830.0, 250.0, 830.0, 650.0, 800.0, 600.0],
            // The same the other way round (its back), and a card lying flat.
            [800.0, 300.0, 800.0, 600.0, 830.0, 650.0, 830.0, 250.0],
            [420.0, 890.0, 640.0, 882.0, 668.0, 972.0, 398.0, 984.0],
        ] {
            let h = packed(c, src);
            let (mut kept, mut ghost) = (0, 0);
            for y in (0..1080).step_by(3) {
                for x in (0..1920).step_by(3) {
                    let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                    let d = inside(&h, x, y);
                    let into = maps(&h, x, y).map(|(u, v)| {
                        let (u, v) = (u as f64, v as f64);
                        (u - src[0])
                            .min(src[0] + src[2] - u)
                            .min(v - src[1])
                            .min(src[1] + src[3] - v)
                    });
                    // (Within a hair of an edge either way will do.)
                    if d.abs() < 0.05 || into.is_some_and(|i| i.abs() < 0.05) {
                        continue;
                    }
                    let shows = into.is_some_and(|i| i > 0.0);
                    assert_eq!(
                        d > 0.0,
                        shows,
                        "{c:?} at ({x}, {y}): {d} inside, maps {:?}",
                        maps(&h, x, y)
                    );
                    kept += shows as usize;
                    ghost += into.is_some() as usize - shows as usize;
                }
            }
            assert!(kept > 100 && ghost > 1000, "{c:?}: {kept} points kept, {ghost} cut");
        }
        // Crossed, dented, and with three corners on a line: nothing.
        for c in [
            [800.0, 300.0, 1010.0, 290.0, 800.0, 600.0, 1012.0, 610.0],
            [800.0, 300.0, 1010.0, 290.0, 880.0, 380.0, 800.0, 600.0],
            [800.0, 300.0, 900.0, 300.0, 1000.0, 300.0, 800.0, 600.0],
        ] {
            let h = packed(c, src);
            assert_eq!(h.len(), 22);
            assert!(
                inside(&h, 900.0, 400.0) < -1e8 && maps(&h, 900.0, 400.0).is_none(),
                "{c:?}: {h:?}"
            );
        }
    }

    #[test]
    fn affine_inverse_roundtrips() {
        let m = Affine::translate(5.0, 3.0)
            .mul(Affine::rotate(0.7))
            .mul(Affine::scale(2.0, 0.5));
        let (x, y) = m.apply(3.0, -4.0);
        let (bx, by) = m.inverse().unwrap().apply(x, y);
        assert!((bx - 3.0).abs() < 1e-9 && (by + 4.0).abs() < 1e-9);
    }

    /// A layer that grows from zero scale (or a pin that unfolds from a
    /// point) shows nothing at that moment instead of failing the render:
    /// every point maps far outside it, and it has no bounds.
    #[test]
    fn zero_scale_shows_nothing() {
        let fmt = Format {
            width: 64,
            height: 32,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        let grows: Node = serde_json::from_str(
            r#"{"op":"transform","params":{"scale":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[1,1]}]}}}"#,
        )
        .unwrap();
        let unfolds: Node = serde_json::from_str(
            r#"{"op":"corner_pin","params":{"corners":{"keys":[{"t":0,"v":[9,9,9,9,9,9,9,9]},{"t":1,"v":[0,0,64,0,64,32,0,32]}]}}}"#,
        )
        .unwrap();
        let shape = [10.0, 10.0, 20.0, 20.0];
        for node in [&grows, &unfolds] {
            let def = resolve("n", node).unwrap();
            let mut out = Vec::new();
            pack(def, "n", node, &fmt, 0.0, None, &mut out).unwrap();
            assert_eq!(out.len(), def.params, "{}", def.func);
            assert!(out.iter().all(|x| x.is_finite()), "{}: {out:?}", def.func);
            // Grown halfway it is drawn as usual.
            out.clear();
            pack(def, "n", node, &fmt, 0.5, None, &mut out).unwrap();
            assert!(out.iter().any(|x| *x != 0.0), "{}: {out:?}", def.func);
        }
        let mut out = Vec::new();
        pack(resolve("n", &grows).unwrap(), "n", &grows, &fmt, 0.0, None, &mut out).unwrap();
        let (x, y) = (
            out[0] * 20.0 + out[2] * 7.0 + out[4],
            out[1] * 20.0 + out[3] * 7.0 + out[5],
        );
        assert!(x < -1e8 && y < -1e8, "({x}, {y})");
        let def = resolve("n", &grows).unwrap();
        assert_eq!(bounds(def, &grows, &fmt, 0.0, &[shape], None), EMPTY);
        assert_eq!(bounds(def, &grows, &fmt, 0.0, &[UNBOUNDED], None), EMPTY);
        let half = bounds(def, &grows, &fmt, 0.5, &[shape], None);
        assert!(half[0] < half[2] && half[1] < half[3], "{half:?}");
    }

    /// What `opaque` knows hides what is under it, and what it leaves
    /// alone: translucent colors, outlines, type, pictures, faded or
    /// blended layers, turned rects.
    #[test]
    fn opaque_rects_hide_only_what_is_covered() {
        let fmt = Format {
            width: 480,
            height: 270,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        let at = |json: &str, inputs: &[Rect]| {
            let node: Node = serde_json::from_str(json).unwrap();
            opaque(resolve("n", &node).unwrap(), &node, &fmt, 0.0, inputs)
        };
        assert_eq!(at(r##"{"op":"solid","params":{"color":"#102030"}}"##, &[]), UNBOUNDED);
        assert_eq!(at(r##"{"op":"solid","params":{"color":"#10203080"}}"##, &[]), EMPTY);
        assert_eq!(
            at(r##"{"op":"gradient","params":{"stops":"0:#000000, 1:#ffffff"}}"##, &[]),
            UNBOUNDED
        );
        assert_eq!(
            at(
                r##"{"op":"gradient","params":{"stops":"0:#000000, 1:#ffffff00"}}"##,
                &[]
            ),
            EMPTY
        );
        assert_eq!(at(r#"{"op":"text","params":{"text":"Hi"}}"#, &[]), EMPTY);
        assert_eq!(at(r#"{"op":"image","params":{"src":"a.png"}}"#, &[]), EMPTY);
        // A filled rect, short of its soft edge; an outline hides nothing.
        let rect = at(
            r##"{"op":"shape","params":{"size":[200,100],"center":[240,135],"color":"#ffffff"}}"##,
            &[],
        );
        assert!(
            contains([140.0, 85.0, 340.0, 185.0], rect) && contains(rect, [145.0, 90.0, 335.0, 180.0]),
            "{rect:?}"
        );
        assert_eq!(
            at(
                r##"{"op":"shape","params":{"size":[200,100],"color":"#ffffff","stroke":4}}"##,
                &[]
            ),
            EMPTY
        );
        // Turned, it keeps the square inside its inscribed circle.
        let turned = at(
            r##"{"op":"shape","params":{"size":[200,100],"center":[240,135],"color":"#ffffff","rotation":30}}"##,
            &[],
        );
        assert!(
            contains([240.0 - 36.0, 135.0 - 36.0, 240.0 + 36.0, 135.0 + 36.0], turned),
            "{turned:?}"
        );
        // Composites: an opaque bg or a whole fg; faded fgs and other
        // modes don't hide the bg.
        let over = r#"{"op":"over","inputs":{"fg":"a","bg":"b"}}"#;
        assert_eq!(at(over, &[EMPTY, UNBOUNDED]), UNBOUNDED);
        assert_eq!(at(over, &[rect, EMPTY]), rect);
        let node = |json: &str| -> Node { serde_json::from_str(json).unwrap() };
        let hides = |json: &str| {
            let n = node(json);
            hidden_bg(resolve("n", &n).unwrap(), &n, 0.0, UNBOUNDED)
        };
        assert_eq!(hides(over), UNBOUNDED);
        assert_eq!(
            hides(r#"{"op":"over","inputs":{"fg":"a","bg":"b"},"params":{"opacity":0.9}}"#),
            EMPTY
        );
        assert_eq!(hides(r#"{"op":"blend","inputs":{"fg":"a","bg":"b"}}"#), UNBOUNDED);
        assert_eq!(
            hides(r#"{"op":"blend","inputs":{"fg":"a","bg":"b"},"params":{"mode":"multiply"}}"#),
            EMPTY
        );
        assert_eq!(hides(r#"{"op":"mix","inputs":{"a":"a","b":"b"}}"#), EMPTY);
        // A cropped solid, moved: still upright; turned: unknown.
        let crop = at(
            r#"{"op":"crop","inputs":{"source":"s"},"params":{"rect":[0,0,200,270]}}"#,
            &[UNBOUNDED],
        );
        assert!(
            contains([0.0, 0.0, 200.0, 270.0], crop) && contains(crop, [4.0, 4.0, 196.0, 266.0]),
            "{crop:?}"
        );
        let moved = at(
            r#"{"op":"transform","inputs":{"source":"c"},"params":{"position":[340,135]}}"#,
            &[crop],
        );
        assert!(
            contains([100.0, 0.0, 300.0, 270.0], moved) && contains(moved, [106.0, 6.0, 294.0, 264.0]),
            "{moved:?}"
        );
        let turned = at(
            r#"{"op":"transform","inputs":{"source":"c"},"params":{"rotation":10}}"#,
            &[crop],
        );
        assert_eq!(turned, EMPTY);
        assert_eq!(
            at(
                r#"{"op":"transform","inputs":{"source":"c"},"params":{"rotation":10}}"#,
                &[UNBOUNDED]
            ),
            UNBOUNDED
        );
        assert_eq!(
            at(
                r#"{"op":"transform","inputs":{"source":"c"},"params":{"scale":0}}"#,
                &[UNBOUNDED]
            ),
            EMPTY
        );
    }
}
