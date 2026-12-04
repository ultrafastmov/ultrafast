//! What 3D needs to be drawn flat: a camera that may have no perspective,
//! meshes of many blocks at once, and 2D layers pinned to points of a scene.

use crate::expand::Expansion;
use crate::looks::{Value, clear, node, worked_all};
use crate::ops;
use crate::scene3d::{Mat4, MeshData, Params, apply, primitive};
use std::hash::{Hash, Hasher};
use ultrafast_graph::{Document, Flat, Format, Node, NodeId, Param, Timing};

/// A 3D camera at a moment.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    up: [f32; 3],
    fov: f32,
    near: f32,
    far: f32,
    /// World units the frame's height shows, without perspective.
    height: Option<f32>,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            eye: [0.0, 0.0, 5.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            fov: 45.0,
            near: 0.1,
            far: 1000.0,
            height: None,
        }
    }
}

/// Azimuth and elevation (degrees) of a named view. An isometric one looks
/// down a cube's diagonal.
fn named(view: &str) -> Option<[f32; 2]> {
    Some(match view {
        "isometric" => [45.0, 35.264_39],
        "dimetric" => [45.0, 30.0],
        "top" => [0.0, 90.0],
        "front" => [0.0, 0.0],
        "side" => [90.0, 0.0],
        _ => return None,
    })
}

impl Camera {
    /// `node` (a `camera`) at its time `t`, over what came before it.
    pub fn of(before: Camera, node: &Node, t: f64) -> Camera {
        let p = Params { node, t };
        let target = p.vec("target", before.target);
        let view = p.text("view").and_then(named);
        let orbit = node.params.contains_key("orbit");
        let mut c = Camera {
            eye: before.eye,
            target,
            up: p.vec("up", before.up),
            fov: p.num("fov", before.fov),
            near: p.num("near", before.near),
            far: p.num("far", before.far),
            height: before.height,
        };
        if orbit || view.is_some() {
            // Azimuth, elevation (degrees), distance around the target.
            let [az, el, dist] = match view {
                Some([az, el]) => p.vec("orbit", [az, el, 50.0]),
                None => p.vec("orbit", [0.0, 0.0, 5.0]),
            };
            let (az, el) = (az.to_radians(), el.to_radians());
            c.eye = [
                target[0] + dist * el.cos() * az.sin(),
                target[1] + dist * el.sin(),
                target[2] + dist * el.cos() * az.cos(),
            ];
            // Straight down, "up" is the way it would look from lower.
            if el.cos().abs() < 1e-3 && !node.params.contains_key("up") {
                c.up = [-az.sin(), 0.0, -az.cos()];
            }
        } else {
            c.eye = p.vec("position", before.eye);
        }
        let flat = match p.text("projection") {
            Some(s) => s == "orthographic",
            None => view.is_some(),
        };
        c.height = flat.then(|| p.num("height", 10.0).max(1e-4));
        c
    }

    /// World to clip space.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at(self.eye, self.target, self.up);
        let proj = match self.height {
            None => Mat4::perspective(self.fov, aspect, self.near, self.far),
            // (What is behind the eye is seen too: it has no place of its
            // own.)
            Some(h) => {
                let (n, f) = (-self.far, self.far);
                Mat4([
                    2.0 / (h * aspect),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    2.0 / h,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -1.0 / (f - n),
                    -n / (f - n),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ])
            }
        };
        proj.mul(&view)
    }

    /// Where shading sees from: without perspective every point is seen from
    /// the same side, as from very far away.
    pub fn seen_from(&self) -> [f32; 3] {
        match self.height {
            None => self.eye,
            Some(_) => std::array::from_fn(|k| self.target[k] + (self.eye[k] - self.target[k]) * 1e4),
        }
    }

    /// Where a point lands in the frame (px), and px per world unit there;
    /// None behind the camera.
    pub fn project(&self, p: [f32; 3], fmt: &Format) -> Option<([f64; 2], f64)> {
        let (w, h) = (fmt.width as f64, fmt.height as f64);
        let m = self.view_proj((w / h.max(1.0)) as f32).0;
        let clip: [f64; 4] = std::array::from_fn(|r| {
            let row = &m[r * 4..r * 4 + 4];
            (row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]) as f64
        });
        if clip[3] <= 1e-3 {
            return None;
        }
        let at = [(clip[0] / clip[3] * 0.5 + 0.5) * w, (0.5 - clip[1] / clip[3] * 0.5) * h];
        let per = match self.height {
            Some(height) => h / height as f64,
            None => h / (2.0 * clip[3] * (self.fov as f64).to_radians().mul_add(0.5, 0.0).tan()),
        };
        Some((at, per))
    }
}

/// A block's solid, around the middle of a unit box.
fn solid(kind: &str, segments: usize) -> Option<MeshData> {
    let mut m = MeshData::default();
    let mut face = |pts: &[[f32; 3]]| {
        let (a, b, c) = (pts[0], pts[1], pts[2]);
        let u: [f32; 3] = std::array::from_fn(|k| b[k] - a[k]);
        let v: [f32; 3] = std::array::from_fn(|k| c[k] - a[k]);
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let n = n.map(|v| v / l);
        let base = (m.vertices.len() / 8) as u32;
        for p in pts {
            m.vertices.extend([p[0], p[1], p[2], n[0], n[1], n[2], 0.0, 0.0]);
        }
        for k in 1..pts.len() as u32 - 1 {
            m.indices.extend([base, base + k, base + k + 1]);
        }
    };
    let (a, b) = (-0.5, 0.5);
    match kind {
        // A gable: its ridge goes along x.
        "roof" => {
            let (l, r) = ([a, b, 0.0], [b, b, 0.0]);
            face(&[[a, a, b], [b, a, b], r, l]);
            face(&[[b, a, a], [a, a, a], l, r]);
            face(&[[b, a, b], [b, a, a], r]);
            face(&[[a, a, a], [a, a, b], l]);
        }
        // Four slopes to a ridge half as long.
        "hip" => {
            let (l, r) = ([-0.25, b, 0.0], [0.25, b, 0.0]);
            face(&[[a, a, b], [b, a, b], r, l]);
            face(&[[b, a, a], [a, a, a], l, r]);
            face(&[[b, a, b], [b, a, a], r]);
            face(&[[a, a, a], [a, a, b], l]);
        }
        "pyramid" => {
            let top = [0.0, b, 0.0];
            let base = [[a, a, b], [b, a, b], [b, a, a], [a, a, a]];
            for k in 0..4 {
                face(&[base[k], base[(k + 1) % 4], top]);
            }
        }
        // Half a ball, its flat side down.
        "dome" => {
            let (nu, nv) = ((segments * 2).max(6), (segments / 2).max(3));
            for j in 0..=nv {
                for i in 0..=nu {
                    let th = i as f32 / nu as f32 * std::f32::consts::TAU;
                    let ph = j as f32 / nv as f32 * std::f32::consts::FRAC_PI_2;
                    let n = [ph.sin() * th.sin(), ph.cos(), ph.sin() * th.cos()];
                    m.vertices
                        .extend([n[0] * 0.5, n[1] - 0.5, n[2] * 0.5, n[0], n[1], n[2], 0.0, 0.0]);
                }
            }
            let row = nu as u32 + 1;
            for j in 0..nv as u32 {
                for i in 0..nu as u32 {
                    let k = j * row + i;
                    m.indices.extend([k, k + row, k + 1, k + 1, k + row, k + row + 1]);
                }
            }
        }
        other => return primitive(other, segments),
    }
    Some(m)
}

/// The solids blocks may be.
pub(crate) const SOLIDS: &[&str] = &[
    "cube", "roof", "hip", "pyramid", "dome", "cylinder", "cone", "sphere", "plane", "torus",
];

/// A color of a mesh made of blocks: linear, straight, and what it gives off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ink {
    pub color: [f32; 4],
    pub emissive: [f32; 3],
}

/// Many blocks as one mesh, each vertex naming its block's color (its place
/// in the colors, as u).
pub(crate) struct Blocks {
    pub mesh: MeshData,
    pub inks: Vec<Ink>,
}

pub(crate) fn has_blocks(n: &Node) -> bool {
    n.op == "mesh" && !n.items.is_empty()
}

/// What its blocks are at `t`.
pub(crate) fn blocks_key(n: &Node, t: f64) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for k in ["primitive", "segments", "color", "emissive"] {
        if let Some(p) = n.params.get(k) {
            format!("{:?}", (k, p.eval(t), ops::text(n, k))).hash(&mut h);
        }
    }
    for i in &n.items {
        for (k, p) in &i.params {
            k.hash(&mut h);
            match p {
                Param::Text(s) => s.hash(&mut h),
                p => p
                    .eval(t)
                    .unwrap_or_default()
                    .iter()
                    .for_each(|v| v.to_bits().hash(&mut h)),
            }
        }
    }
    h.finish()
}

pub(crate) fn blocks(n: &Node, t: f64) -> Result<Blocks, (String, String)> {
    let of = Params { node: n, t };
    let kind = of.text("primitive").unwrap_or("cube").to_string();
    let segments = (of.num("segments", 32.0) as usize).min(crate::scene3d::MOST_SEGMENTS);
    let mut out = Blocks {
        mesh: MeshData::default(),
        inks: Vec::new(),
    };
    for (place, item) in n.items.iter().enumerate() {
        // (Read as a node's params are.)
        let as_node = Node {
            params: item.params.clone(),
            ..Default::default()
        };
        let p = Params { node: &as_node, t };
        let kind = p.text("primitive").unwrap_or(&kind);
        let m = solid(kind, segments).ok_or_else(|| {
            (
                item.name(place),
                format!("unknown primitive `{kind}` ({})", SOLIDS.join(", ")),
            )
        })?;
        let size = p.vec("size", [1.0; 3]);
        let at = p.vec("at", [0.0; 3]);
        let turn = match p.node.params.get("rotation").and_then(|r| r.eval(t)) {
            Some(v) if v.len() >= 3 => [v[0] as f32, v[1] as f32, v[2] as f32],
            Some(v) if !v.is_empty() => [0.0, v[0] as f32, 0.0],
            _ => [0.0; 3],
        };
        // `at` is the middle of its underside.
        let model = Mat4::translate(at[0], at[1], at[2])
            .mul(&Mat4::rotate_xyz(turn))
            .mul(&Mat4::translate(0.0, size[1] / 2.0, 0.0))
            .mul(&Mat4::scale(size[0], size[1], size[2]));
        let normal = model.inverse_affine().transpose();
        let ink = Ink {
            color: p.color("color", of.color("color", [0.8, 0.8, 0.8, 1.0])),
            emissive: {
                let e = p.color("emissive", of.color("emissive", [0.0, 0.0, 0.0, 1.0]));
                [e[0], e[1], e[2]]
            },
        };
        let k = out.inks.iter().position(|i| *i == ink).unwrap_or_else(|| {
            out.inks.push(ink);
            out.inks.len() - 1
        });
        let base = (out.mesh.vertices.len() / 8) as u32;
        for v in m.vertices.chunks_exact(8) {
            let q = apply(&model, [v[0], v[1], v[2]], 1.0);
            let d = apply(&normal, [v[3], v[4], v[5]], 0.0);
            out.mesh
                .vertices
                .extend([q[0], q[1], q[2], d[0], d[1], d[2], k as f32, 0.0]);
        }
        out.mesh.indices.extend(m.indices.iter().map(|i| base + i));
    }
    Ok(out)
}

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == "pin3d")
}

/// Every `pin3d` of `doc` as a transform that follows its point.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == "pin3d") {
        match pin(id, n, doc) {
            Ok(nodes) => d.nodes.extend(nodes),
            Err(why) => {
                problems.push((id.clone(), why));
                d.nodes.insert(id.clone(), clear());
            }
        }
    }
    (d, problems)
}

/// The hidden params of a `render3d` that draws only what stands in front of
/// a pinned layer: the point that is pinned, and the layer's place in the
/// frame (position, scale, anchor) and box (x, y, w, h, as it is drawn).
pub(crate) const BEFORE: &str = "_before";
const PUT: &str = "_put";
pub(crate) const BOX: &str = "_box";

fn pin(id: &str, n: &Node, doc: &Document) -> Result<Vec<(NodeId, Node)>, String> {
    let Some(source) = n.inputs.get("source").cloned() else {
        return Err("`pin3d` needs an input `source`: the layer it pins".into());
    };
    let scene = n.inputs.get("scene").and_then(|s| doc.nodes.get(s));
    let Some(scene) = scene.filter(|s| s.op == "render3d") else {
        return Err("`pin3d` needs an input `scene`: the `render3d` it is pinned in, in the same graph".into());
    };
    let cameras: Vec<Node> = scene
        .inputs
        .values()
        .filter_map(|s| doc.nodes.get(s))
        .filter(|c| c.op == "camera")
        .cloned()
        .collect();
    let at = Value::of(n, "at", &[0.0, 0.0, 0.0]);
    let units = Value::of(n, "units", &[0.0]);
    let offset = Value::of(n, "offset", &[0.0, 0.0]);
    let anchor = Value::of(n, "anchor", &[0.0, 0.0]);
    let local = |t: f64, timing: Option<Timing>| timing.map_or(t, |x| x.local(t));
    let moves = cameras.iter().any(Node::is_animated) || [&at, &units, &offset, &anchor].iter().any(|v| v.animated());
    let (fmt, mine) = (doc.format, n.timing);
    // Its place in the frame and scale, and where in the scene it stands, at
    // a time of the graph it is in.
    let (a, u, o) = (at.clone(), units.clone(), offset.clone());
    let place = move |t: f64| {
        let cam = cameras
            .iter()
            .fold(Camera::default(), |before, c| Camera::of(before, c, local(t, c.timing)));
        let lt = local(t, mine);
        let p = a.at(lt);
        let o = o.at(lt);
        let there = match cam.project([p[0] as f32, p[1] as f32, p[2] as f32], &fmt) {
            Some((q, per)) => {
                let u = u.num(lt);
                [q[0] + o[0], q[1] + o[1], if u > 0.0 { per / u } else { 1.0 }]
            }
            // (Behind the camera it is nowhere.)
            None => [0.0, 0.0, 0.0],
        };
        (there, [p[0], p[1], p[2]])
    };
    let put = place.clone();
    let params = worked_all(&[], moves, &[2, 1], move |t| put(t).0.to_vec());
    let mut t = node(
        "transform",
        [
            ("position", params[0].clone()),
            ("scale", params[1].clone()),
            (
                "anchor",
                n.params.get("anchor").cloned().unwrap_or(Param::Vector(vec![0.0, 0.0])),
            ),
        ],
        [("source", source)],
    );
    t.timing = None;
    let window = n.timing.filter(Timing::has_window);
    // A thing that stands in the scene at its size is hidden by what stands
    // in front of it; a label isn't.
    let stands = units.animated() || units.num(0.0) > 0.0;
    let behind = match n.params.get("behind") {
        Some(Param::Bool(b)) => *b,
        _ => stands,
    };
    let mut out = Vec::new();
    let shown = match (window, behind) {
        (None, false) => return Ok(vec![(id.to_string(), t)]),
        (Some(_), _) => format!("{id}/shown"),
        (None, true) => id.to_string(),
    };
    if behind {
        let (pinned, front) = (format!("{id}/pinned"), format!("{id}/front"));
        let mut f = scene.clone();
        for k in ["aperture", "focus"] {
            f.params.remove(k);
        }
        f.params.insert("background".into(), Param::Text("#00000000".into()));
        // (Its params are on the scene's clock.)
        let clock = scene.timing;
        let graph = move |l: f64| match clock {
            Some(c) if c.speed != 0.0 => l / c.speed + c.offset,
            Some(c) => c.offset,
            None => l,
        };
        let hidden = worked_all(&[], moves, &[3, 5], move |l| {
            let t = graph(l);
            let (put, stands) = place(t);
            let a = anchor.at(local(t, mine));
            let mut v = stands.to_vec();
            v.extend([put[0], put[1], put[2], a[0], a[1]]);
            v
        });
        f.params.insert(BEFORE.into(), hidden[0].clone());
        f.params.insert(PUT.into(), hidden[1].clone());
        // What is in front of it, where it is drawn, and it where that isn't.
        let over = node(
            "composite",
            [("operator", Param::Text("atop".into()))],
            [("fg", front.clone()), ("bg", pinned.clone())],
        );
        out.extend([(pinned, t), (front, f), (shown.clone(), over)]);
    } else {
        out.push((shown.clone(), t));
    }
    if let Some(window) = window {
        let empty = format!("{id}/empty");
        let mut gate = node("mix", [("t", Param::Number(1.0))], [("a", empty.clone()), ("b", shown)]);
        gate.timing = Some(window);
        out.extend([(empty, clear()), (id.to_string(), gate)]);
    }
    Ok(out)
}

/// Whether a document laid out draws what stands in front of something.
pub(crate) fn fronts(doc: &Document) -> bool {
    doc.nodes.values().any(is_front)
}

pub(crate) fn is_front(n: &Node) -> bool {
    n.op == "render3d" && n.params.contains_key(BEFORE)
}

/// Finds how far each pinned layer goes, so what stands in front of it is
/// drawn only there.
pub(crate) fn attach(flat: &mut Flat, fonts: &mut crate::geom::Fonts, base: &std::path::Path) {
    let mut boxes = Vec::new();
    for (id, n) in &flat.doc.nodes {
        let (true, Some(front)) = (n.op == "composite", n.inputs.get("fg")) else {
            continue;
        };
        if !flat.doc.nodes.get(front).is_some_and(is_front) {
            continue;
        }
        let pinned = n.inputs.get("bg").and_then(|p| flat.doc.nodes.get(p));
        let Some(source) = pinned.and_then(|p| p.inputs.get("source")) else {
            continue;
        };
        let mine = flat.chains.get(id).cloned().unwrap_or_default();
        let b = crate::instances::fills(flat, source, &mine, fonts, base);
        // (It was looked at now and then: it may go a little further.)
        let more = [8.0 + 0.15 * (b[2] - b[0]), 8.0 + 0.15 * (b[3] - b[1])];
        let b = vec![
            b[0] - more[0],
            b[1] - more[1],
            b[2] - b[0] + 2.0 * more[0],
            b[3] - b[1] + 2.0 * more[1],
        ];
        boxes.push((front.clone(), b));
    }
    for (front, b) in boxes {
        if let Some(n) = flat.doc.nodes.get_mut(&front) {
            n.params.insert(BOX.into(), Param::Vector(b));
        }
    }
}

/// What a front draws: where in the frame (x0, y0, x1, y1), at a local time.
pub(crate) fn front_rect(n: &Node, t: f64) -> Option<[f64; 4]> {
    let v = n.params.get(PUT)?.eval(t)?;
    let [x, y, s, ax, ay] = v.as_slice() else { return None };
    let b = n.params.get(BOX)?.eval(t)?;
    let [bx, by, bw, bh] = b.as_slice() else { return None };
    let at = |p: f64, anchor: f64, o: f64| o + (p - anchor) * s;
    let (x0, x1) = (at(*bx, *ax, *x), at(bx + bw, *ax, *x));
    let (y0, y1) = (at(*by, *ay, *y), at(by + bh, *ay, *y));
    Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
}

/// What of a scene is in front of a point: what lies on the camera's side of
/// the upright plane through it, and above the ground it stands on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Cut {
    /// The plane's normal (toward the camera), and how far along it.
    pub normal: [f32; 3],
    pub along: f32,
    /// Higher than this.
    pub floor: f32,
}

impl Cut {
    pub fn of(n: &Node, t: f64, cam: &Camera) -> Option<Cut> {
        let v = n.params.get(BEFORE)?.eval(t)?;
        let [x, y, z] = v.as_slice() else { return None };
        let at = [*x as f32, *y as f32, *z as f32];
        let eye = match cam.height {
            // (Without perspective it looks the same way everywhere.)
            Some(_) => std::array::from_fn(|k| cam.eye[k] - cam.target[k]),
            None => std::array::from_fn::<f32, 3, _>(|k| cam.eye[k] - at[k]),
        };
        let flat = eye[0].hypot(eye[2]);
        let far = flat.hypot(eye[1]).max(1e-6);
        // Seen from right above, what is higher is in front.
        let normal = match flat / far > 0.05 {
            true => [eye[0] / flat, 0.0, eye[2] / flat],
            false => [0.0, 1.0, 0.0],
        };
        // A little nearer than it stands: not the wall it leans on, nor the
        // ground under its feet.
        let little = match cam.height {
            Some(h) => h * 1e-3,
            None => far * 1e-3,
        };
        Some(Cut {
            normal,
            along: (0..3).map(|k| normal[k] * at[k]).sum::<f32>() + little,
            floor: at[1] + little,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt() -> Format {
        Format {
            width: 1920,
            height: 1080,
            fps: 30.0,
            duration: 2.0,
            motion_blur: None,
        }
    }

    fn camera(params: &str) -> Camera {
        let n: Node = serde_json::from_str(&format!(r#"{{"op":"camera","params":{{{params}}}}}"#)).unwrap();
        Camera::of(Camera::default(), &n, 0.0)
    }

    #[test]
    fn an_isometric_view_shows_the_three_axes_alike() {
        let c = camera(r#""view":"isometric","height":18"#);
        let o = c.project([0.0; 3], &fmt()).unwrap();
        assert!((o.0[0] - 960.0).abs() < 1e-2 && (o.0[1] - 540.0).abs() < 1e-2, "{o:?}");
        assert!((o.1 - 60.0).abs() < 1e-9);
        let long = |p: [f32; 3]| {
            let q = c.project(p, &fmt()).unwrap().0;
            (q[0] - o.0[0]).hypot(q[1] - o.0[1])
        };
        let (x, y, z) = (long([1.0, 0.0, 0.0]), long([0.0, 1.0, 0.0]), long([0.0, 0.0, 1.0]));
        assert!((x - y).abs() < 0.01 && (y - z).abs() < 0.01, "{x} {y} {z}");
        // Far away is as large as near.
        let q = c.project([100.0, 0.0, 0.0], &fmt()).unwrap().0;
        assert!(((q[0] - o.0[0]).hypot(q[1] - o.0[1]) - 100.0 * x).abs() < 0.1);
        // From above, what is farther back is higher in the frame.
        let top = camera(r#""view":"top","height":10"#);
        let q = top.project([0.0, 0.0, -2.0], &fmt()).unwrap().0;
        assert!(
            (q[1] - (540.0 - 216.0)).abs() < 0.1 && (q[0] - 960.0).abs() < 0.1,
            "{q:?}"
        );
    }

    #[test]
    fn a_perspective_camera_is_as_before() {
        let c = camera(r#""position":[0,0,5]"#);
        let (q, per) = c.project([0.0, 1.0, 0.0], &fmt()).unwrap();
        // At 5 units a 45 degree view is 4.142 units high.
        let px = 1080.0 / (2.0 * 5.0 * 22.5f64.to_radians().tan());
        assert!(
            (q[1] - (540.0 - px)).abs() < 0.1 && (per - px).abs() < 0.1,
            "{q:?} {per}"
        );
        assert!(c.project([0.0, 0.0, 9.0], &fmt()).is_none());
    }

    fn pinned(params: &str) -> Document {
        let text = format!(
            r##"{{"version":1,"format":{{"width":1920,"height":1080,"fps":30,"duration":2}},"output":"all",
            "nodes":{{"cam":{{"op":"camera","params":{{"view":"isometric","height":18,"target":{{"keys":[[0,[0,0,0]],[2,[4,0,0]]]}}}}}},
            "house":{{"op":"mesh","items":[{{"at":[0,0,0],"size":[4,3,2]}}]}},
            "city":{{"op":"render3d","inputs":{{"a":"house","b":"cam"}},"params":{{"background":"#ddeeff"}},"timing":{{"offset":0.5}}}},
            "man":{{"op":"path","params":{{"d":"M-20 -100L20 -100L20 0L-20 0Z"}}}},
            "there":{{"op":"pin3d","inputs":{{"source":"man","scene":"city"}},"params":{{"at":[1,0,-4]{params}}}}},
            "all":{{"op":"over","inputs":["city","there"]}}}}}}"##
        );
        Document::from_json(&text).unwrap()
    }

    #[test]
    fn a_person_is_hidden_by_what_stands_in_front_and_a_label_isnt() {
        let (d, bad) = expand(&pinned(""));
        assert!(bad.is_empty() && d.nodes["there"].op == "transform", "{bad:?}");
        let (d, _) = expand(&pinned(r#","units":60,"behind":false"#));
        assert_eq!(d.nodes["there"].op, "transform");
        let (d, _) = expand(&pinned(r#","units":60"#));
        let over = &d.nodes["there"];
        assert_eq!(
            (over.op.as_str(), &over.params["operator"]),
            ("composite", &Param::Text("atop".into()))
        );
        assert_eq!(
            (over.inputs["fg"].as_str(), over.inputs["bg"].as_str()),
            ("there/front", "there/pinned")
        );
        let f = &d.nodes["there/front"];
        assert!(is_front(f) && !is_front(&d.nodes["city"]));
        assert_eq!(f.params["background"], Param::Text("#00000000".into()));
        assert_eq!(f.inputs, d.nodes["city"].inputs);
        // Where it is drawn: where the person is, on the scene's own clock.
        let (mut f, p) = (f.clone(), &d.nodes["there/pinned"]);
        f.params
            .insert(BOX.into(), Param::Vector(vec![-20.0, -100.0, 40.0, 100.0]));
        for t in [0.5, 1.0, 1.7] {
            let m = ops::transform_affine(p, &d.format, t);
            let ((x0, y0), (x1, y1)) = (m.apply(-20.0, -100.0), m.apply(20.0, 0.0));
            let r = front_rect(&f, t - 0.5).unwrap();
            let want = [x0, y0, x1, y1];
            assert!((0..4).all(|k| (r[k] - want[k]).abs() < 1e-6), "{r:?} {want:?}");
        }
        assert_eq!(f.params[BEFORE].eval(0.0).unwrap(), [1.0, 0.0, -4.0]);
        // In a window, it is gone outside it.
        let mut timed = pinned(r#","units":60"#);
        timed.nodes.get_mut("there").unwrap().timing = Some(Timing {
            in_point: Some(1.0),
            ..Default::default()
        });
        let (d, _) = expand(&timed);
        assert_eq!(d.nodes["there"].op, "mix");
        assert_eq!(d.nodes["there"].inputs["b"], "there/shown");
        assert_eq!(d.nodes["there/shown"].op, "composite");
    }

    #[test]
    fn what_is_in_front_is_on_the_cameras_side_and_above_the_ground() {
        let front = |p: [f32; 3], cam: &Camera, at: &str| {
            let n: Node = serde_json::from_str(&format!(r#"{{"op":"render3d","params":{{"_before":{at}}}}}"#)).unwrap();
            let c = Cut::of(&n, 0.0, cam).unwrap();
            (0..3).map(|k| c.normal[k] * p[k]).sum::<f32>() > c.along && p[1] > c.floor
        };
        // Looking along (-1, -1, -1): the camera is toward +x and +z.
        let iso = camera(r#""view":"isometric","height":18"#);
        let at = "[2,0,2]";
        assert!(front([4.0, 1.0, 3.0], &iso, at));
        assert!(!front([0.0, 1.0, 0.0], &iso, at));
        // The wall they lean on is not, however high, nor the ground.
        assert!(!front([1.9, 9.0, 1.9], &iso, at));
        assert!(!front([4.0, 0.0, 3.0], &iso, at));
        // From above: the roof over them.
        let top = camera(r#""view":"top","height":10"#);
        assert!(front([2.0, 3.0, 2.0], &top, at) && !front([2.0, 0.0, 2.0], &top, at));
        // With perspective, as seen from there.
        let near = camera(r#""position":[2,1,10]"#);
        assert!(front([2.0, 1.0, 5.0], &near, at) && !front([2.0, 1.0, 1.0], &near, at));
    }

    #[test]
    fn blocks_are_one_mesh_and_share_colors() {
        let n: Node = serde_json::from_str(
            r##"{"op":"mesh","params":{"color":"#ff0000"},"items":[{"at":[0,0,0],"size":[4,3,2]},{"at":[6,1,0],"size":[2,2,2],"primitive":"roof","color":"#00ff00"},
            {"at":[9,0,0],"primitive":"dome"},{"at":[12,0,0],"primitive":"hip"},{"at":[15,0,0],"primitive":"pyramid"}]}"##,
        )
        .unwrap();
        let b = blocks(&n, 0.0).unwrap();
        assert_eq!(b.inks.len(), 2);
        let verts: Vec<&[f32]> = b.mesh.vertices.chunks_exact(8).collect();
        assert!(b.mesh.indices.iter().all(|i| (*i as usize) < verts.len()));
        // The first stands on its place.
        let of = |k: usize, lo: bool| {
            let f = verts[..24].iter().map(|v| v[k]);
            if lo {
                f.fold(f32::MAX, f32::min)
            } else {
                f.fold(f32::MIN, f32::max)
            }
        };
        assert_eq!(
            (of(0, true), of(0, false), of(1, true), of(1, false)),
            (-2.0, 2.0, 0.0, 3.0)
        );
        // Every normal points out of its solid (the middle of each is inside).
        for (item, span) in [(1, 24..24 + 14)] {
            let mid = [6.0, 1.5, 0.0];
            for v in &verts[span.clone()] {
                let d: f32 = (0..3).map(|k| (v[k] - mid[k]) * v[3 + k]).sum();
                assert!(d > 0.0, "item {item}: {v:?}");
            }
        }
        let bad: Node = serde_json::from_str(r#"{"op":"mesh","items":[{"id":"x","primitive":"blob"}]}"#).unwrap();
        assert_eq!(blocks(&bad, 0.0).err().unwrap().0, "x");
        assert_ne!(blocks_key(&n, 0.0), blocks_key(&bad, 0.0));
    }
}
