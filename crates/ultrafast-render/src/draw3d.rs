//! The 3D pass: meshes, lights and a camera, with depth, shadows and depth
//! of field.

use super::*;

/// The most triangles a 3D scene draws. (Films' scenes draw 74,000 at most; 60
/// round solids of 256 rings, 16 million, took a driver that runs on the
/// processor more than 2 GB in one draw.)
pub(crate) const MOST_TRIANGLES: u64 = 2_000_000;

/// Hash of every parameter a 3D pass depends on, for static caching.
pub(crate) fn scene_key(plan: &Plan, g: &plan::Group, doc: &Document, t: At) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for &m in &g.nodes {
        let pn = &plan.nodes[m];
        let (lt, on) = local_time(pn, t);
        on.hash(&mut h);
        let node = &doc.nodes[&pn.id];
        geom::geometry_key(node, lt, &ops::Affine::IDENTITY).hash(&mut h);
        if flat3d::has_blocks(node) {
            flat3d::blocks_key(node, lt).hash(&mut h);
        }
    }
    h.finish()
}

/// The part of the frame a 3D pass draws (device texels).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Within {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    /// Nothing is to be drawn there.
    empty: bool,
}

impl Within {
    /// The frame's clip space to the part's.
    fn clip(&self, frame: [u32; 2]) -> scene3d::Mat4 {
        let (fw, fh) = (frame[0] as f32, frame[1] as f32);
        let (w, h) = (self.w as f32, self.h as f32);
        scene3d::Mat4([
            fw / w,
            0.0,
            0.0,
            (fw - 2.0 * self.x as f32) / w - 1.0,
            0.0,
            fh / h,
            0.0,
            1.0 - (fh - 2.0 * self.y as f32) / h,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ])
    }
}

impl Renderer {
    /// Largest on-screen movement (frame px) of any mesh's bounds between
    /// t0 and t1; infinite when it cannot tell (meshes not built yet,
    /// visibility changing, corners behind the camera).
    pub(crate) fn scene_motion_px(&self, plan: &Plan, g: &plan::Group, doc: &Document, t0: f64, t1: f64) -> f32 {
        use scene3d::Params;
        let Some(three) = self.three.as_ref() else {
            return f32::INFINITY;
        };
        let (fw, fh) = (doc.format.width as f32, doc.format.height as f32);
        let project = |t: f64| -> Option<Vec<[f32; 2]>> {
            let mut cam = flat3d::Camera::default();
            for &o in &g.nodes[..g.nodes.len() - 1] {
                let pn = &plan.nodes[o];
                let (lt, on) = local_time(pn, self.at(t));
                if pn.def.name == "camera" && on {
                    cam = flat3d::Camera::of(cam, &doc.nodes[&pn.id], lt);
                }
            }
            let vp = cam.view_proj(fw / fh.max(1.0));
            let mut pts = Vec::new();
            for &o in &g.nodes[..g.nodes.len() - 1] {
                let pn = &plan.nodes[o];
                if pn.def.name != "mesh" {
                    continue;
                }
                let (lt, on) = local_time(pn, self.at(t));
                if !on {
                    continue;
                }
                let node = &doc.nodes[&pn.id];
                // (Blocks that move: no telling from where they are now.)
                if flat3d::has_blocks(node) && node.is_animated() {
                    return None;
                }
                let [lo, hi] = three.meshes.get(&scene3d::mesh_key(node, &pn.id))?.3;
                let m = Params { node, t: lt }.model().0;
                let v = &vp.0;
                for corner in 0..8 {
                    let c = [
                        if corner & 1 == 0 { lo[0] } else { hi[0] },
                        if corner & 2 == 0 { lo[1] } else { hi[1] },
                        if corner & 4 == 0 { lo[2] } else { hi[2] },
                    ];
                    let w = [
                        m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3],
                        m[4] * c[0] + m[5] * c[1] + m[6] * c[2] + m[7],
                        m[8] * c[0] + m[9] * c[1] + m[10] * c[2] + m[11],
                        1.0,
                    ];
                    let clip: Vec<f32> = (0..4).map(|r| (0..4).map(|k| v[r * 4 + k] * w[k]).sum()).collect();
                    // Corners behind the camera (a ground plane) say nothing.
                    if clip[3] <= 1e-3 {
                        pts.push([f32::NAN, f32::NAN]);
                        continue;
                    }
                    pts.push([
                        (clip[0] / clip[3] * 0.5 + 0.5) * fw,
                        (0.5 - clip[1] / clip[3] * 0.5) * fh,
                    ]);
                }
            }
            Some(pts)
        };
        match (project(t0), project(t1)) {
            (Some(a), Some(b)) if a.len() == b.len() => a
                .iter()
                .zip(&b)
                .map(|(p, q)| {
                    let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                    if d.is_nan() { 0.0 } else { d }
                })
                .fold(0.0, f32::max),
            _ => f32::INFINITY,
        }
    }

    /// Where a group that draws what stands in front of a pinned layer draws
    /// (device texels x, y, w, h): no further than that layer goes, over the
    /// shutter when motion blur samples it. None: that layer is nowhere.
    fn front_area(&self, plan: &Plan, g: &plan::Group, doc: &Document, t: f64) -> Option<[u32; 4]> {
        let root = &plan.nodes[g.root];
        let node = &doc.nodes[&root.id];
        let v = self.view;
        let times = match self.mb_sample {
            Some((_, _, tc, span)) => vec![tc - span / 2.0, tc, tc + span / 2.0],
            None => vec![t],
        };
        let mut all = ops::EMPTY;
        for t in times {
            let (lt, on) = local_time(root, self.at(t));
            let r = flat3d::front_rect(node, lt).filter(|_| on);
            // (Not known: anywhere in the frame.)
            let r = match r {
                Some(r) => r,
                None if on && !node.params.contains_key(flat3d::BOX) => {
                    [0.0, 0.0, doc.format.width as f64, doc.format.height as f64]
                }
                None => continue,
            };
            all = ops::union(all, r);
        }
        let px = v.px as f64;
        let lo = |p: f64, most: u32| ((p / px).floor() - 1.0).clamp(0.0, most as f64) as u32;
        let hi = |p: f64, most: u32| ((p / px).ceil() + 1.0).clamp(0.0, most as f64) as u32;
        if all[0] >= all[2] || all[1] >= all[3] {
            return None;
        }
        let (x0, y0) = (lo(all[0], v.w), lo(all[1], v.h));
        let (x1, y1) = (hi(all[2], v.w), hi(all[3], v.h));
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        // In steps, so a walk doesn't need a texture of another size each
        // frame.
        let step = |n: u32| {
            let by = match n {
                0..=512 => 64,
                513..=1024 => 128,
                _ => 256,
            };
            n.div_ceil(by) * by
        };
        Some([x0, y0, step(x1 - x0), step(y1 - y0)])
    }

    /// Renders what of a scene stands in front of a layer pinned in it, as
    /// far as that layer goes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_front(
        &mut self,
        plan: &Plan,
        g: &plan::Group,
        inputs: &[Placed],
        prev: Option<Placed>,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<Placed, RenderError> {
        let area = self.front_area(plan, g, doc, t);
        let [x, y, w, h] = area.unwrap_or([0, 0, 64, 64]);
        let desc = TextureDesc {
            width: w,
            height: h,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        let tex = match prev {
            Some(p) if p.tex.desc() == desc => p.tex,
            Some(p) => {
                self.pool.give_back(p.tex);
                self.pool.lease(&self.device, desc)?
            }
            None => self.pool.lease(&self.device, desc)?,
        };
        let within = Within {
            x,
            y,
            w,
            h,
            empty: area.is_none(),
        };
        self.encode_render3d(plan, g, inputs, &tex, Some(within), doc, t, list)?;
        Ok(Placed {
            tex,
            origin: [x as f32 * self.view.px, y as f32 * self.view.px],
            scale: self.view.px,
        })
    }

    /// Renders a `render3d` group: every connected mesh, lit by the connected
    /// lights (the first directional light casts a shadow map), seen through
    /// the connected camera, with depth and 4x MSAA. `within`: only what
    /// stands in front of a pinned layer, only there.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_render3d(
        &mut self,
        plan: &Plan,
        g: &plan::Group,
        inputs: &[Placed],
        out: &Texture,
        within: Option<Within>,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        use scene3d::{Mat4, Params};
        let when = self.at(t);
        const SAMPLES: u32 = 4;
        const SHADOW: u32 = 2048;
        // Hard shadow edges take a finer map.
        const FLAT_SHADOW: u32 = 4096;
        let (fw, fh) = (doc.format.width, doc.format.height);
        // The scene draws on the device grid (the view's size); the shaders
        // place textures and find screen positions in its texels, and every
        // input texture is at the view's density.
        let v = self.view;
        let (dw, dh) = (v.w, v.h);
        let dev = |o: [f32; 2]| [o[0] / v.px, o[1] / v.px];
        if self.three.is_none() {
            let target = if self.device.backend() == "metal" {
                ultrafast_shaderc::Target::Metal
            } else {
                ultrafast_shaderc::Target::Spirv
            };
            use ultrafast_shaderc::Stage;
            let code = ultrafast_shaderc::Compiler::new()
                .compile_stages(
                    include_str!("../shaders/lib3d.slang"),
                    &[
                        ("vs_mesh", Stage::Vertex),
                        ("fs_mesh", Stage::Fragment),
                        ("vs_shadow", Stage::Vertex),
                        ("fs_shadow", Stage::Fragment),
                        ("fs_dist", Stage::Fragment),
                    ],
                    target,
                )
                .map_err(|e| RenderError::Setup(e.to_string()))?;
            let lib = self.device.library(&code.code)?;
            let pipeline = self.device.draw_pipeline(
                &lib,
                "vs_mesh",
                "fs_mesh",
                SAMPLES,
                true,
                ultrafast_gpu::Blend::Opaque,
                PixelFormat::Rgba16Float,
            )?;
            let shadow_pipeline = self.device.draw_pipeline(
                &lib,
                "vs_shadow",
                "fs_shadow",
                1,
                true,
                ultrafast_gpu::Blend::Opaque,
                PixelFormat::R32Float,
            )?;
            let dist_pipeline = self.device.draw_pipeline(
                &lib,
                "vs_shadow",
                "fs_dist",
                1,
                true,
                ultrafast_gpu::Blend::Opaque,
                PixelFormat::R32Float,
            )?;
            // 1x1 white RGBA16F (half 1.0 = 0x3c00).
            let one = 0x3c00u16.to_le_bytes();
            let white = self.device.upload_texture(
                TextureDesc {
                    width: 1,
                    height: 1,
                    format: PixelFormat::Rgba16Float,
                    cpu_readable: false,
                },
                &[one[0], one[1], one[0], one[1], one[0], one[1], one[0], one[1]],
            )?;
            let shadow_map = self.device.create_texture(TextureDesc {
                width: SHADOW,
                height: SHADOW,
                format: PixelFormat::R32Float,
                cpu_readable: false,
            })?;
            let shadow_depth = self
                .device
                .create_attachment(SHADOW, SHADOW, PixelFormat::Depth32Float, 1)?;
            self.three = Some(Three {
                pipeline,
                front_pipeline: None,
                shadow_pipeline,
                shadow_map,
                shadow_depth,
                shadow_of: 0,
                attachments: HashMap::new(),
                dist_pipeline,
                dof: None,
                white,
                meshes: HashMap::new(),
                blocks: HashMap::new(),
            });
        }

        if within.is_some() && self.three.as_ref().is_some_and(|t| t.front_pipeline.is_none()) {
            let target = match self.device.backend() == "metal" {
                true => ultrafast_shaderc::Target::Metal,
                false => ultrafast_shaderc::Target::Spirv,
            };
            use ultrafast_shaderc::Stage;
            let code = ultrafast_shaderc::Compiler::new()
                .compile_stages(
                    include_str!("../shaders/lib3d.slang"),
                    &[("vs_mesh", Stage::Vertex), ("fs_front", Stage::Fragment)],
                    target,
                )
                .map_err(|e| RenderError::Setup(e.to_string()))?;
            let lib = self.device.library(&code.code)?;
            let pipeline = self.device.draw_pipeline(
                &lib,
                "vs_mesh",
                "fs_front",
                SAMPLES,
                true,
                ultrafast_gpu::Blend::Opaque,
                PixelFormat::Rgba16Float,
            )?;
            if let Some(three) = self.three.as_mut() {
                three.front_pipeline = Some(pipeline);
            }
        }

        let root = &plan.nodes[g.root];
        let (root_t, active) = local_time(root, when);
        let active = active && within.is_none_or(|w| !w.empty);
        let rp = Params {
            node: &doc.nodes[&root.id],
            t: root_t,
        };
        let clear = rp.color("background", [0.0, 0.0, 0.0, 0.0]);
        // Outside its time window the scene draws nothing, background included.
        let clear = if active {
            [clear[0] * clear[3], clear[1] * clear[3], clear[2] * clear[3], clear[3]]
        } else {
            [0.0; 4]
        };
        let sky = rp.color("sky", [0.9, 0.95, 1.0, 1.0]);
        let ground = rp.color("ground", [0.35, 0.3, 0.28, 1.0]);
        let ambient = rp.num("ambient", 0.35);
        let shadows_on = !matches!(
            doc.nodes[&root.id].params.get("shadows"),
            Some(ultrafast_graph::Param::Bool(false))
        );
        let shadow_strength = rp.num("shadow_strength", 0.85);
        // Fog toward `fog_color` (the background by default) between
        // `fog` [start, end] world units from the camera.
        let fog = match doc.nodes[&root.id].params.get("fog").and_then(|p| p.eval(root_t)) {
            Some(v) if v.len() >= 2 => Some((v[0] as f32, (v[1] as f32).max(v[0] as f32 + 1e-3))),
            _ => None,
        };
        let fog_color = {
            let c = rp.color("fog_color", rp.color("background", [0.0, 0.0, 0.0, 1.0]));
            [c[0], c[1], c[2]]
        };
        let env_intensity = rp.num("environment_intensity", 1.0);
        let env_rotation = rp.num("environment_rotation", 0.0);
        // An image on the `environment` port lights and reflects in the scene.
        let env: Option<usize> = doc.nodes[&root.id].inputs.get("environment").and_then(|src| {
            let si = root.inputs.iter().copied().find(|&i| plan.nodes[i].id == *src)?;
            g.textures
                .iter()
                .position(|ts| *ts == TexSource::Group(plan.group_of[si]))
        });
        let env_origin = dev(env.map(|i| inputs[i].origin).unwrap_or([0.0, 0.0]));
        // A blurred copy of the environment, for rough surfaces and diffuse
        // light (a sparse disk over the sharp image would band).
        let env_soft: Option<Placed> = match env {
            Some(i) if active => {
                let frame_rect = [0.0, 0.0, fw as f64, fh as f64];
                let sigma = fw.max(fh) as f64 * 0.025;
                let spread = Spread::even(sigma);
                Some(
                    self.encode_blur(&inputs[i], spread.grow(frame_rect), &spread, None, false, doc, t, list)?
                        .0,
                )
            }
            _ => None,
        };
        let env_soft_origin = dev(env_soft.as_ref().map(|p| p.origin).unwrap_or([0.0, 0.0]));
        // Constant depth bias, in shadow-map texels of depth.
        let shadow_bias = rp.num("shadow_bias", 1.0);

        // Camera and lights.
        let aspect = fw as f32 / fh.max(1) as f32;
        let mut cam = flat3d::Camera::default();
        let mut lights: Vec<[f32; 8]> = Vec::new();
        let mut meshes: Vec<usize> = Vec::new();
        for &o in &g.nodes[..g.nodes.len() - 1] {
            let pn = &plan.nodes[o];
            let (lt, on) = local_time(pn, when);
            if !on || !active {
                continue;
            }
            let p = Params {
                node: &doc.nodes[&pn.id],
                t: lt,
            };
            match pn.def.name {
                "camera" => cam = flat3d::Camera::of(cam, p.node, lt),
                "light" => {
                    let c = p.color("color", [1.0, 1.0, 1.0, 1.0]);
                    let point = p.text("kind") == Some("point");
                    let v = if point {
                        p.vec("position", [0.0, 2.0, 2.0])
                    } else {
                        p.vec("direction", [0.4, 0.8, 0.6])
                    };
                    lights.push([
                        point as u8 as f32,
                        v[0],
                        v[1],
                        v[2],
                        c[0],
                        c[1],
                        c[2],
                        p.num("intensity", 3.0),
                    ]);
                }
                "mesh" => meshes.push(o),
                _ => {}
            }
        }
        if lights.is_empty() {
            // A default key and rim light so an unlit scene is still readable.
            lights.push([0.0, 0.5, 0.8, 0.6, 1.0, 0.98, 0.95, 3.0]);
            lights.push([0.0, -0.6, 0.3, -0.7, 0.6, 0.7, 1.0, 1.2]);
        }
        // The first directional light casts the shadow: put it first.
        if let Some(i) = lights.iter().position(|l| l[0] < 0.5) {
            lights.swap(0, i);
        }
        lights.truncate(16);
        let view_proj = match &within {
            Some(w) => w.clip([dw, dh]).mul(&cam.view_proj(aspect)),
            None => cam.view_proj(aspect),
        };
        let cut = within.and_then(|_| flat3d::Cut::of(rp.node, root_t, &cam));
        let (eye, target) = (cam.eye, cam.target);
        let seen_from = cam.seen_from();
        // Flat tones in place of shading, by the moods of `toon`.
        let toon = rp.text("shading") == Some("toon");
        let tones = |c: [f32; 4]| light::moods(rp.node, root_t, [c[0], c[1], c[2], 1.0], false);
        let shadow_color = rp.color("shadow_color", [0.0331, 0.0194, 0.0545, 0.5]);

        // Meshes: geometry from the cache, uploaded once.
        let three = self.three.as_mut().unwrap();
        let shadow_size = if toon { FLAT_SHADOW } else { SHADOW };
        if three.shadow_map.desc().width < shadow_size {
            three.shadow_map = self.device.create_texture(TextureDesc {
                width: shadow_size,
                height: shadow_size,
                format: PixelFormat::R32Float,
                cpu_readable: false,
            })?;
            three.shadow_depth =
                self.device
                    .create_attachment(shadow_size, shadow_size, PixelFormat::Depth32Float, 1)?;
            three.shadow_of = 0;
        }
        let shadow_size = three.shadow_map.desc().width as f32;
        let size = (out.desc().width, out.desc().height);
        if !three.attachments.contains_key(&size) {
            // (Few sizes at a time: the frame's, and its pinned layers'.)
            if three.attachments.len() >= 24 {
                three.attachments.clear();
            }
            let color = self
                .device
                .create_attachment(size.0, size.1, PixelFormat::Rgba16Float, SAMPLES)?;
            let depth = self
                .device
                .create_attachment(size.0, size.1, PixelFormat::Depth32Float, SAMPLES)?;
            three.attachments.insert(size, (color, depth));
        }
        struct MeshDraw {
            key: String,
            model: Mat4,
            params: Vec<f32>,
            texture: Option<usize>,
            /// Glass: transmission, index of refraction, thickness,
            /// dispersion.
            glass: Option<[f32; 4]>,
            /// Its colors, and whether its vertices name theirs.
            inks: Vec<flat3d::Ink>,
            blocks: bool,
        }
        let mut draws_params: Vec<MeshDraw> = Vec::new();
        let mut scene_min = [f32::MAX; 3];
        let mut scene_max = [f32::MIN; 3];
        let mut triangles = 0u64;
        for &o in &meshes {
            let pn = &plan.nodes[o];
            let node = &doc.nodes[&pn.id];
            let key = scene3d::mesh_key(node, &pn.id);
            let lt = local_time(pn, when).0;
            let made = flat3d::has_blocks(node).then(|| flat3d::blocks_key(node, lt));
            let there = match made {
                Some(k) => three.blocks.get(&key).is_some_and(|b| b.0 == k),
                None => three.meshes.contains_key(&key),
            };
            if !there {
                let m = match made {
                    Some(k) => {
                        let b = flat3d::blocks(node, lt).map_err(|(item, reason)| RenderError::BadParam {
                            node: format!("{}#{item}", pn.id),
                            param: "primitive".into(),
                            reason,
                        })?;
                        three.blocks.insert(key.clone(), (k, b.inks));
                        b.mesh
                    }
                    None => scene3d::build_mesh(&pn.id, node, &self.base_dir, &mut self.fonts)?,
                };
                let vb = self
                    .device
                    .create_buffer(m.vertices.len() * 4, Some(f32_bytes(&m.vertices)))?;
                let ib = self
                    .device
                    .create_buffer(m.indices.len() * 4, Some(u32_bytes(&m.indices)))?;
                let mut lo = [f32::MAX; 3];
                let mut hi = [f32::MIN; 3];
                for v in m.vertices.chunks_exact(8) {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
                three
                    .meshes
                    .insert(key.clone(), (vb, ib, m.indices.len() as u32, [lo, hi]));
            }
            // (A driver draws a scene at once, and can't be stopped meanwhile.)
            triangles += three.meshes[&key].2 as u64 / 3;
            if triangles > MOST_TRIANGLES {
                return Err(RenderError::BadParam {
                    node: pn.id.clone(),
                    param: "segments".into(),
                    reason: format!(
                        "this 3D scene draws more than {MOST_TRIANGLES} triangles; use fewer `segments` and `rings`, or fewer solids"
                    ),
                });
            }
            let p = Params { node, t: lt };
            let model = p.model();
            // World bounds for fitting the shadow camera.
            let [lo, hi] = three.meshes[&key].3;
            for corner in 0..8 {
                let c = [
                    if corner & 1 == 0 { lo[0] } else { hi[0] },
                    if corner & 2 == 0 { lo[1] } else { hi[1] },
                    if corner & 4 == 0 { lo[2] } else { hi[2] },
                ];
                let m = &model.0;
                let w = [
                    m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3],
                    m[4] * c[0] + m[5] * c[1] + m[6] * c[2] + m[7],
                    m[8] * c[0] + m[9] * c[1] + m[10] * c[2] + m[11],
                ];
                for k in 0..3 {
                    scene_min[k] = scene_min[k].min(w[k]);
                    scene_max[k] = scene_max[k].max(w[k]);
                }
            }
            let normal = model.inverse_affine().transpose();
            let base = p.color("color", [0.8, 0.8, 0.8, 1.0]);
            let emissive = p.color("emissive", [0.0, 0.0, 0.0, 1.0]);
            let inks: Vec<flat3d::Ink> = match made {
                Some(_) => three.blocks[&key].1.clone(),
                None => Vec::new(),
            };
            // (Blocks name their colors where a texture would be placed.)
            let texture = pn.inputs.first().filter(|_| made.is_none()).and_then(|&src| {
                g.textures
                    .iter()
                    .position(|ts| *ts == TexSource::Group(plan.group_of[src]))
            });
            let origin = dev(texture.map(|i| inputs[i].origin).unwrap_or([0.0, 0.0]));
            let mut prm = header(doc, t, self.view).to_vec();
            prm.extend(model.0);
            prm.extend(view_proj.0);
            prm.extend(normal.0);
            prm.extend(base);
            prm.extend([
                p.num("metallic", 0.0),
                p.num("roughness", 0.5),
                texture.is_some() as u8 as f32,
                p.num("opacity", 1.0),
            ]);
            // ([63] is told with the cut, at the end.)
            prm.extend([emissive[0], emissive[1], emissive[2], 0.0]);
            prm.extend([seen_from[0], seen_from[1], seen_from[2], lights.len() as f32]);
            prm.extend([sky[0], sky[1], sky[2], ambient, ground[0], ground[1], ground[2], 0.0]);
            prm.extend([origin[0], origin[1], fw as f32 / v.px, fh as f32 / v.px]);
            let transmission = p.num("transmission", 0.0);
            let glass = (transmission > 0.0).then(|| {
                [
                    transmission.min(1.0),
                    p.num("ior", 1.45).max(1.0),
                    p.num("thickness", 0.5),
                    p.num("dispersion", 0.0),
                ]
            });
            draws_params.push(MeshDraw {
                key,
                model,
                params: prm,
                texture,
                glass,
                inks: match inks.is_empty() {
                    true => vec![flat3d::Ink {
                        color: base,
                        emissive: [emissive[0], emissive[1], emissive[2]],
                    }],
                    false => inks,
                },
                blocks: made.is_some(),
            });
        }

        // Shadow camera: orthographic along the shadow light, fitted to the
        // scene's bounding sphere.
        let shadow_light = lights
            .first()
            .filter(|l| l[0] < 0.5 && shadows_on && !draws_params.is_empty())
            .copied();
        let light_vp = shadow_light.map(|l| {
            let c = [
                (scene_min[0] + scene_max[0]) / 2.0,
                (scene_min[1] + scene_max[1]) / 2.0,
                (scene_min[2] + scene_max[2]) / 2.0,
            ];
            let r = ((0..3).map(|k| (scene_max[k] - scene_min[k]).powi(2)).sum::<f32>()).sqrt() / 2.0 + 1e-3;
            let len = (l[1] * l[1] + l[2] * l[2] + l[3] * l[3]).sqrt().max(1e-6);
            let d = [l[1] / len, l[2] / len, l[3] / len];
            let eye = [c[0] + d[0] * r * 2.0, c[1] + d[1] * r * 2.0, c[2] + d[2] * r * 2.0];
            let up = if d[1].abs() > 0.95 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let view = Mat4::look_at(eye, c, up);
            let (n, f) = (r * 0.5, r * 3.5);
            let ortho = Mat4([
                1.0 / r,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / r,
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
            ]);
            (ortho.mul(&view), 2.0 * r)
        });
        for d in &mut draws_params {
            match light_vp {
                Some((lvp, extent)) => {
                    d.params.extend(lvp.0);
                    // Biases scale with how much world one shadow texel covers.
                    let texel_world = extent / shadow_size;
                    d.params
                        .extend([1.0, shadow_bias / shadow_size, 1.0 / shadow_size, shadow_strength]);
                    d.params.push(texel_world * 1.5);
                }
                None => {
                    d.params.extend(Mat4::IDENTITY.0);
                    d.params.extend([0.0; 5]);
                }
            }
            // [101..106] environment, [106..112] fog.
            d.params.extend([
                env.is_some() as u8 as f32,
                env_intensity,
                env_rotation,
                env_origin[0],
                env_origin[1],
                fog.is_some() as u8 as f32,
                fog.map(|f| f.0).unwrap_or(0.0),
                fog.map(|f| f.1).unwrap_or(1.0),
                fog_color[0],
                fog_color[1],
                fog_color[2],
            ]);
            // [112..114] blurred environment origin, [114..118] glass, [118]
            // flat tones, [119] where the colors are.
            let g = d.glass.unwrap_or([0.0; 4]);
            let colors_at = match toon || d.blocks {
                true => 120 + 8 * lights.len(),
                false => 0,
            };
            d.params.extend([env_soft_origin[0], env_soft_origin[1]]);
            d.params
                .extend([g[0], g[1], g[2], g[3], toon as u8 as f32, colors_at as f32]);
            for l in &lights {
                d.params.extend(l);
            }
            if colors_at > 0 {
                d.params.extend([rp.num("lit_above", 0.5), rp.num("shade_below", 0.1)]);
                d.params.extend(shadow_color);
                d.params.push(d.blocks as u8 as f32);
                for ink in &d.inks {
                    let [base, shade, lit] = match toon {
                        true => tones(ink.color),
                        false => [[ink.color[0], ink.color[1], ink.color[2]]; 3],
                    };
                    for c in [base, shade, lit, ink.emissive] {
                        d.params.extend(c);
                    }
                }
            }
            if let Some(c) = &cut {
                d.params[63] = d.params.len() as f32;
                d.params.extend(c.normal);
                d.params.extend([c.along, c.floor]);
            }
        }

        // The shadow map a pass of this frame made serves again for the same
        // meshes under the same light: the samples of a camera move, and what
        // stands in front of each pinned layer.
        let shadow_of = light_vp.map_or(0, |(lvp, _)| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            lvp.0.map(f32::to_bits).hash(&mut h);
            for d in &draws_params {
                d.key.hash(&mut h);
                three.blocks.get(&d.key).map(|b| b.0).hash(&mut h);
                d.model.0.map(f32::to_bits).hash(&mut h);
            }
            h.finish() | 1
        });
        if active
            && let Some((lvp, _)) = light_vp
            && (three.shadow_of != shadow_of || self.no_skip)
        {
            three.shadow_of = shadow_of;
            let shadow_params: Vec<Vec<f32>> = draws_params
                .iter()
                .map(|d| {
                    let mut p = header(doc, t, self.view).to_vec();
                    p.extend(d.model.0);
                    p.extend(lvp.0);
                    p
                })
                .collect();
            let shadow_draws: Vec<ultrafast_gpu::Draw> = draws_params
                .iter()
                .zip(&shadow_params)
                .map(|(d, p)| {
                    let (vb, ib, n, _) = &three.meshes[&d.key];
                    ultrafast_gpu::Draw {
                        pipeline: &three.shadow_pipeline,
                        params: p,
                        vertices: ultrafast_gpu::BufferBinding::Buffer(vb),
                        indices: ib,
                        index_count: *n,
                        texture: &three.white,
                        texture2: &three.white,
                        texture3: &three.white,
                        texture4: &three.white,
                    }
                })
                .collect();
            list.draw_pass(
                ultrafast_gpu::DrawTarget {
                    resolve: &three.shadow_map,
                    color: None,
                    depth: Some(&three.shadow_depth),
                    clear: [1.0, 1.0, 1.0, 1.0],
                },
                &shadow_draws,
            );
        }
        // Depth of field: a camera-distance pass, the sharp image, a gather.
        let aperture = rp.num("aperture", 0.0);
        let focus = if pn_has(&doc.nodes[&root.id], "focus") {
            rp.num("focus", 5.0)
        } else {
            ((eye[0] - target[0]).powi(2) + (eye[1] - target[1]).powi(2) + (eye[2] - target[2]).powi(2)).sqrt()
        };
        let dof_on = active && within.is_none() && aperture > 0.25 && !draws_params.is_empty();
        if dof_on {
            if three
                .dof
                .as_ref()
                .is_none_or(|(d, _, _)| d.desc().width != dw || d.desc().height != dh)
            {
                let tex = |format| TextureDesc {
                    width: dw,
                    height: dh,
                    format,
                    cpu_readable: false,
                };
                three.dof = Some((
                    self.device.create_texture(tex(PixelFormat::R32Float))?,
                    self.device.create_attachment(dw, dh, PixelFormat::Depth32Float, 1)?,
                    self.device.create_texture(tex(PixelFormat::Rgba16Float))?,
                ));
            }
            let dist_params: Vec<Vec<f32>> = draws_params
                .iter()
                .map(|d| {
                    let mut p = header(doc, t, self.view).to_vec();
                    p.extend(d.model.0);
                    p.extend(view_proj.0);
                    p.extend(eye);
                    p
                })
                .collect();
            let (dist, dist_depth, _) = three.dof.as_ref().unwrap();
            let dist_draws: Vec<ultrafast_gpu::Draw> = draws_params
                .iter()
                .zip(&dist_params)
                .map(|(d, p)| {
                    let (vb, ib, n, _) = &three.meshes[&d.key];
                    ultrafast_gpu::Draw {
                        pipeline: &three.dist_pipeline,
                        params: p,
                        vertices: ultrafast_gpu::BufferBinding::Buffer(vb),
                        indices: ib,
                        index_count: *n,
                        texture: &three.white,
                        texture2: &three.white,
                        texture3: &three.white,
                        texture4: &three.white,
                    }
                })
                .collect();
            list.draw_pass(
                ultrafast_gpu::DrawTarget {
                    resolve: dist,
                    color: None,
                    depth: Some(dist_depth),
                    clear: [1.0e6, 0.0, 0.0, 1.0],
                },
                &dist_draws,
            );
        }
        let (color, depth) = &three.attachments[&size];
        // Glass draws after everything else, refracting the finished opaque
        // scene (which it samples instead of an albedo texture).
        let draws: Vec<ultrafast_gpu::Draw> = if active {
            draws_params
                .iter()
                .filter(|d| d.glass.is_none())
                .map(|d| {
                    let (vb, ib, n, _) = &three.meshes[&d.key];
                    ultrafast_gpu::Draw {
                        pipeline: match &cut {
                            Some(_) => three.front_pipeline.as_ref().unwrap_or(&three.pipeline),
                            None => &three.pipeline,
                        },
                        params: &d.params,
                        vertices: ultrafast_gpu::BufferBinding::Buffer(vb),
                        indices: ib,
                        index_count: *n,
                        texture: d.texture.map(|i| &inputs[i].tex).unwrap_or(&three.white),
                        texture2: &three.shadow_map,
                        texture3: env.map(|i| &inputs[i].tex).unwrap_or(&three.white),
                        texture4: env_soft.as_ref().map(|p| &p.tex).unwrap_or(&three.white),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let target_tex = if dof_on { &three.dof.as_ref().unwrap().2 } else { out };
        list.draw_pass(
            ultrafast_gpu::DrawTarget {
                resolve: target_tex,
                color: Some(color),
                depth: Some(depth),
                clear,
            },
            &draws,
        );
        if dof_on {
            let (dist, _, sharp) = three.dof.as_ref().unwrap();
            // Gather at half resolution, then mix back by each pixel's blur.
            // Both passes work in device texels: the header's frame is the
            // device's, and the aperture (the largest blur, frame px) is
            // measured in its texels.
            let half = TextureDesc {
                width: dw.div_ceil(2),
                height: dh.div_ceil(2),
                format: PixelFormat::Rgba16Float,
                cpu_readable: false,
            };
            let soft = self.pool.lease(&self.device, half)?;
            let (tf, dwf, dhf) = (t as f32, dw as f32, dh as f32);
            let ap = aperture / v.px;
            let p = [tf, 2.0, dwf, dhf, focus, ap, (aperture * 2.5).clamp(24.0, 64.0)];
            list.dispatch(&self.kernels.utility("k_dof"), &soft, &[sharp, dist], &p);
            let p = [tf, 1.0, dwf, dhf, focus, ap, 0.0, 2.0];
            list.dispatch(&self.kernels.utility("k_dof_mix"), out, &[sharp, &soft, dist], &p);
            self.pool.give_back(soft);
        }
        // (Glass in front of a pinned layer doesn't hide it.)
        if active && within.is_none() && draws_params.iter().any(|d| d.glass.is_some()) {
            let frame = TextureDesc {
                width: dw,
                height: dh,
                format: PixelFormat::Rgba16Float,
                cpu_readable: false,
            };
            let scene = self.pool.lease(&self.device, frame)?;
            list.dispatch(
                &self.kernels.utility("k_copy"),
                &scene,
                &[out],
                &header(doc, t, self.view),
            );
            let glass_tex = self.pool.lease(&self.device, frame)?;
            let three = self.three.as_ref().unwrap();
            let (color, depth) = &three.attachments[&size];
            let glass: Vec<ultrafast_gpu::Draw> = draws_params
                .iter()
                .filter(|d| d.glass.is_some())
                .map(|d| {
                    let (vb, ib, n, _) = &three.meshes[&d.key];
                    ultrafast_gpu::Draw {
                        pipeline: &three.pipeline,
                        params: &d.params,
                        vertices: ultrafast_gpu::BufferBinding::Buffer(vb),
                        indices: ib,
                        index_count: *n,
                        texture: &scene,
                        texture2: &three.shadow_map,
                        texture3: env.map(|i| &inputs[i].tex).unwrap_or(&three.white),
                        texture4: env_soft.as_ref().map(|p| &p.tex).unwrap_or(&three.white),
                    }
                })
                .collect();
            list.draw_pass(
                ultrafast_gpu::DrawTarget {
                    resolve: &glass_tex,
                    color: Some(color),
                    depth: Some(depth),
                    clear: [0.0; 4],
                },
                &glass,
            );
            let mut p = header(doc, t, self.view).to_vec();
            p.extend([0.0, 0.0, 0.0, 0.0]);
            list.dispatch(&self.kernels.utility("k_over_frames"), out, &[&glass_tex, &scene], &p);
            self.pool.give_back(scene);
            self.pool.give_back(glass_tex);
        }
        if let Some(p) = env_soft {
            self.pool.give_back(p.tex);
        }
        Ok(())
    }
}
