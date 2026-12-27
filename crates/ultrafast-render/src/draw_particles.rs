//! The particle pass: sprites drawn into a texture sized to their bounds.

use super::*;

impl Renderer {
    /// Draws the particles of group `gi` into a texture sized to their bounds, as
    /// far as they are read (`need`, frame px; see [`reach::Reach::needs`]) and as
    /// finely as `readers` show them (see [`Renderer::fineness`]). `fine`: how
    /// finely that was, and in which frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_particles(
        &mut self,
        plan: &Plan,
        gi: usize,
        sprite: Option<Placed>,
        prev: Option<Placed>,
        need: Option<ops::Rect>,
        readers: Option<&[usize]>,
        fine: &mut (u64, f64),
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<Placed, RenderError> {
        let chain = plan.groups[gi].raster.as_ref();
        let chain = chain.expect("particles and the transforms over them");
        let pn = &plan.nodes[chain.node];
        let (lt, on) = local_time(pn, self.at(t));
        let node = &doc.nodes[&pn.id];
        let mut stamp = None;
        let sys = if on && node.op == "instances" {
            let frame = (self.frame_no, self.no_skip);
            let (sys, s) = self.copies.at(doc, frame, (&pn.id, &pn.chain), (t, lt))?;
            stamp = Some(s);
            sys
        } else if on && node.op == "swarm" {
            let (fonts, homes) = (&mut self.fonts, &mut self.swarm_homes);
            Arc::new(swarm::evaluate(&pn.id, node, lt, fonts, &self.base_dir, homes)?)
        } else if on {
            stamp = instances::carried(node).map(|c| c.0);
            Arc::new(particles::evaluate(&pn.id, node, lt)?)
        } else {
            Arc::new(particles::Particles {
                data: Vec::new(),
                count: 0,
                bounds: [0.0; 4],
            })
        };
        if self.sprites.is_none() {
            let target = if self.device.backend() == "metal" {
                ultrafast_shaderc::Target::Metal
            } else {
                ultrafast_shaderc::Target::Spirv
            };
            let code = ultrafast_shaderc::Compiler::new()
                .compile_stages(
                    include_str!("../shaders/particles.slang"),
                    &[
                        ("vs_particle", ultrafast_shaderc::Stage::Vertex),
                        ("fs_particle", ultrafast_shaderc::Stage::Fragment),
                    ],
                    target,
                )
                .map_err(|e| RenderError::Setup(e.to_string()))?;
            let lib = self.device.library(&code.code)?;
            let over = self.device.draw_pipeline(
                &lib,
                "vs_particle",
                "fs_particle",
                1,
                false,
                ultrafast_gpu::Blend::Over,
                PixelFormat::Rgba16Float,
            )?;
            let add = self.device.draw_pipeline(
                &lib,
                "vs_particle",
                "fs_particle",
                1,
                false,
                ultrafast_gpu::Blend::Add,
                PixelFormat::Rgba16Float,
            )?;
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
            self.sprites = Some((over, add, self.device.create_buffer(16, None)?, white));
        }
        // Under motion blur, drawn once, each particle blurs itself along its
        // path over the shutter (within the sampled waves the samples do).
        let span = match (&self.mb_frame, self.mb_sample) {
            (Some(f), None) if !self.mb_full => f.span,
            _ => 0.0,
        };
        // The transforms over them put them in the frame: at its time, and
        // where the shutter opens and closes.
        let frame = self.frame_t;
        let mut place = |t: f64| {
            let moves = &mut self.canvases.moves;
            moves.absorbed(plan, doc, &chain.transforms, At { t, frame })
        };
        let placed = place(t);
        let [opens, closes] = match span > 0.0 {
            true => [place(t - span / 2.0), place(t + span / 2.0)],
            false => [placed; 2],
        };
        let reach = if span > 0.0 {
            let half = span / 2.0;
            sys.data
                .chunks_exact(12)
                .map(|d| {
                    let [x, y, vx, vy] = [d[0], d[1], d[8], d[9]].map(|v| v as f64);
                    let (x0, y0) = opens.apply(x - vx * half, y - vy * half);
                    let (x1, y1) = closes.apply(x + vx * half, y + vy * half);
                    (x1 - x0).hypot(y1 - y0)
                })
                .fold(0.0, f64::max)
                / 2.0
                + 1.0
        } else {
            0.0
        };
        // Region: the particles' bounds, as far as something reads them (`need`,
        // as of vector layers: see [`Renderer::raster_region`]), in texels (`px`
        // frame px each).
        let [bx0, by0, bx1, by1] = sys.bounds;
        let corners = [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)].map(|(x, y)| placed.apply(x, y));
        let b = corners.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, c| {
            [b[0].min(c.0), b[1].min(c.1), b[2].max(c.0), b[3].max(c.1)]
        });
        let read = |r: &Self, px: f32| {
            let one = px as f64;
            let of = [
                ((b[0] - reach) / one).floor() as i64,
                ((b[1] - reach) / one).floor() as i64,
                ((b[2] + reach) / one).ceil() as i64,
                ((b[3] + reach) / one).ceil() as i64,
            ];
            (sys.count > 0).then(|| r.wanted(of, need, px)).flatten()
        };
        // (All samples of a frame are drawn alike.)
        if fine.0 != self.frame_no {
            let wants = |r: &mut Self, fine: f64| Ok(read(r, r.view.px / fine as f32));
            *fine = (self.frame_no, self.fineness(plan, gi, need, readers, wants)?);
        }
        let texel = self.view.px / fine.1 as f32;
        let px = texel as f64;
        let read = read(self, texel);
        let r = read.map_or([0, 0, 1, 1], |r| self.held(r, texel));
        let bucket = |v: i64| (v as u32).next_multiple_of(RASTER_BUCKET);
        let desc = TextureDesc {
            width: bucket(r[2] - r[0]),
            height: bucket(r[3] - r[1]),
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        let out = match prev {
            Some(p) if p.tex.desc() == desc => p.tex,
            Some(p) => {
                self.pool.give_back(p.tex);
                self.pool.lease(&self.device, desc)?
            }
            None => self.pool.lease(&self.device, desc)?,
        };
        // Sequential indices 0..6n, grown as needed.
        let need = sys.count * 6 * 4;
        let (over, add, mut idx, white) = self.sprites.clone().unwrap();
        if idx.len() < need {
            let n = (sys.count * 6).next_power_of_two();
            let seq: Vec<u32> = (0..n as u32).collect();
            idx = self.device.create_buffer(n * 4, Some(u32_bytes(&seq)))?;
            self.sprites.as_mut().unwrap().2 = idx.clone();
        }
        let additive = ops::text(node, "blend") == Some("add");
        // Region origin and size in frame px: particles are placed there.
        let mut p = header(doc, t, self.view).to_vec();
        p[1] = texel;
        let origin = [(r[0] as f64 * px) as f32, (r[1] as f64 * px) as f32];
        p.extend(origin);
        p.extend([
            (desc.width as f64 * px) as f32,
            (desc.height as f64 * px) as f32,
            span as f32,
        ]);
        for m in [placed, opens, closes] {
            p.extend(m.0.map(|v| v as f32));
        }
        // Where copies are stamped from.
        if let (Some(s), Some(at)) = (&stamp, &sprite) {
            p.extend([s.columns, s.cell[0], s.cell[1], s.half[0], s.half[1]].map(|v| v as f32));
            let d = at.tex.desc();
            let [x, y] = [0, 1].map(|k| (at.origin[k] as f64 - s.from[k]) as f32);
            p.extend([x, y, at.scale, d.width as f32, d.height as f32]);
        }
        let sprite_tex = sprite.as_ref().map(|s| &s.tex).unwrap_or(&white);
        let draws = if read.is_some() {
            vec![ultrafast_gpu::Draw {
                pipeline: if additive { &add } else { &over },
                params: &p,
                vertices: ultrafast_gpu::BufferBinding::Data(f32_bytes(&sys.data)),
                indices: &idx,
                index_count: (sys.count * 6) as u32,
                texture: sprite_tex,
                texture2: &white,
                texture3: &white,
                texture4: &white,
            }]
        } else {
            Vec::new()
        };
        list.draw_pass(
            ultrafast_gpu::DrawTarget {
                resolve: &out,
                color: None,
                depth: None,
                clear: [0.0; 4],
            },
            &draws,
        );
        Ok(Placed {
            tex: out,
            origin,
            scale: texel,
        })
    }
}
