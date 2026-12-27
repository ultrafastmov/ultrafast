//! Vector layers: geometry built and kept per node, and drawn by the GPU
//! coverage rasterizer into textures of their own.

use super::*;
use crate::bench::Place;

/// How many outlines of a node are kept (what it looks like now; color glyphs
/// look otherwise at other sizes), and how many cuts of one: those of the
/// sizes this frame and the last one saw it at (copies of a layer, two
/// cameras, a blur's steps in a zoom).
const OUTLINES_KEPT: usize = 3;
const CUTS_KEPT: usize = 64;
/// What the cuts of one outline may come to, in lines, when they are more than
/// two.
const CUT_LINES: usize = 1 << 20;

/// A node's outline, kept.
pub(crate) struct Built {
    /// What the node shows ([`geom::content_key`]), and the size its color
    /// glyphs are picked for.
    content: u64,
    strike: i32,
    outline: Arc<geom::Outline>,
    /// Its cuts: the step of sizes, the last frame that used it.
    cuts: Vec<(i32, u64, Arc<geom::Cut>)>,
}

/// The keys of what nodes draw ([`geom::geometry_key`], [`geom::content_key`]),
/// each worked out once while a frame is drawn: a lit figure's limb asks for
/// those of its every part again for each part, and a key reads all of a
/// node's path data. Nodes go by their place in memory, which holds while the
/// frame's document is drawn and no longer: they are kept from
/// [`Keys::begin`] to [`Keys::end`] only, and worked out afresh outside.
#[derive(Default)]
pub(crate) struct Keys {
    on: bool,
    geometry: HashMap<(usize, u64, [u64; 6]), u64>,
    content: HashMap<(usize, u64), u64>,
}

impl Keys {
    /// A frame begins: keys are kept until it ends.
    pub(crate) fn begin(&mut self) {
        self.end();
        self.on = true;
    }

    /// The frame is done (or failed): nothing it kept is used again.
    pub(crate) fn end(&mut self) {
        self.on = false;
        self.geometry.clear();
        self.content.clear();
    }

    pub(crate) fn geometry(&mut self, node: &ultrafast_graph::Node, t: f64, outer: &ops::Affine) -> u64 {
        if !self.on {
            return geom::geometry_key(node, t, outer);
        }
        let at = (
            std::ptr::from_ref(node) as usize,
            t.to_bits(),
            outer.0.map(f64::to_bits),
        );
        *self
            .geometry
            .entry(at)
            .or_insert_with(|| geom::geometry_key(node, t, outer))
    }

    pub(crate) fn content(&mut self, node: &ultrafast_graph::Node, t: f64) -> u64 {
        if !self.on {
            return geom::content_key(node, t);
        }
        let at = (std::ptr::from_ref(node) as usize, t.to_bits());
        *self.content.entry(at).or_insert_with(|| geom::content_key(node, t))
    }
}

impl Renderer {
    /// Flattened geometry for a raster node, rebuilt only when its key
    /// changes, on texels `px` frame px wide.
    pub(crate) fn geometry(
        &mut self,
        id: &str,
        doc: &Document,
        t: f64,
        outer: ops::Affine,
        key: u64,
        px: f32,
    ) -> Result<Arc<geom::Geometry>, RenderError> {
        let g = self.geometry_as(id, id, doc, t, outer, key)?;
        self.bounds.insert(id.to_string(), g.bounds.map(|v| v * px));
        Ok(g)
    }

    /// The same, kept under the name `name` (one node drawn in several
    /// places).
    pub(crate) fn geometry_as(
        &mut self,
        name: &str,
        id: &str,
        doc: &Document,
        t: f64,
        outer: ops::Affine,
        key: u64,
    ) -> Result<Arc<geom::Geometry>, RenderError> {
        if let Some((k, g)) = self.geometry.get(name)
            && *k == key
        {
            return Ok(g.clone());
        }
        // (What is told to stop makes no more lines: a film's outlines may
        // come to much more than its pictures.)
        ultrafast_gpu::may_go_on()?;
        // The outline is worked out at no size and no place of its own, cut for
        // the size this frame shows it at, and put where it shows it. So it
        // is the same whichever frames were drawn before it, and one that only
        // moves, turns or zooms a little is not cut again.
        let node = &doc.nodes[id];
        let content = self.keys.content(node, t);
        let step = geom::size_step(outer.stretch().0);
        let strike = geom::strike_step(step);
        let kept = self.built.get(id).and_then(|all| {
            all.iter()
                .position(|b| b.content == content && (b.strike == strike || !b.outline.has_images()))
        });
        // (One drawing comes to only so many lines, however large its curves
        // are drawn.)
        let most = geom::MOST_EVER;
        let too_many = || RenderError::Endless(id.to_string());
        let at = match kept {
            Some(at) => at,
            None => {
                self.made += 1;
                let made = geom::outline_at_rest(
                    id,
                    node,
                    &doc.format,
                    t,
                    geom::strike_size(strike),
                    &mut self.fonts,
                    &self.base_dir,
                );
                // (Too many lines before any of them is made: the same
                // answer.)
                let outline = Arc::new(match made {
                    Err(ultrafast_geom::GeomError::Endless(_)) => return Err(too_many()),
                    made => made?,
                });
                if let Some(m) = reveal_falls_short(node, outline.units()) {
                    self.diagnose(id, m);
                }
                let all = self.built.entry(id.to_string()).or_default();
                if all.len() == OUTLINES_KEPT {
                    all.remove(0);
                }
                all.push(Built {
                    content,
                    strike,
                    outline,
                    cuts: Vec::new(),
                });
                all.len() - 1
            }
        };
        let now = self.frame_no;
        let built = &mut self.built.get_mut(id).expect("just made")[at];
        let reach = built.outline.reach();
        // (One that is zoomed until its numbers are too large is refused as
        // it is where it has such numbers.)
        if step > built.outline.top_step() {
            return Err(too_many());
        }
        let step = match built.outline.is_straight() {
            true => 0,
            false => step,
        };
        let cut = match built.cuts.iter_mut().find(|c| c.0 == step) {
            Some(c) => {
                c.1 = now;
                c.2.clone()
            }
            None => {
                self.cuts += 1;
                let cut = Arc::new(built.outline.cut(geom::size_of(step), most));
                if cut.count() >= most {
                    return Err(too_many());
                }
                built.cuts.retain(|c| c.1 + 1 >= now);
                built.cuts.push((step, now, cut.clone()));
                let mut lines: usize = built.cuts.iter().map(|c| c.2.count()).sum();
                while built.cuts.len() > CUTS_KEPT || built.cuts.len() > 2 && lines > CUT_LINES {
                    lines -= built.cuts.remove(0).2.count();
                }
                cut
            }
        };
        if cut.count() >= most {
            return Err(too_many());
        }
        // (Nor one put so far that its numbers come to more than that.)
        let place = geom::outline_place(node, t, outer);
        if cut.count() > 0 && !geom::placed_within(reach, &place) {
            return Err(too_many());
        }
        let g = Arc::new(cut.placed(&place));
        self.geometry.insert(name.to_string(), (key, g.clone()));
        Ok(g)
    }

    /// The color glyphs of `geo` for `k_raster_resolve`: their bitmaps put
    /// in the atlas (recorded on `list` before the resolve reads them), and
    /// twelve floats each (see `glyph_images` in lib.slang).
    pub(crate) fn glyph_records(&mut self, geo: &geom::Geometry, list: &mut CommandList) -> Result<Vec<f32>, GpuError> {
        if geo.images.is_empty() {
            return Ok(Vec::new());
        }
        let put = self.kernels.utility("k_atlas_put");
        if self.glyph_atlas.is_none() {
            self.glyph_atlas = Some(glyph_atlas::GlyphAtlas::new(&self.device)?);
        }
        let atlas = self.glyph_atlas.as_mut().unwrap();
        let mut place_all = |atlas: &mut glyph_atlas::GlyphAtlas| -> Result<Vec<Option<[u32; 4]>>, GpuError> {
            geo.images
                .iter()
                .map(|im| atlas.place(&self.device, list, &put, &im.bitmap))
                .collect()
        };
        let generation = atlas.generation;
        let mut rects = place_all(atlas)?;
        // The atlas started over partway: place them all again.
        if atlas.generation != generation {
            rects = place_all(atlas)?;
        }
        let mut out = Vec::with_capacity(geo.images.len() * 12);
        for (im, rect) in geo.images.iter().zip(rects) {
            let Some(r) = rect else { continue };
            let m = im.xf;
            let det = m[0] * m[3] - m[1] * m[2];
            if det.abs() < 1e-12 {
                continue;
            }
            // Inverse of (u, v) -> (a u + c v + e, b u + d v + f).
            let (ia, ib, ic, id) = (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det);
            let (ie, if_) = (-(ia * m[4] + ic * m[5]), -(ib * m[4] + id * m[5]));
            out.extend([
                ia as f32,
                ic as f32,
                ie as f32,
                im.weight,
                ib as f32,
                id as f32,
                if_ as f32,
                0.0,
                r[0] as f32,
                r[1] as f32,
                r[2] as f32,
                r[3] as f32,
            ]);
        }
        Ok(out)
    }

    /// How finely a group is drawn that is as large as what it holds (a vector
    /// layer, copies, particles): how many texels each way for one of the
    /// view's. One, but for a layer that several readers share and show at other
    /// sizes: half as much again as the one that shows it biggest has pixels, so
    /// that each samples it as sharp as its own, in no more than
    /// [`SHARED_TEXELS`] (or what it takes at one). And coarser than the view
    /// when what is read of it is more than a texture takes: all of it a little
    /// softer, rather than sharp up to where it is cut off. `readers`: the
    /// kernels that read it, when they all sample it wherever its texels are.
    /// `wants`: which of its texels are read of one drawn so finely, if any are.
    pub(crate) fn fineness(
        &mut self,
        plan: &Plan,
        gi: usize,
        need: Option<ops::Rect>,
        readers: Option<&[usize]>,
        mut wants: impl FnMut(&mut Self, f64) -> Result<Option<[i64; 4]>, RenderError>,
    ) -> Result<f64, RenderError> {
        let zoom = self.needs.zoom(gi);
        let as_it_is = (zoom - 1.0).abs() < 1e-3 || !zoom.is_finite() || zoom <= 0.0;
        let frame = [self.view.w, self.view.h].map(i64::from);
        let most = reach::nine_frames(frame);
        // (Most are read in the frame, or not far from it.)
        let read = self.read_of(need, self.view.px);
        if as_it_is && reach::fits([read[2] - read[0], read[3] - read[1]], frame, most) {
            return Ok(1.0);
        }
        let ready = |r: &Self, c: usize| matches!(r.fused_state(plan, c), KernelState::Ready(_));
        if !readers.is_some_and(|rs| rs.iter().all(|&c| ready(self, c))) {
            return Ok(1.0);
        }
        // In steps of a fifth, so a slow zoom doesn't draw it again each frame.
        let step = |z: f64, round: fn(f64) -> f64| 2f64.powf(round(z.log2() * 4.0) / 4.0);
        let mut fine = match as_it_is {
            true => 1.0,
            false => step(zoom * 1.5 * 0.9999, f64::ceil).clamp(1.0 / 64.0, 64.0),
        };
        while fine > 1.0 / 64.0 {
            let Some([x0, y0, x1, y1]) = wants(self, fine)? else {
                break;
            };
            let (finer, most) = match fine > 1.0 {
                true => (true, most.min((SHARED_TEXELS * (frame[0] * frame[1]) as f64) as i64)),
                false => (false, most),
            };
            let (w, h) = (x1 - x0, y1 - y0);
            if reach::fits([w, h], frame, most) {
                break;
            }
            let over = ((w * h) as f64 / most as f64)
                .sqrt()
                .max(w.max(h) as f64 / reach::MOST_SIDE as f64);
            fine = step(fine / over, f64::floor).min(step(fine / 1.1, f64::floor));
            if finer {
                fine = fine.max(1.0);
            }
        }
        Ok(fine)
    }

    /// The same of a vector layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raster_fineness(
        &mut self,
        plan: &Plan,
        gi: usize,
        rc: &plan::RasterChain,
        doc: &Document,
        when: At,
        need: Option<ops::Rect>,
        readers: Option<&[usize]>,
    ) -> Result<f64, RenderError> {
        let rn = &plan.nodes[rc.node];
        let (lt, on) = local_time(rn, when);
        self.fineness(plan, gi, need, readers, |r, fine| {
            if !on {
                return Ok(None);
            }
            let d = fine / r.view.px as f64;
            let outer = ops::Affine::scale(d, d).mul(absorbed(plan, doc, &rc.transforms, when));
            let key = geom::geometry_key(&doc.nodes[&rn.id], lt, &outer);
            let geo = r.geometry_as(&rn.id, &rn.id, doc, lt, outer, key)?;
            Ok(r.raster_wanted(&geo, need, 0.0, r.view.px / fine as f32))
        })
    }

    /// The area around the frame that is drawn of what may be read anywhere,
    /// in texels `px` frame px wide.
    fn around(&self, px: f32) -> [i64; 4] {
        let k = self.view.px as f64 / px as f64;
        let (w, h) = (
            (self.view.w as f64 * k).round() as i64,
            (self.view.h as f64 * k).round() as i64,
        );
        [-w, -h, 2 * w, 2 * h]
    }

    /// The texels, `px` frame px wide, that `need` (frame px) covers.
    fn read_of(&self, need: Option<ops::Rect>, px: f32) -> [i64; 4] {
        match need {
            None => self.around(px),
            Some(r) => {
                let px = px as f64;
                let down = |v: f64| (v / px + 1e-6).floor() as i64;
                let up = |v: f64| (v / px - 1e-6).ceil() as i64;
                [down(r[0]), down(r[1]), up(r[2]), up(r[3])]
            }
        }
    }

    /// The part of `geo` (built in texels `px` frame px wide; and `past`
    /// texels around it) that something reads.
    fn raster_wanted(&self, geo: &geom::Geometry, need: Option<ops::Rect>, past: f64, px: f32) -> Option<[i64; 4]> {
        let b = match past as f32 {
            p if p > 0.0 => [
                geo.bounds[0] - p,
                geo.bounds[1] - p,
                geo.bounds[2] + p,
                geo.bounds[3] + p,
            ],
            _ => geo.bounds,
        };
        if geo.is_empty() || b[0] > b[2] {
            return None;
        }
        let of = [
            b[0].floor() as i64 - 1,
            b[1].floor() as i64 - 1,
            b[2].ceil() as i64 + 2,
            b[3].ceil() as i64 + 2,
        ];
        self.wanted(of, need, px)
    }

    /// The part of `of` (texels `px` frame px wide) that is read, if any is.
    pub(crate) fn wanted(&self, of: [i64; 4], need: Option<ops::Rect>, px: f32) -> Option<[i64; 4]> {
        let r = meet(of, self.read_of(need, px));
        (r[0] < r[2] && r[1] < r[3]).then_some(r)
    }

    /// As much of `r` (texels `px` frame px wide) as a texture holds (see
    /// [`reach::nine_frames`]): what is nearest to the frame.
    pub(crate) fn held(&self, r: [i64; 4], px: f32) -> [i64; 4] {
        let k = self.view.px as f64 / px as f64;
        let [w, h] = [self.view.w, self.view.h].map(|v| ((v as f64 * k).round() as i64).max(1));
        let most = reach::nine_frames([self.view.w, self.view.h].map(i64::from));
        reach::held(r, [0, 0, w, h], most)
    }

    /// The region (in texels `px` frame px wide) a raster group draws: the
    /// geometry, even off-frame, as far as `need` (frame px; see
    /// [`reach::Reach::needs`]) says anything reads it, or within a frame around the
    /// frame when that is anywhere (content placed outside may be moved in by
    /// later warps or shaders). Of more than a texture takes (see
    /// [`reach::nine_frames`]) that can't be drawn coarser
    /// ([`Renderer::fineness`]), what is nearest to the frame. Layers zoomed
    /// far past the frame then cost a frame plus what their readers reach, not
    /// all there is of them. `past`: texels around the geometry that are drawn
    /// too (a limb's light is cut by its other parts).
    pub(crate) fn raster_region(&self, geo: &geom::Geometry, need: Option<ops::Rect>, past: f64, px: f32) -> [i64; 4] {
        let r = self.raster_wanted(geo, need, past, px);
        r.map_or([0, 0, 1, 1], |r| self.held(r, px))
    }

    /// A texture for a raster `rw` x `rh` texels big: `prev`'s if it is of the
    /// same size. (That goes by the raster alone: a layer is taken to reach as
    /// far as its texture does, and what reads it may round otherwise there.
    /// So a frame is the same whichever was drawn before it.)
    pub(crate) fn raster_texture(&mut self, prev: Option<Placed>, rw: usize, rh: usize) -> Result<Texture, GpuError> {
        let bucket = |v: usize| (v.max(1) as u32).next_multiple_of(RASTER_BUCKET);
        let desc = TextureDesc {
            width: bucket(rw),
            height: bucket(rh),
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        match prev {
            Some(p) if p.tex.desc() == desc => return Ok(p.tex),
            Some(p) => self.pool.give_back(p.tex),
            None => {}
        }
        self.pool.lease(&self.device, desc)
    }

    /// A place where `planes` of coverage are added up, cleared.
    pub(crate) fn accumulator(
        &mut self,
        rw: usize,
        rh: usize,
        planes: usize,
        list: &mut CommandList,
    ) -> Result<Place, GpuError> {
        let bytes = ((rw + 2) * rh * 4 * planes) as u64;
        let most = self.pool.apart as usize;
        let [acc] = self.acc.places(&self.device, self.frame_no, most, [bytes], list)?;
        acc.clear(bytes, list);
        Ok(acc)
    }

    /// Rasterizes geometry into a texture covering `region` (texels `px` frame
    /// px wide, from [`Renderer::raster_region`]): clear the accumulator rows it
    /// touches, deposit segment areas, prefix-sum rows into coverage times
    /// color. Reuses `prev` when its size still fits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_raster(
        &mut self,
        geo: &geom::Geometry,
        prev: Option<Placed>,
        image_opacity: f32,
        region: [i64; 4],
        px: f32,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<Placed, RenderError> {
        let [x0, y0, x1, y1] = region;
        let (rw, rh) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let tex = self.raster_texture(prev, rw, rh)?;
        // One accumulator plane per color group.
        let groups = geo.groups.len().max(1);
        let acc = self.accumulator(rw, rh, groups, list)?;

        let hdr = header(doc, t, self.view);
        let segments = lines_in(geo, region);
        let n = segments.len() / 8;
        if n > 0 {
            let seg_bytes = unsafe { std::slice::from_raw_parts(segments.as_ptr().cast::<u8>(), segments.len() * 4) };
            let mut p = hdr.to_vec();
            p.extend([n as f32, rw as f32, rh as f32, x0 as f32, y0 as f32]);
            list.dispatch_ex(
                &self.kernels.utility("k_raster_lines"),
                &tex,
                &[],
                &p,
                Bindings {
                    buffers: &[acc.bind(), BufferBinding::Data(seg_bytes)],
                    grid: Some((n as u32, 1)),
                    threadgroup: Some((64, 1)),
                    ..Default::default()
                },
            );
        }
        // Packed after the header: [4..8] color, [8] fill rule.
        let mut p = hdr.to_vec();
        p.push(self.scratch[8]);
        p.extend_from_slice(&self.scratch[4..8]);
        p.extend([rw as f32, rh as f32, groups as f32]);
        // Group colors: the node's own, or a group's color faded with it.
        let node_alpha = self.scratch[7];
        if geo.groups.is_empty() {
            p.extend_from_slice(&self.scratch[4..8]);
        }
        for g in &geo.groups {
            match g {
                None => p.extend_from_slice(&self.scratch[4..8]),
                Some(c) => {
                    let a = c[3] * node_alpha;
                    p.extend([c[0] * a, c[1] * a, c[2] * a, a]);
                }
            }
        }
        // Color glyphs: their bitmaps in the atlas, and per glyph the map
        // from frame px to its unit square.
        let records = self.glyph_records(geo, list)?;
        p.extend([(records.len() / 12) as f32, x0 as f32, y0 as f32, image_opacity]);
        let atlas = match (&self.glyph_atlas, records.is_empty()) {
            (Some(a), false) => a.tex.clone(),
            _ => self.placeholder.clone(),
        };
        let record_bytes: &[u8] = if records.is_empty() {
            &[0u8; 48]
        } else {
            unsafe { std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), records.len() * 4) }
        };
        list.dispatch_ex(
            &self.kernels.utility("k_raster_resolve"),
            &tex,
            &[&atlas],
            &p,
            Bindings {
                buffers: &[acc.bind(), BufferBinding::Data(record_bytes)],
                grid: Some((256, tex.desc().height)),
                threadgroup: Some((256, 1)),
                ..Default::default()
            },
        );
        Ok(Placed {
            tex,
            origin: [x0 as f32 * px, y0 as f32 * px],
            scale: px,
        })
    }
}

/// The lines of `geo` that draw in `region` (texels, as `k_raster_lines` takes
/// it): all of them, unless some are above it, below it or right of it, which
/// add nothing to what is read there. (Those left of it add how far into the
/// region the shape is: they stay.) Worked out as the GPU does, with a texel
/// to spare, so the GPU adds up exactly what it did with all of them. A shape
/// far larger than the picture sends only its part of it, at each step of a
/// blur.
fn lines_in(geo: &geom::Geometry, region: [i64; 4]) -> std::borrow::Cow<'_, [f32]> {
    let [x0, y0, x1, y1] = region;
    let (ox, oy) = (x0 as f32, y0 as f32);
    let (w, h) = ((x1 - x0) as f32, (y1 - y0) as f32);
    let b = geo.bounds;
    if b[1] - oy >= -1.0 && b[3] - oy <= h + 1.0 && b[2] - ox <= w + 1.0 {
        return std::borrow::Cow::Borrowed(&geo.segments);
    }
    let away = |s: &[f32]| {
        let (ay, by) = (s[1] - oy, s[3] - oy);
        s[1] == s[3] || ay.max(by) < -1.0 || ay.min(by) > h + 1.0 || (s[0] - ox).min(s[2] - ox) > w + 1.0
    };
    let mut kept = Vec::new();
    let mut keep = |lines: &[f32]| {
        for s in lines.chunks_exact(8) {
            if !away(s) {
                kept.extend_from_slice(s);
            }
        }
    };
    match geo.blocks.len() == geo.count().div_ceil(geom::BLOCK) {
        // A block whose lines are all above, below or right of the region is
        // passed over whole: its bounds say so of each of them, as the same
        // sums in f32 would. The others are looked at line by line.
        true => {
            for (b, lines) in geo.blocks.iter().zip(geo.segments.chunks(geom::BLOCK * 8)) {
                if !(b[3] - oy < -1.0 || b[1] - oy > h + 1.0 || b[0] - ox > w + 1.0) {
                    keep(lines);
                }
            }
        }
        false => keep(&geo.segments),
    }
    std::borrow::Cow::Owned(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer's texture is as large as the layer asks for, whatever it was
    /// drawn in before: its size shows (by a hair) in what reads it.
    #[test]
    fn a_layer_has_a_texture_of_its_own_size_after_any() {
        let mut r = Renderer::new_on_demand(Device::new().unwrap()).unwrap();
        let alone = r.raster_texture(None, 200, 90).unwrap().desc();
        for (w, h) in [(700, 500), (190, 80), (10, 900)] {
            let before = Placed {
                tex: r.raster_texture(None, w, h).unwrap(),
                origin: [0.0; 2],
                scale: 1.0,
            };
            let after = r.raster_texture(Some(before), 200, 90).unwrap().desc();
            assert_eq!(after, alone, "after {w} x {h}");
        }
    }

    /// Keys kept during a frame are the keys worked out afresh, and none is
    /// kept past it: a node that changes between frames (where the one before
    /// was) gets its own.
    #[test]
    fn keys_are_kept_for_a_frame_only() {
        let node = |d: &str| {
            let mut n = ultrafast_graph::Node {
                op: "path".into(),
                ..Default::default()
            };
            n.params.insert("d".into(), ultrafast_graph::Param::Text(d.into()));
            n
        };
        let outer = ops::Affine::scale(2.0, 2.0);
        let mut keys = Keys::default();
        let mut a = node("M0 0L10 0L10 10Z");
        keys.begin();
        let first = keys.geometry(&a, 0.5, &outer);
        assert_eq!(first, geom::geometry_key(&a, 0.5, &outer));
        assert_eq!(keys.content(&a, 0.5), geom::content_key(&a, 0.5));
        assert_eq!(keys.geometry(&a, 0.5, &outer), first);
        let larger = ops::Affine::scale(3.0, 3.0);
        assert_ne!(
            keys.geometry(&a, 0.5, &larger),
            first,
            "another placement is another key"
        );
        keys.end();
        a.params
            .insert("d".into(), ultrafast_graph::Param::Text("M0 0L20 0L20 20Z".into()));
        for on in [false, true] {
            if on {
                keys.begin();
            }
            assert_eq!(keys.geometry(&a, 0.5, &outer), geom::geometry_key(&a, 0.5, &outer));
            assert_ne!(keys.geometry(&a, 0.5, &outer), first);
            assert_eq!(keys.content(&a, 0.5), geom::content_key(&a, 0.5));
        }
    }

    /// Lines with the bounds of each block, as [`geom::Cut::placed`] makes them.
    fn blocked(segments: Vec<f32>) -> geom::Geometry {
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        let blocks: Vec<[f32; 4]> = segments
            .chunks(geom::BLOCK * 8)
            .map(|lines| {
                let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for s in lines.chunks_exact(8) {
                    b = [
                        b[0].min(s[0]).min(s[2]),
                        b[1].min(s[1]).min(s[3]),
                        b[2].max(s[0]).max(s[2]),
                        b[3].max(s[1]).max(s[3]),
                    ];
                }
                bounds = [
                    bounds[0].min(b[0]),
                    bounds[1].min(b[1]),
                    bounds[2].max(b[2]),
                    bounds[3].max(b[3]),
                ];
                b
            })
            .collect();
        geom::Geometry {
            segments,
            bounds,
            blocks,
            ..Default::default()
        }
    }

    #[test]
    fn whole_blocks_left_out_keep_the_same_lines() {
        // Outlines that wander far off the region and back, in every
        // direction, with flat lines and lines on its edges; regions of
        // several sizes and places, some of them past the lines.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..200 {
            let n = [1, 63, 64, 65, 500, 3000][case % 6];
            let (mut x, mut y) = (0.0f32, 0.0f32);
            let wide = [10.0, 300.0, 5000.0][case % 3];
            let mut segments = Vec::new();
            for _ in 0..n {
                let (nx, ny) = match next() < 0.1 {
                    true => (x + (next() as f32 - 0.5) * wide, y),
                    false => (x + (next() as f32 - 0.5) * wide, y + (next() as f32 - 0.5) * wide),
                };
                let (nx, ny) = match next() < 0.05 {
                    true => (nx.round(), ny.round()),
                    false => (nx, ny),
                };
                segments.extend([x, y, nx, ny, 1.0, 0.0, 0.0, 0.0]);
                (x, y) = (nx, ny);
            }
            let all = blocked(segments);
            let one_by_one = geom::Geometry {
                blocks: Vec::new(),
                ..all.clone()
            };
            for _ in 0..8 {
                let (x0, y0) = (
                    (next() * 2.0 - 1.0) * wide as f64 * 3.0,
                    (next() * 2.0 - 1.0) * wide as f64 * 3.0,
                );
                let (w, h) = (1.0 + next() * wide as f64, 1.0 + next() * wide as f64);
                let region = [x0 as i64, y0 as i64, (x0 + w) as i64 + 1, (y0 + h) as i64 + 1];
                let (a, b) = (lines_in(&all, region), lines_in(&one_by_one, region));
                assert_eq!(a.len() % 8, 0);
                assert!(
                    a.iter().zip(b.iter()).all(|(p, q)| p.to_bits() == q.to_bits()) && a.len() == b.len(),
                    "case {case}, region {region:?}: {} lines against {}",
                    a.len() / 8,
                    b.len() / 8
                );
            }
        }
    }
}
