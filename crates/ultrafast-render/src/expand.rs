//! Nodes that stand for other nodes (blocks, stacks, captions, transitions,
//! imported files...) turned into them, and the document flattened, before
//! planning. Each kind is one entry of [`PASSES`].

use super::*;

type UsedBy = fn(&Document) -> bool;

/// Lays documents out. Needs no GPU (but to find faces in footage that were
/// never tracked).
pub(crate) struct Expander<'a> {
    pub device: Option<&'a Device>,
    pub base_dir: &'a Path,
    pub fonts: &'a mut geom::Fonts,
    pub kept: &'a mut Kept,
    pub diagnostics: &'a mut Vec<Diagnostic>,
    /// What is found wrong with it, when that is looked for.
    pub found: Option<&'a mut Found>,
}

/// What is wrong with a document that shows as it is laid out, without a picture.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Found {
    /// What should touch and doesn't, and what is wrong with what is stuck.
    pub misses: Vec<snap::Problem>,
    /// What its transforms stretch rather than draw moved, as (node, message).
    pub stretched: Vec<(NodeId, String)>,
}

impl Found {
    /// With what is `more`, each once.
    pub(crate) fn add(&mut self, more: Found) {
        fn new<T: PartialEq>(all: &mut Vec<T>, more: Vec<T>) {
            for x in more {
                if !all.contains(&x) {
                    all.push(x);
                }
            }
        }
        new(&mut self.misses, more.misses);
        new(&mut self.stretched, more.stretched);
    }
}

/// What is kept from one document to the next.
#[derive(Default)]
pub(crate) struct Kept {
    /// Built blocks by their params and frame size.
    blocks: HashMap<String, Arc<ultrafast_graph::Component>>,
    /// Built caption tracks by their params and transcript file time.
    captions: HashMap<String, Arc<ultrafast_graph::Component>>,
    /// Built face-follow cameras by their params, face file time and format.
    follows: HashMap<String, Arc<ultrafast_graph::Component>>,
    /// Imported SVG files by (src, size), with the file time they were read at.
    svgs: Imports<svg::Imported>,
    lotties: Imports<lottie::Imported>,
    /// Loudness envelopes of soundtracks driving params (120 per second,
    /// normalized), by file, band and release.
    envelopes: HashMap<String, Option<Arc<Vec<f32>>>>,
}

/// One kind of node that stands for others.
struct ExpandPass {
    used_by: UsedBy,
    /// The document with those nodes turned into what they stand for.
    run: fn(&mut Expander, &Document) -> Document,
}

/// Every kind, in the order they run: what one makes, later ones may expand
/// further.
const PASSES: &[ExpandPass] = &[
    ExpandPass {
        used_by: |d| uses_op(d, &["block", "code"]),
        run: |x, d| x.pass_blocks(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, &["stack"]),
        run: |x, d| x.pass_stacks(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, &["raymarch"]),
        run: |x, d| x.pass_raymarch(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, &["transition"]),
        run: |x, d| x.pass_transitions(d),
    },
    ExpandPass {
        used_by: |d| anywhere(d, flat3d::used_by),
        run: |x, d| x.pass_pins(d),
    },
    ExpandPass {
        used_by: |d| anywhere(d, rig::used_by),
        run: |x, d| x.pass_rigs(d),
    },
    ExpandPass {
        used_by: |d| anywhere(d, hand::used_by),
        run: |x, d| x.everywhere(d, hand::used_by, hand::expand),
    },
    ExpandPass {
        used_by: |d| anywhere(d, effects::used_by),
        run: |x, d| x.pass_effects(d),
    },
    ExpandPass {
        used_by: |d| anywhere(d, texture::used_by),
        run: |x, d| x.pass_textures(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, looks::OPS),
        run: |x, d| x.pass_looks(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, camera2d::OPS),
        run: |x, d| x.pass_cameras(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, &["captions"]),
        run: |x, d| x.pass_captions(d),
    },
    ExpandPass {
        used_by: |d| uses_op(d, &["clip_camera"]),
        run: |x, d| x.pass_follow(d),
    },
    ExpandPass {
        used_by: svg::used_by,
        run: |x, d| x.pass_svgs(d),
    },
    ExpandPass {
        used_by: lottie::used_by,
        run: |x, d| x.pass_lotties(d),
    },
];

/// Ops that read their params as they expand.
const PER_INSTANCE: &[&str] = &[
    "block",
    "code",
    "stack",
    "captions",
    "clip_camera",
    "svg",
    "lottie",
    "light_pool",
    "cast_shadow",
    "scene2d",
    "camera2d",
    "rig",
    "pin3d",
    "hand",
];

/// An empty layer.
fn clear_layer() -> ultrafast_graph::Node {
    ultrafast_graph::Node {
        op: "solid".into(),
        params: [("color".to_string(), ultrafast_graph::Param::Text("#00000000".into()))].into(),
        ..Default::default()
    }
}

type Imports<T> = HashMap<String, (Option<std::time::SystemTime>, Arc<T>)>;

/// What a node imports, kept while its file stays as it was.
fn imported<T, E>(
    kept: &mut Imports<T>,
    node: &ultrafast_graph::Node,
    base: &Path,
    import: impl FnOnce(&ultrafast_graph::Node) -> Result<T, E>,
) -> Result<Arc<T>, E> {
    let key = format!("{:?}", (node.params.get("src"), node.params.get("size")));
    let src = match node.params.get("src") {
        Some(ultrafast_graph::Param::Text(s)) => base.join(s),
        _ => PathBuf::new(),
    };
    let mtime = std::fs::metadata(&src).and_then(|m| m.modified()).ok();
    if let Some((m, imp)) = kept.get(&key)
        && *m == mtime
    {
        return Ok(imp.clone());
    }
    let imp = Arc::new(import(node)?);
    kept.insert(key, (mtime, imp.clone()));
    Ok(imp)
}

pub(crate) type Expansion = (Document, Vec<(String, String)>);

/// Whether a node of the document or of one of its components is one of
/// `ops`.
pub(crate) fn uses_op(doc: &Document, ops: &[&str]) -> bool {
    let any = |nodes: &BTreeMap<String, ultrafast_graph::Node>| nodes.values().any(|n| ops.contains(&n.op.as_str()));
    any(&doc.nodes) || doc.components.values().any(|c| any(&c.nodes))
}

/// Whether `used_by` finds something in the document or one of its
/// components.
fn anywhere(doc: &Document, used_by: UsedBy) -> bool {
    used_by(doc)
        || doc.components.values().any(|c| {
            used_by(&Document::of_graph(
                doc.version,
                doc.format,
                c.output.clone(),
                c.nodes.clone(),
            ))
        })
}

/// Runs a node expansion on the document and inside every component (a
/// film pulled in as a component keeps its raymarch scenes and
/// transitions). None when nothing uses it.
fn expand_everywhere(
    doc: &Document,
    used_by: fn(&Document) -> bool,
    expand: fn(&Document) -> Expansion,
) -> Option<Expansion> {
    // (What an export's quality level set for raymarches holds inside
    // components too.)
    let as_doc = |c: &ultrafast_graph::Component| {
        let mut d = Document::of_graph(doc.version, doc.format, c.output.clone(), c.nodes.clone());
        d.raymarch_samples = doc.raymarch_samples;
        d
    };
    let inner: Vec<&String> = doc
        .components
        .iter()
        .filter(|(_, c)| used_by(&as_doc(c)))
        .map(|(name, _)| name)
        .collect();
    if !used_by(doc) && inner.is_empty() {
        return None;
    }
    let (mut out, mut problems) = if used_by(doc) {
        expand(doc)
    } else {
        (doc.clone(), Vec::new())
    };
    for name in inner {
        let (d, p) = expand(&as_doc(&doc.components[name]));
        if let Some(c) = out.components.get_mut(name) {
            c.nodes = d.nodes;
        }
        problems.extend(p.into_iter().map(|(n, m)| (format!("{name}/{n}"), m)));
    }
    Some((out, problems))
}

/// Whether rendering `doc` goes through [`Renderer::flattened`].
pub(crate) fn needs_flat(doc: &Document) -> bool {
    doc.needs_flatten()
        || canvas::used_by(doc)
        || builtins::used_by(doc)
        || PASSES.iter().any(|p| (p.used_by)(doc))
        || pushdown::wanted(doc)
        || light::used_by(doc)
        || instances::used_by(doc)
        || !doc.components.is_empty()
        || snap::used_by(doc)
}

/// Loudness of `pcm` in a band, 120 values per second, with an instant
/// attack and a `release` (seconds), normalized so the loudest moment is 1.
pub(crate) fn audio_envelope(pcm: &ultrafast_media::audio::Pcm, band: &str, release: f64) -> Vec<f32> {
    let rate = ultrafast_media::audio::RATE as f32;
    let one_pole = |cut: f32| 1.0 - (-2.0 * std::f32::consts::PI * cut / rate).exp();
    let (lo_a, hi_a) = match band {
        "low" => (one_pole(160.0), 0.0),
        "mid" => (one_pole(2400.0), one_pole(250.0)),
        "high" => (1.0, one_pole(4500.0)),
        _ => (1.0, 0.0),
    };
    let win = (rate / 120.0) as usize;
    let mut out = Vec::with_capacity(pcm.frames() / win + 1);
    let (mut lp, mut hp_lp, mut acc, mut n) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    for f in pcm.samples.chunks_exact(ultrafast_media::audio::CHANNELS) {
        let x = (f[0] + f[1]) * 0.5;
        lp += lo_a * (x - lp);
        hp_lp += hi_a * (lp - hp_lp);
        let y = lp - hp_lp;
        acc += y * y;
        n += 1;
        if n == win {
            out.push((acc / n as f32).sqrt());
            acc = 0.0;
            n = 0;
        }
    }
    // Peak follower: rises at once, falls over `release`.
    let fall = (-1.0 / (120.0 * release.max(1e-3) as f32)).exp();
    let mut e = 0.0f32;
    for v in out.iter_mut() {
        e = v.max(e * fall);
        *v = e;
    }
    let peak = out.iter().copied().fold(1e-9f32, f32::max);
    for v in out.iter_mut() {
        *v /= peak;
    }
    out
}

impl Renderer {
    /// The document with components expanded and every node of [`PASSES`]
    /// turned into what it stands for, cached per revision.
    pub(crate) fn flattened(&mut self, doc: &Document) -> Result<Arc<ultrafast_graph::Flat>, RenderError> {
        let key = layouts::which(doc);
        if let Some((k, l)) = &self.laid
            && *k == key
        {
            let l = l.clone();
            self.set_text(&l);
            return Ok(l.flat.clone());
        }
        let whole = self.whole;
        let mut said = Vec::new();
        // (What is found is the same whichever way the layers are drawn.)
        let mut found = self.found.as_ref().filter(|_| !whole).map(|_| Found::default());
        let layouts = self.layouts.clone();
        let mut make = || {
            let mut x = self.expander();
            x.diagnostics = &mut said;
            x.found = found.as_mut();
            lay_out(x, doc, whole)
        };
        let made = match layouts {
            Some(all) => all.laid(doc, whole, make),
            None => make().map(Arc::new),
        };
        let l = match made {
            Ok(l) => l,
            Err(e) => {
                said.into_iter().for_each(|d| self.diagnose(&d.node, d.message));
                self.finds(found.unwrap_or_default());
                return Err(e);
            }
        };
        for d in &l.said {
            self.diagnose(&d.node, d.message.clone());
        }
        self.finds(l.found.clone());
        self.set_text(&l);
        self.canvases.forget();
        self.canvases.list = l.canvases.clone();
        let flat = l.flat.clone();
        self.laid = Some((key, l));
        Ok(flat)
    }

    /// More that is wrong with what is looked through now (see
    /// [`Renderer::check`]).
    fn finds(&mut self, more: Found) {
        if let Some(all) = &mut self.found {
            all.add(more);
        }
    }

    /// Text is set from here on as `l` sets it.
    fn set_text(&mut self, l: &Laid) {
        self.fonts.set_own(l.words.clone());
        self.fonts.set_named(&l.fonts, &self.base_dir);
        self.plain = None;
    }

    /// Text is set from here on as `doc` sets it, a document that needn't be
    /// laid out.
    pub(crate) fn set_plain_text(&mut self, doc: &Document) {
        let key = layouts::which(doc);
        if self.plain != Some(key) {
            self.fonts.set_own(None);
            self.fonts.set_named(&doc.fonts_named(), &self.base_dir);
            self.plain = Some(key);
        }
    }

    pub(crate) fn expander(&mut self) -> Expander<'_> {
        Expander {
            device: Some(&self.device),
            base_dir: &self.base_dir,
            fonts: &mut self.fonts,
            kept: &mut self.kept,
            diagnostics: &mut self.diagnostics,
            found: None,
        }
    }
}

/// Lays `doc` out for whoever draws it (`whole`: every layer a node of its
/// own). What `x` says of it goes with it, unless it can't be.
pub(crate) fn lay_out(mut x: Expander, doc: &Document, whole: bool) -> Result<Laid, RenderError> {
    let (flat, canvases) = x.moved(doc, !whole)?;
    Ok(Laid {
        flat: Arc::new(flat),
        canvases,
        words: x.fonts.own(),
        fonts: x.fonts.named().clone(),
        said: std::mem::take(x.diagnostics),
        found: x.found.map(std::mem::take).unwrap_or_default(),
    })
}

/// Whether it is what cuts out a `stroke_outline`: that component's shader.
pub(crate) fn is_outline(n: &ultrafast_graph::Node) -> bool {
    static SHADER: std::sync::LazyLock<Option<ultrafast_graph::Param>> = std::sync::LazyLock::new(|| {
        let (_, outline) = builtins::components()
            .iter()
            .find(|(name, _)| name == "stroke_outline")?;
        outline.nodes.get("edge")?.params.get("code").cloned()
    });
    n.op == "shader" && n.params.len() == 1 && n.params.get("code") == SHADER.as_ref()
}

/// Has it done by an op of the renderer's: a shader has to be given a picture of
/// what it reads, and could make anything of nothing.
fn outlines(doc: &mut Document) {
    let ids: Vec<NodeId> = doc
        .nodes
        .iter()
        .filter(|(_, n)| is_outline(n))
        .map(|(id, _)| id.clone())
        .collect();
    for id in ids {
        let Some(n) = doc.nodes.get_mut(&id) else { continue };
        if let Some(from) = n.inputs.remove("in0") {
            n.op = ultrafast_ops::ops::EDGE.name.into();
            n.params = Default::default();
            n.inputs.insert("source".into(), from);
        }
    }
}

/// How many nodes `doc` comes to when it is laid out, without drawing it. An
/// error if it can't be.
pub fn laid_out_nodes(doc: &Document, base_dir: &Path) -> Result<usize, RenderError> {
    let (mut fonts, mut kept, mut diagnostics) = (geom::Fonts::new(), Kept::default(), Vec::new());
    let mut x = Expander {
        device: None,
        base_dir,
        fonts: &mut fonts,
        kept: &mut kept,
        diagnostics: &mut diagnostics,
        found: None,
    };
    x.moved(doc, false).map(|f| f.0.doc.nodes.len())
}

impl Expander<'_> {
    /// The document laid out, what is lit by its light and every transform on
    /// what it moves; with whole scenes on `canvases`, if they are wanted.
    fn moved(
        &mut self,
        doc: &Document,
        canvases: bool,
    ) -> Result<(ultrafast_graph::Flat, Vec<Arc<canvas::Canvas>>), RenderError> {
        let (mut f, _) = self.laid_out(doc)?;
        if let Some(id) = canvas::named(&f.doc) {
            return Err(RenderError::UnknownOp {
                node: id.clone(),
                op: f.doc.nodes[id].op.clone(),
            });
        }
        outlines(&mut f.doc);
        let made = match canvases {
            true => canvas::take(&mut f, self.fonts, self.base_dir),
            false => Vec::new(),
        };
        if light::used_by(&f.doc) {
            let problems = light::attach(&mut f);
            self.report(problems);
        }
        if pushdown::wanted(&f.doc) && !pushdown::distribute(&mut f) {
            // (Only work that is told to stop stops it.)
            ultrafast_gpu::may_go_on()?;
            return Err(RenderError::Setup("transforms were not pushed down".into()));
        }
        if let Some(found) = &mut self.found {
            found.stretched = pushdown::notes(&f);
        }
        Ok((f, made))
    }

    /// The document with every node turned into what it stands for and every
    /// component expanded, its transforms where they were written; and what
    /// is stuck in it.
    pub fn laid_out(&mut self, doc: &Document) -> Result<(ultrafast_graph::Flat, Option<snap::Holds>), RenderError> {
        let mut doc = doc;
        // Whether what should touch in it is looked at.
        let looks = self.found.is_some() && snap::wanted(doc);
        // (A document that came with no file of its own.)
        let read;
        if doc.uses_packs() && !doc.packs_read() {
            let mut d = doc.clone();
            d.load_packs(Arc::new(ultrafast_graph::pack::Store::beside(self.base_dir)));
            read = d;
            doc = &read;
        }
        // What the film names itself: nothing a pack says has a font file
        // opened, or a font fetched.
        self.fonts.set_own(doc.own_words().map(Arc::new));
        let before = self.fonts.changes();
        self.fonts.set_named(&doc.fonts_named(), self.base_dir);
        if self.fonts.changes() != before {
            // (Blocks and captions were measured in the fonts there were.)
            *self.kept = Kept::default();
        }
        // Things that say how they are used may be named alone.
        let full = ultrafast_graph::used::named(doc);
        doc = full.as_ref().unwrap_or(doc);
        // Shots come first: everything after works inside them.
        let written = doc;
        let shots;
        if doc.uses_shots() {
            let mut d = doc.clone();
            let failed = d.load_cues(self.base_dir).err();
            let x = d.with_shots();
            self.report(
                x.problems
                    .into_iter()
                    .filter(|p| p.error)
                    .map(|p| (p.node, p.message))
                    .collect(),
            );
            match failed {
                Some(message) => self.diagnose("", message),
                None => self.report_cues(x.cue_problems),
            }
            shots = x.doc;
            doc = &shots;
        }
        // Cues are read before nodes that expand from their times: on the clock
        // of each copy that is made, then those of the document's own nodes.
        let mut unread = None;
        let heard;
        if doc.cues_unread() {
            let mut d = doc.clone();
            unread = d.load_cues(self.base_dir).err();
            heard = d;
            doc = &heard;
        }
        let mut cues = doc.cue_reader();
        // Components whose nodes expand from their params get a copy per
        // instance with the instance's values in, so those nodes expand
        // wherever they are.
        let later = snap::held::settings(doc);
        let mut own = specialize::per_instance(doc, &snap::Given::of(doc), &later, &mut cues, |n| {
            PER_INSTANCE.contains(&n.op.as_str())
                || effects::is(&n.op)
                || snap::used_by_node(n)
                || snap::held::reads_turn(n, &later)
        });
        if let Some(cues) = cues {
            let mut d = own.unwrap_or_else(|| doc.clone());
            let mut problems = cues.problems();
            problems.extend(d.read_cues());
            if let Some(message) = unread {
                let error = true;
                problems = vec![(String::new(), ultrafast_graph::cues::CueProblem { error, message })];
            }
            self.report_cues(problems);
            own = Some(d);
        }
        // What figures do with things asks for holds.
        if let Some(next) = ultrafast_graph::rig::with_holds(own.as_ref().unwrap_or(doc)) {
            own = Some(next);
        }
        // So does what they are given, and how it is held says how they hold. And
        // how large a part is seen how it is drawn.
        let sizes = snap::size::used_by(doc).then(|| self.sizes(own.as_ref().unwrap_or(doc)));
        if sizes.is_some() || snap::held::used_by(own.as_ref().unwrap_or(doc)) {
            let d = own.unwrap_or_else(|| doc.clone());
            own = Some(snap::held::told(d, &later, &sizes.unwrap_or_default()));
        }
        // What nothing of ever shows costs nothing from here on.
        if unseen::used_by(own.as_ref().unwrap_or(doc)) {
            let mut d = own.unwrap_or_else(|| doc.clone());
            unseen::leave_out(&mut d);
            own = Some(d);
        }
        let doc = own.as_ref().unwrap_or(doc);
        let (mut f, mut holds) = self.placed(doc, written, looks)?;
        // Who was to go where there is nothing does without.
        if let Some(d) = holds.as_ref().and_then(|h| h.without_lost(doc)) {
            let said = holds.map(|h| h.problems).unwrap_or_default();
            (f, holds) = self.placed(&d, written, looks)?;
            if let Some(h) = &mut holds {
                h.problems.splice(0..0, said);
            }
        }
        // Things are looked at in the film's own layers, before they go into the
        // slots of figures.
        let looked = holds.as_ref().filter(|_| looks);
        let mut misses = None;
        if let Some(h) = looked.filter(|h| h.fills_slots()) {
            let mut before = f.clone();
            self.attached(&mut before);
            misses = Some(h.misses(&before));
            snap::in_slots(&mut f, h);
        }
        let problems = self.attached(&mut f);
        self.report(problems);
        let misses = misses.or_else(|| looked.map(|h| h.misses(&f)));
        ultrafast_gpu::may_go_on()?;
        if let Some((found, misses)) = self.found.as_mut().zip(misses) {
            found.misses = misses;
        }
        Ok((f, holds))
    }

    /// Finds what copies of a layer and what stands before a pinned one are drawn
    /// as. Returns what is wrong, by node.
    fn attached(&mut self, f: &mut ultrafast_graph::Flat) -> Vec<(String, String)> {
        let mut problems = Vec::new();
        if instances::used_by(&f.doc) {
            problems = instances::attach(f, self.fonts, self.base_dir);
        }
        if flat3d::fronts(&f.doc) {
            flat3d::attach(f, self.fonts, self.base_dir);
        }
        problems
    }

    /// A document whose things are named, with all in it laid out and where
    /// what is stuck to other things is. `looks`: that is looked at next, though
    /// nothing may be stuck; nothing is in a figure's slot yet.
    fn placed(
        &mut self,
        doc: &Document,
        written: &Document,
        looks: bool,
    ) -> Result<(ultrafast_graph::Flat, Option<snap::Holds>), RenderError> {
        let mut own = None;
        // What is stuck to other things gets numbers to be.
        let mut holds = None;
        if let Some((next, h)) = snap::prepare(doc, written, looks) {
            own = Some(next);
            holds = Some(h);
        }
        let mut f = self.spread(own.as_ref().unwrap_or(doc))?;
        if let Some(h) = &mut holds {
            snap::attach(&mut f, h);
            let bad = h.problems.iter().filter(|p| p.error);
            let bad = bad.map(|p| p.clone().plain()).map(|p| (p.node, p.message));
            self.report(bad.collect());
        }
        Ok((f, holds))
    }

    /// How large the parts of a document are seen that are to be told so: what
    /// is wrong with it is said when all of it is laid out.
    fn sizes(&mut self, doc: &Document) -> snap::size::Sizes {
        let doc = snap::size::around(doc.clone());
        let mut around = Expander {
            device: self.device,
            base_dir: self.base_dir,
            fonts: self.fonts,
            kept: self.kept,
            diagnostics: &mut Vec::new(),
            found: None,
        };
        let flat = around.spread(&doc);
        flat.map(|f| snap::size::Sizes::of(doc, &f)).unwrap_or_default()
    }

    /// A document with every node turned into what it stands for and every
    /// component expanded.
    fn spread(&mut self, doc: &Document) -> Result<ultrafast_graph::Flat, RenderError> {
        let mut own = None;
        for pass in PASSES {
            let d = own.as_ref().unwrap_or(doc);
            if (pass.used_by)(d) {
                let next = (pass.run)(self, d);
                ultrafast_gpu::may_go_on()?;
                own = Some(next);
            }
        }
        let doc = own.as_ref().unwrap_or(doc);
        let mut f = if builtins::used_by(doc) {
            builtins::with_builtins(doc).flatten_in(self.base_dir)?
        } else {
            doc.flatten_in(self.base_dir)?
        };
        // A part that isn't there is no film: nothing stands in for it.
        if let Some((node, why)) = f.missing.first() {
            return Err(ultrafast_graph::DocumentError::Component(format!("node `{node}`: {why}")).into());
        }
        self.report_cues(std::mem::take(&mut f.cue_problems));
        self.bake_audio_drivers(&mut f.doc);
        Ok(f)
    }

    fn diagnose(&mut self, node: &str, message: String) {
        let d = Diagnostic {
            node: node.to_string(),
            message,
        };
        if !self.diagnostics.contains(&d) {
            self.diagnostics.push(d);
        }
    }

    /// Reports what a pass found wrong.
    fn report(&mut self, problems: Vec<(String, String)>) {
        for (n, m) in problems {
            self.diagnose(&n, m);
        }
    }

    fn report_cues(&mut self, problems: Vec<(String, ultrafast_graph::cues::CueProblem)>) {
        for (n, p) in problems.into_iter().filter(|(_, p)| p.error) {
            self.diagnose(&n, p.message);
        }
    }

    /// `block` and `code` nodes of the document and its components.
    fn pass_blocks(&mut self, doc: &Document) -> Document {
        let mut d = doc.clone();
        self.in_scopes(&mut d, &["block", "code"], Self::expand_blocks);
        if self.kept.blocks.len() > 64 {
            self.kept.blocks.clear();
        }
        d
    }

    fn pass_stacks(&mut self, doc: &Document) -> Document {
        let base = self.base_dir.to_path_buf();
        let (mut d, mut problems) = if layout::used_by(doc) {
            layout::expand(doc, &mut *self.fonts, &base)
        } else {
            (doc.clone(), Vec::new())
        };
        // Stacks inside components lay out in the component's own graph;
        // its input ports stand in as empty layers while they do.
        let inner: Vec<String> = d
            .components
            .iter()
            .filter(|(_, c)| c.nodes.values().any(|n| n.op == "stack"))
            .map(|(k, _)| k.clone())
            .collect();
        for name in inner {
            let c = &d.components[&name];
            let mut nodes = c.nodes.clone();
            let ports: Vec<String> = c.inputs.iter().map(|p| format!("${p}")).collect();
            for port in &ports {
                nodes.insert(port.clone(), clear_layer());
            }
            let scoped = Document::of_graph(d.version, d.format, c.output.clone(), nodes);
            let (mut out, p) = layout::expand(&scoped, &mut *self.fonts, &base);
            problems.extend(p.into_iter().map(|(n, m)| (format!("{name}/{n}"), m)));
            for port in &ports {
                out.nodes.remove(port);
            }
            if let Some(c) = d.components.get_mut(&name) {
                c.nodes = out.nodes;
            }
        }
        self.report(problems);
        d
    }

    fn pass_raymarch(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, raymarch::used_by, raymarch::expand)
    }

    fn pass_transitions(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, transitions::used_by, transitions::expand)
    }

    fn pass_cameras(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, camera2d::used_by, camera2d::expand)
    }

    fn pass_pins(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, flat3d::used_by, flat3d::expand)
    }

    /// Rigs, with what follows a voice read first: their motion is worked
    /// out here, before the rest of the film's sound is.
    fn pass_rigs(&mut self, doc: &Document) -> Document {
        let mut d = doc.clone();
        let duration = d.format.duration;
        let hears = |n: &ultrafast_graph::Node| n.op == "rig" && n.params.values().any(|p| !p.sounds().is_empty());
        let graphs = std::iter::once(&mut d.nodes).chain(d.components.values_mut().map(|c| &mut c.nodes));
        for nodes in graphs.filter(|nodes| nodes.values().any(hears)) {
            for p in nodes
                .values_mut()
                .filter(|n| hears(n))
                .flat_map(|n| n.params.values_mut())
            {
                self.follow_sounds(p, duration);
            }
        }
        self.everywhere(&d, rig::used_by, rig::expand)
    }

    fn pass_effects(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, effects::used_by, effects::expand)
    }

    fn pass_textures(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, texture::used_by, texture::expand)
    }

    fn pass_looks(&mut self, doc: &Document) -> Document {
        self.everywhere(doc, looks::used_by, looks::expand)
    }

    fn everywhere(&mut self, doc: &Document, used_by: UsedBy, expand: fn(&Document) -> Expansion) -> Document {
        let (d, problems) = expand_everywhere(doc, used_by, expand).unwrap_or_else(|| (doc.clone(), Vec::new()));
        self.report(problems);
        d
    }

    fn pass_captions(&mut self, doc: &Document) -> Document {
        let mut d = doc.clone();
        self.in_scopes(&mut d, &["captions"], Self::expand_captions);
        if self.kept.captions.len() > 32 {
            self.kept.captions.clear();
        }
        d
    }

    fn pass_follow(&mut self, doc: &Document) -> Document {
        let mut d = doc.clone();
        self.in_scopes(&mut d, &["clip_camera"], Self::expand_follow);
        if self.kept.follows.len() > 32 {
            self.kept.follows.clear();
        }
        d
    }

    fn pass_svgs(&mut self, doc: &Document) -> Document {
        let base = self.base_dir.to_path_buf();
        let mut problems = Vec::new();
        let svgs = &mut self.kept.svgs;
        let d = svg::expand(
            doc,
            |_, node| imported(svgs, node, &base, |node| svg::import_node(node, &base)),
            |node, msg| problems.push((node.to_string(), msg)),
        );
        self.report(problems);
        d
    }

    fn pass_lotties(&mut self, doc: &Document) -> Document {
        let base = self.base_dir.to_path_buf();
        let mut problems = Vec::new();
        let (cache, fonts) = (&mut self.kept.lotties, &mut *self.fonts);
        let d = lottie::expand(
            doc,
            |_, node| imported(cache, node, &base, |node| lottie::import_node(node, &base, fonts)),
            |node, msg| problems.push((node.to_string(), msg)),
        );
        self.report(problems);
        d
    }

    /// Runs the expansion pass of `ops` on the document's own nodes and on
    /// each component's, where there are any (`scope` names where, for the
    /// components a pass makes), adding what it makes to the document's
    /// components.
    pub(crate) fn in_scopes(
        &mut self,
        d: &mut Document,
        ops: &[&str],
        mut pass: impl FnMut(
            &mut Self,
            &mut BTreeMap<String, ultrafast_graph::Node>,
            &mut BTreeMap<String, ultrafast_graph::Component>,
            &ultrafast_graph::Format,
            &str,
        ),
    ) {
        let fmt = d.format;
        let mut made = BTreeMap::new();
        let has = |nodes: &ultrafast_graph::Nodes| nodes.values().any(|n| ops.contains(&n.op.as_str()));
        if has(&d.nodes) {
            pass(self, &mut d.nodes, &mut made, &fmt, "");
        }
        for (name, c) in d.components.iter_mut().filter(|(_, c)| has(&c.nodes)) {
            pass(self, &mut c.nodes, &mut made, &fmt, &format!("{name}/"));
        }
        d.components.extend(made);
    }

    /// `block` and `code` nodes become components of their own.
    pub(crate) fn expand_blocks(
        &mut self,
        nodes: &mut BTreeMap<String, ultrafast_graph::Node>,
        made: &mut BTreeMap<String, ultrafast_graph::Component>,
        fmt: &ultrafast_graph::Format,
        scope: &str,
    ) {
        let base = self.base_dir.to_path_buf();
        let ids: Vec<String> = nodes
            .iter()
            .filter(|(_, n)| n.op == "block" || n.op == "code")
            .map(|(k, _)| k.clone())
            .collect();
        for id in ids {
            let node = nodes[&id].clone();
            let key = format!("{}|{:?}|{:?}", node.op, node.params, (fmt.width, fmt.height));
            let built = match self.kept.blocks.get(&key) {
                Some(c) => Ok(c.clone()),
                None if node.op == "code" => code::build(&node, fmt, &mut *self.fonts, &base).map(Arc::new),
                None => blocks::build(&node, fmt, &mut *self.fonts, &base).map(Arc::new),
            };
            let n = nodes.get_mut(&id).unwrap();
            match built {
                Ok(c) => {
                    self.kept.blocks.insert(key, c.clone());
                    // A block costs nothing once it has exited: it
                    // gets a window over its own lifetime.
                    if n.op == "block"
                        && let Some(life) = blocks::lifetime(n)
                    {
                        let tm = n.timing.get_or_insert_with(Default::default);
                        if !tm.has_window() && tm.loop_duration.is_none() && tm.speed > 0.0 {
                            tm.in_point = Some(tm.offset);
                            tm.out_point = Some(tm.offset + life / tm.speed);
                        }
                    }
                    let name = format!("{}:{scope}{id}", n.op);
                    made.insert(name.clone(), (*c).clone());
                    n.op = name;
                    n.params.retain(|k, _| blocks::PARAMS.contains(&k.as_str()));
                }
                Err(e) => {
                    self.diagnose(&format!("{scope}{id}"), e);
                    n.op = "solid".into();
                    n.params = [("color".to_string(), ultrafast_graph::Param::Text("#00000000".into()))].into();
                }
            }
        }
    }

    /// `captions` nodes become components of word nodes.
    pub(crate) fn expand_captions(
        &mut self,
        nodes: &mut BTreeMap<String, ultrafast_graph::Node>,
        made: &mut BTreeMap<String, ultrafast_graph::Component>,
        fmt: &ultrafast_graph::Format,
        scope: &str,
    ) {
        let base = self.base_dir.to_path_buf();
        let ids: Vec<String> = nodes
            .iter()
            .filter(|(_, n)| n.op == "captions")
            .map(|(k, _)| k.clone())
            .collect();
        for id in ids {
            let node = nodes[&id].clone();
            let src_time = match node.params.get("src") {
                Some(ultrafast_graph::Param::Text(s)) => {
                    std::fs::metadata(base.join(s)).and_then(|m| m.modified()).ok()
                }
                _ => None,
            };
            let key = format!("{:?}|{:?}|{:?}", node.params, src_time, (fmt.width, fmt.height));
            let built = match self.kept.captions.get(&key) {
                Some(c) => Ok(c.clone()),
                None => captions::words_of(&node, &base)
                    .and_then(|w| captions::build(&w, &node, fmt, &mut *self.fonts, &base))
                    .map(Arc::new),
            };
            let n = nodes.get_mut(&id).unwrap();
            match built {
                Ok(c) => {
                    self.kept.captions.insert(key, c.clone());
                    let name = format!("captions:{scope}{id}");
                    made.insert(name.clone(), (*c).clone());
                    n.op = name;
                    n.params.retain(|k, _| captions::PARAMS.contains(&k.as_str()));
                }
                Err(e) => {
                    self.diagnose(&format!("{scope}{id}"), e);
                    n.op = "solid".into();
                    n.params = [("color".to_string(), ultrafast_graph::Param::Text("#00000000".into()))].into();
                }
            }
        }
    }

    /// A `clip_camera` node with `faces`: as given, or tracked from its
    /// footage (see [`autofaces`]) when it has none.
    pub(crate) fn with_faces(
        &mut self,
        node: &ultrafast_graph::Node,
        fmt: &ultrafast_graph::Format,
        base: &Path,
    ) -> Result<ultrafast_graph::Node, String> {
        use ultrafast_graph::Param;
        if node.params.contains_key("faces") {
            return Ok(node.clone());
        }
        let Some(Param::Text(src)) = node.params.get("src") else {
            return Err("`clip_camera` needs `src` (the source video)".into());
        };
        let num = |k: &str| {
            node.params
                .get(k)
                .and_then(|p| p.eval(0.0))
                .and_then(|v| v.first().copied())
        };
        let start = num("start").unwrap_or(0.0);
        let duration = num("duration").unwrap_or(fmt.duration);
        let path = if Path::new(src).is_absolute() {
            PathBuf::from(src)
        } else {
            base.join(src)
        };
        let Some(device) = self.device else {
            return Err("its faces are found with a GPU".into());
        };
        let faces = autofaces::track(device, &path, start, start + duration)?;
        let mut node = node.clone();
        node.params.insert("faces".into(), Param::Text(faces.to_string()));
        Ok(node)
    }

    /// `clip_camera` nodes become components of keyed video nodes.
    pub(crate) fn expand_follow(
        &mut self,
        nodes: &mut BTreeMap<String, ultrafast_graph::Node>,
        made: &mut BTreeMap<String, ultrafast_graph::Component>,
        fmt: &ultrafast_graph::Format,
        scope: &str,
    ) {
        let base = self.base_dir.to_path_buf();
        let ids: Vec<String> = nodes
            .iter()
            .filter(|(_, n)| n.op == "clip_camera")
            .map(|(k, _)| k.clone())
            .collect();
        for id in ids {
            let node = nodes[&id].clone();
            let key = format!(
                "{:?}|{:?}|{:?}",
                node.params,
                follow::inputs_time(&node, &base),
                (fmt.width, fmt.height, fmt.fps.to_bits(), fmt.duration.to_bits())
            );
            let built = match self.kept.follows.get(&key) {
                Some(c) => Ok(c.clone()),
                None => self
                    .with_faces(&node, fmt, &base)
                    .and_then(|node| follow::build(&node, fmt, &base).map(Arc::new)),
            };
            let n = nodes.get_mut(&id).unwrap();
            match built {
                Ok(c) => {
                    self.kept.follows.insert(key, c.clone());
                    let name = format!("clip_camera:{scope}{id}");
                    made.insert(name.clone(), (*c).clone());
                    n.op = name;
                    n.params.retain(|k, _| follow::PARAMS.contains(&k.as_str()));
                }
                Err(e) => {
                    self.diagnose(&format!("{scope}{id}"), e);
                    n.op = "solid".into();
                    n.params = [("color".to_string(), ultrafast_graph::Param::Text("#00000000".into()))].into();
                }
            }
        }
    }

    /// Replaces audio-driven params with keyframes (60 per second) that
    /// follow the soundtrack's loudness in the chosen band.
    pub(crate) fn bake_audio_drivers(&mut self, doc: &mut Document) {
        let duration = doc.format.duration;
        let mut baked: Vec<(String, String, ultrafast_graph::Param)> = Vec::new();
        for (id, node) in &doc.nodes {
            for (name, p) in &node.params {
                if p.sounds().is_empty() {
                    continue;
                }
                let mut followed = p.clone();
                self.follow_sounds(&mut followed, duration);
                baked.push((id.clone(), name.clone(), followed));
            }
        }
        for (id, name, p) in baked {
            doc.nodes.get_mut(&id).unwrap().params.insert(name, p);
        }
    }

    /// Puts keys in place of every sound a param follows, itself or in a
    /// value it holds.
    fn follow_sounds(&mut self, p: &mut ultrafast_graph::Param, duration: f64) {
        p.each_mut(&mut |v| {
            if let ultrafast_graph::Param::Audio { audio } = v {
                let audio = audio.clone();
                if let Some(keys) = self.audio_keys(&audio, duration) {
                    *v = keys;
                }
            }
        });
    }

    /// A param that follows a soundtrack, as keys (60 per second).
    fn audio_keys(
        &mut self,
        audio: &ultrafast_graph::driver::AudioDriver,
        duration: f64,
    ) -> Option<ultrafast_graph::Param> {
        let env = self.envelope(audio)?;
        let (lo, hi) = (
            audio.range.first().copied().unwrap_or(0.0),
            audio.range.get(1).copied().unwrap_or(1.0),
        );
        let n = (duration * 60.0).ceil() as usize + 1;
        let keys: Vec<ultrafast_graph::Key> = (0..n)
            .map(|i| {
                let t = i as f64 / 60.0;
                let k = ((t + audio.start) * 120.0).round().max(0.0) as usize;
                let v = env.get(k).copied().unwrap_or(0.0) as f64;
                ultrafast_graph::Key {
                    t,
                    v: vec![lo + (hi - lo) * v],
                    ..Default::default()
                }
            })
            .collect();
        Some(ultrafast_graph::Param::keyed(keys))
    }

    pub(crate) fn envelope(&mut self, a: &ultrafast_graph::driver::AudioDriver) -> Option<Arc<Vec<f32>>> {
        let key = format!("{}|{}|{}", a.src, a.band, a.smooth);
        if let Some(e) = self.kept.envelopes.get(&key) {
            return e.clone();
        }
        let path = media_path(&self.base_dir, &a.src);
        let env = match ultrafast_media::audio::decode(&path) {
            Ok(Some(pcm)) => Some(Arc::new(audio_envelope(&pcm, &a.band, a.smooth))),
            Ok(None) => {
                self.diagnose("audio", format!("{} has no audio track", path.display()));
                None
            }
            Err(e) => {
                self.diagnose("audio", format!("{}: {e}", path.display()));
                None
            }
        };
        self.kept.envelopes.insert(key, env.clone());
        env
    }
}
