//! Canvases in the renderer: what they show at the frame being drawn, and
//! drawing it.

use super::eval::{Of, Over, Plate, Seen};
use super::paint::Area;
use super::*;
use crate::carry::{Carried, Carry, Motion};
use crate::moves::Moves;
use crate::stack_draw::Run;
use ultrafast_graph::Format;

/// The frame canvases are looked at for.
#[derive(Debug, Clone, Copy, PartialEq)]
struct When {
    /// The shutter's start, the frame's own time and the shutter's end.
    at: [f64; 3],
    view: View,
    doc: (u64, u64),
}

impl When {
    /// Its shutter is open for no time.
    fn still(&self) -> bool {
        self.at[0] == self.at[2]
    }
}

/// The canvases of the document that was laid out last, what they show at the
/// frame being drawn, and what draws them.
#[derive(Default)]
pub(crate) struct Canvases {
    pub list: Vec<Arc<Canvas>>,
    pub painter: Painter,
    /// Whether what goes as one is drawn once where that saves little, too.
    pub plates_always: bool,
    when: Option<When>,
    /// Where the pictures of that frame are read while its shutter is open.
    read: Option<reach::Reach>,
    reads: reach::Reads,
    pub moves: Moves,
    /// By the plan node that shows it.
    looks: HashMap<usize, Arc<Look>>,
    /// Those of the frame before: they may show the same at this one.
    last: HashMap<usize, Arc<Look>>,
    /// Those found for this frame that nobody has asked for yet, and whether each
    /// shows what it did.
    ahead: HashMap<usize, (Arc<Look>, bool)>,
    /// The document's transforms over them.
    over: HashMap<NodeId, Arc<Over>>,
    /// How many of `looks` are those of the frame before.
    pub held: usize,
    /// By group: what was drawn of it last, if that is known.
    drew: HashMap<usize, Drew>,
    /// Some of them move pictures that are drawn once.
    carries: bool,
    /// What is kept of those that are drawn a sample at a time: by group, for
    /// this frame.
    ready: (u64, HashMap<usize, Ready>),
    /// What went wrong as it was asked what shows.
    failed: Option<RenderError>,
}

/// Bytes of pictures that are copied for all samples of a frame together, at
/// most.
const COPIES: u64 = 1 << 30;

/// Texels that a canvas of its own may always have, however small the frame is:
/// 64 MiB of them. (What is displaced is drawn at its own size: a small picture
/// of a large scene reads all of that.)
const ALWAYS: i64 = 1 << 23;

/// How many times large soft shapes may be drawn half as fine as they should,
/// when a sample alone has too many of them.
const COARSE: i32 = 6;

/// How many layers there are to look at for it to be worth another thread.
const WORTH: usize = 400;

/// Which canvas plan node `i` shows.
pub(crate) fn number(plan: &Plan, doc: &Document, i: usize) -> Option<usize> {
    match doc.nodes.get(&plan.nodes[i].id)?.params.get(NUMBER)? {
        Param::Number(n) => Some(*n as usize),
        _ => None,
    }
}

impl Canvases {
    /// The frame that is drawn next: at `t`, with its shutter open for `span`
    /// seconds around it. `anew`: nothing the frame before it showed is used for it.
    pub fn begin(&mut self, doc: &Document, view: View, (t, span): (f64, f64), anew: bool) {
        let when = When {
            at: [t - span / 2.0, t, t + span / 2.0],
            view,
            doc: (doc.instance, doc.revision),
        };
        if self.when != Some(when) || self.carries {
            let alike = |w: When| (w.view, w.doc) == (when.view, when.doc);
            if anew || !self.when.is_some_and(alike) {
                self.looks.clear();
                self.last.clear();
                self.over.clear();
            }
            self.when = Some(when);
            self.ahead.clear();
            if !self.looks.is_empty() {
                self.last = std::mem::take(&mut self.looks);
            }
            (self.read, self.carries, self.held) = (None, false, 0);
        }
        self.failed = None;
    }

    /// Picture `k` of the canvas at plan node `i` is not drawn at every sample, but
    /// as `carry` says. Returns whether it shows.
    pub fn carry(&mut self, i: usize, k: usize, carry: &Carry) -> bool {
        let Some(look) = self.looks.get_mut(&i).and_then(Arc::get_mut) else {
            return false;
        };
        let shows = look.carry(k, carry);
        self.carries |= shows;
        shows
    }

    /// Lets go of what is on the GPU.
    pub fn release(&mut self) {
        self.painter.release();
        self.ready = Default::default();
    }

    /// The kernels they are drawn with, for compiling ahead.
    pub fn kernels(&self) -> Vec<(String, String)> {
        let scopes = self.list.iter().map(|c| c.scopes).max();
        scopes.map_or(Vec::new(), painter::kernels)
    }

    /// Forgets what it shows.
    pub fn forget(&mut self) {
        self.list.clear();
        self.looks.clear();
        self.last.clear();
        self.ahead.clear();
        self.over.clear();
        self.drew.clear();
        (self.when, self.read) = (None, None);
    }

    /// What the canvas at plan node `i` shows at the frame.
    pub fn look(&mut self, plan: &Plan, doc: &Document, i: usize) -> Result<Arc<Look>, RenderError> {
        if let Some(l) = self.looks.get(&i) {
            return Ok(l.clone());
        }
        let when = self.when.expect("a frame");
        if self.looks.is_empty() {
            self.look_ahead(plan, doc, when)?;
        }
        let (look, holds) = match self.ahead.remove(&i) {
            Some(found) => found,
            None => self.ask(plan, doc, i, when).answer(doc.format, when)?,
        };
        self.held += usize::from(holds);
        self.looks.insert(i, look.clone());
        Ok(look)
    }

    /// Looks at what the frame before showed, side by side where that is a lot: most
    /// of it shows in this one, too. (What goes wrong is said when the one it goes
    /// wrong with is asked for.)
    fn look_ahead(&mut self, plan: &Plan, doc: &Document, when: When) -> Result<(), RenderError> {
        let shows = |i: usize| plan.nodes.get(i).is_some_and(|n| n.def.form == Form::Canvas);
        let mut all: Vec<(usize, usize)> = (self.last.iter())
            .filter(|(i, _)| shows(**i))
            .map(|(i, l)| (l.work(), *i))
            .collect();
        // (The largest first: what is left at the end is little.)
        all.sort_unstable_by(|a, b| b.cmp(a));
        let sum: usize = all.iter().map(|a| a.0).sum();
        let most = all.first().map_or(0, |a| a.0).max(WORTH);
        let threads = sum.div_ceil(most);
        if threads < 2 {
            return Ok(());
        }
        let asks: Vec<_> = (all.iter())
            .map(|&(_, i)| Mutex::new(Some(self.ask(plan, doc, i, when))))
            .collect();
        let fmt = doc.format;
        let got = helpers::each(asks.len(), 1, (threads - 1).min(helpers::most()), |k| {
            let ask = asks[k].lock().unwrap().take();
            ask.expect("asked once").answer(fmt, when)
        });
        for (&(_, i), found) in all.iter().zip(got) {
            match found {
                Ok(found) => {
                    self.ahead.insert(i, found);
                }
                // (Told to stop: whoever asks draws nothing more.)
                Err(e @ RenderError::Gpu(GpuError::Halted(_))) => return Err(e),
                Err(_) => {}
            }
        }
        Ok(())
    }

    /// What has to be known to look at the canvas at plan node `i`.
    fn ask(&mut self, plan: &Plan, doc: &Document, i: usize, when: When) -> Ask {
        let seen = self.seen(plan, doc, plan.owner[i], when);
        let canvas = number(plan, doc, i).and_then(|n| self.list.get(n)).expect("a canvas");
        let over = plan.groups.get(plan.owner[i]).and_then(|g| g.canvas.as_ref());
        // (The outermost first.)
        let mut outer: Vec<Arc<Over>> = Vec::new();
        for &t in over.into_iter().flat_map(|c| c.transforms.iter().rev()) {
            let pn = &plan.nodes[t];
            let made = self.over.get(&pn.id).filter(|o| o.is_on(&pn.chain));
            outer.push(match made {
                Some(o) => o.clone(),
                None => {
                    let made = Arc::new(Over::of(&doc.nodes[&pn.id], &pn.chain, &doc.format));
                    self.over.insert(pn.id.clone(), made.clone());
                    made
                }
            });
        }
        Ask {
            canvas: canvas.clone(),
            outer,
            seen,
            last: self.last.remove(&i),
        }
    }

    /// How many times larger than it is drawn the frame shows group `g`.
    pub fn larger(&mut self, plan: &Plan, doc: &Document, g: usize) -> f64 {
        self.when.map_or(1.0, |when| self.seen(plan, doc, g, when).larger)
    }

    /// Where the groups of a plan are read: see [`reach::Reads::needs`].
    pub fn needs(
        &mut self,
        plan: &Plan,
        doc: &Document,
        times: &[f64],
        frame_t: f64,
        px: f64,
        carried: &Carried,
    ) -> reach::Reach {
        // (Of a frame that holds still it was asked before what shows.)
        let still = |w: &When| w.still() && times == [w.at[1]] && w.at[1] == frame_t && w.view.px as f64 == px;
        match &self.read {
            Some(r) if self.when.as_ref().is_some_and(still) && !carried.any() => r.clone(),
            _ => (self.reads).needs(plan, doc, &self.list, &mut self.moves, times, frame_t, px, carried),
        }
    }

    /// How canvas group `g` shows at the frame: where it is read while the
    /// shutter is open, and how much larger the frame shows it.
    fn seen(&mut self, plan: &Plan, doc: &Document, g: usize, when: When) -> Seen {
        let px = when.view.px as f64;
        let t = when.at[1];
        if self.read.is_none() {
            let times = if when.still() { &when.at[1..2] } else { &when.at[..] };
            let none = Carried::default();
            let read = (self.reads).needs(plan, doc, &self.list, &mut self.moves, times, t, px, &none);
            self.read = Some(read);
        }
        let read = self.read.as_ref().expect("found above");
        let on = match read.region(g) {
            Some(r) => r.map(|v| v / px),
            None => [0.0, 0.0, when.view.w as f64, when.view.h as f64],
        };
        // (Its texture is up to a step larger, and one that holds still is kept for
        // as long as that is the same one.)
        let more = match plan.groups[g].is_static {
            true => f64::from(RASTER_BUCKET) + 1.0,
            false => 0.0,
        };
        Seen {
            on,
            drawn: [on[0] - more, on[1] - more, on[2] + more, on[3] + more],
            larger: if when.still() { 1.0 } else { read.larger(g) },
            least: if when.still() { f64::MIN_POSITIVE } else { eval::SEEN },
            fewest: doc.format.motion_blur.map_or(1, |m| m.samples),
        }
    }

    /// The inputs of plan node `i` that show at the frame, when it is a
    /// canvas.
    pub fn shows(&mut self, plan: &Plan, doc: &Document, i: usize) -> Option<Vec<usize>> {
        if plan.nodes[i].def.form != Form::Canvas {
            return None;
        }
        match self.look(plan, doc, i) {
            Ok(l) => Some(l.pictures()),
            Err(e) => {
                self.failed.get_or_insert(e);
                Some(Vec::new())
            }
        }
    }

    /// What went wrong in [`Canvases::shows`].
    pub fn failure(&mut self) -> Result<(), RenderError> {
        self.failed.take().map_or(Ok(()), Err)
    }

    /// Whether what plan node `i` shows moves in a way that is blurred (as
    /// far as it was looked at).
    pub fn moves(&self, i: usize) -> bool {
        self.looks.get(&i).is_some_and(|l| l.moves())
    }

    fn look_of(&self, plan: &Plan, g: usize) -> Option<&Arc<Look>> {
        self.looks.get(&plan.groups[g].canvas.as_ref()?.node)
    }

    /// How many layers all that were looked at for the frame are made of.
    pub fn layers(&self) -> usize {
        self.looks.values().map(|l| l.layers_shown()).sum()
    }

    /// How many layers of canvas group `g` are blurred, as far as it was looked
    /// at.
    pub fn movers(&self, plan: &Plan, g: usize) -> usize {
        self.look_of(plan, g).map_or(0, |l| l.movers())
    }

    /// Whether group `g` is a canvas that moves the picture that is its input
    /// `k`: on a quad, or with one that is laid out flat.
    pub fn moves_picture(&self, plan: &Plan, g: usize, k: usize) -> bool {
        self.look_of(plan, g).is_some_and(|l| l.moves_picture(k))
    }

    /// Whether all that is blurred on canvas group `g`, and its inputs `over`,
    /// lies over its inputs `under`.
    pub fn lies_over(&self, plan: &Plan, g: usize, over: &[usize], under: &[usize]) -> bool {
        self.look_of(plan, g).is_some_and(|l| l.lies_over(over, under))
    }

    /// How far (texels of the frame) the fastest thing on the canvases of
    /// `shown` groups goes during the shutter, where the frame shows it.
    pub fn travel(&self, plan: &Plan, shown: &[bool]) -> f64 {
        let of = |g: usize| {
            let look = self.look_of(plan, g)?;
            Some(look.travel * look.seen.larger)
        };
        let all = (0..plan.groups.len()).filter(|&g| shown[g]).filter_map(of);
        all.fold(0.0, f64::max)
    }
}

/// A canvas to be looked at: what moves it as a whole (the outermost first),
/// where it is read, and what it showed at the frame before.
struct Ask {
    canvas: Arc<Canvas>,
    outer: Vec<Arc<Over>>,
    seen: Seen,
    last: Option<Arc<Look>>,
}

impl Ask {
    /// What it shows, and whether that is what it showed before.
    fn answer(self, fmt: Format, when: When) -> Result<(Arc<Look>, bool), RenderError> {
        let Ask {
            canvas,
            outer,
            seen,
            mut last,
        } = self;
        let px = when.view.px as f64;
        let again = |l: &mut Look| l.again(&canvas, &outer, px, seen, when.at);
        let holds = last.as_mut().and_then(Arc::get_mut).is_some_and(again);
        let look = match last.filter(|_| holds) {
            Some(l) => {
                #[cfg(debug_assertions)]
                assert!(l.is_as(&Look::at(&canvas, outer, fmt, px, seen, when.at)?));
                l
            }
            None => Arc::new(Look::at(&canvas, outer, fmt, px, seen, when.at)?),
        };
        Ok((look, holds))
    }
}

/// What a canvas is drawn into.
pub(crate) enum Onto {
    /// This, all of it.
    Frame(Texture),
    /// A texture of its own, as large as what it draws: this one, when it is
    /// that. What was drawn into it last (as [`Renderer::encode_canvas`] says).
    Own(Option<(Placed, u64)>),
}

/// A canvas laid out to be drawn: where it is, and where it draws anything
/// (frame px).
#[derive(Clone)]
struct Laid {
    ready: painter::Ready,
    area: Area,
    bounds: ops::Rect,
    /// The pictures it reads: of which input (its plates come after them), at
    /// which sample; none where a binding is left empty.
    reads: Vec<Option<(usize, usize)>>,
}

/// What of a canvas was drawn into a texture of its own.
#[derive(Clone, Copy)]
struct Drew {
    /// Which look it had ([`Look::mark`]), where it is read, at how many samples,
    /// and what of it is cut off.
    of: (u64, Area, usize, Option<ops::Rect>),
    /// Where that is anything (frame px), and its number.
    bounds: ops::Rect,
    number: u64,
}

/// The layers of a canvas that are drawn once for all samples ([`Plate`]).
#[derive(Default)]
struct Plates {
    of: Vec<Plate>,
    /// Where each was drawn, and where in there anything is (frame px).
    at: Vec<(Placed, ops::Rect)>,
}

/// What a canvas that is drawn a sample at a time has for all of them.
#[derive(Clone)]
struct Ready {
    plates: Arc<Plates>,
    /// The rest of it. (None: all samples are too much at once, each is laid
    /// out alone.)
    laid: Option<Laid>,
}

/// So far (texels) past where a picture is read it may be looked at: between
/// its texels.
fn past([x0, y0, x1, y1]: ops::Rect) -> ops::Rect {
    [x0 - 2.0, y0 - 2.0, x1 + 2.0, y1 + 2.0]
}

/// How a canvas reads its pictures: as textures as far as a kernel can, the
/// others copied into one buffer.
struct Reads {
    /// By input: where each is (none: nothing of it shows).
    pictures: Vec<Option<paint::Shown>>,
    copies: Vec<paint::Copied>,
    /// Which input is read at which sample: the textures (none where one is
    /// left empty), then the copies.
    from: Vec<Option<(usize, usize)>>,
}

impl Reads {
    /// `of`: what of the canvas `group` is drawn, `plates`: its plates.
    /// `inputs`, `own`: as [`Renderer::encode_canvas`] has them. `content`:
    /// where each group drew anything (frame px), `spots`: where at any sample,
    /// if it is drawn again at each and this is to do for all of them. `times`:
    /// the samples.
    #[allow(clippy::too_many_arguments)]
    fn of(
        look: &Look,
        of: Of,
        plates: &Plates,
        group: &plan::Group,
        (inputs, own): (&[Placed], &HashMap<usize, Vec<Placed>>),
        content: &[ops::Rect],
        area: Area,
        px: f64,
        times: &[f64],
        spots: &[Option<ops::Rect>],
    ) -> Reads {
        struct Read {
            input: usize,
            at: ops::Rect,
            samples: usize,
            copy: Option<paint::Copied>,
        }
        let read = |r: eval::Reading| {
            let input = r.picture;
            let own = own.get(&input);
            let at = match group.textures[input] {
                _ if let Some(all) = own => all.iter().map(extent).fold(ops::EMPTY, ops::union),
                TexSource::Group(g) if let Some(Some(all)) = spots.get(g) => *all,
                TexSource::Group(g) => intersect(extent(&inputs[input]), content[g]),
                _ => extent(&inputs[input]),
            };
            let at = at.map(|v| v / px);
            let want = r.on_quads.map_or(area.rect(), |r| past(r.map(|v| v / px)));
            let want = match &r.carry {
                None => want,
                Some(c) => past(eval::from_there(times.iter().map(|&t| c.put(t)), want)),
            };
            Read {
                input,
                at,
                samples: own.map_or(1, |all| all.len()),
                copy: paint::Copied::of(0, at, want),
            }
        };
        let mut all: Vec<Read> = look.reads(of).into_iter().map(read).collect();
        for (k, (p, (_, at))) in plates.of.iter().zip(&plates.at).enumerate() {
            let at = at.map(|v| v / px);
            let want = match &p.goes {
                None => area.rect(),
                Some(goes) => past(look.was(goes, times, area.rect())),
            };
            all.push(Read {
                input: inputs.len() + k,
                at,
                samples: 1,
                copy: paint::Copied::of(0, at, want),
            });
        }
        // The largest are read as textures: copies take as much again.
        let mut order: Vec<usize> = (0..all.len()).collect();
        if all.iter().map(|r| r.samples).sum::<usize>() > painter::PICTURES {
            let size = |r: &Read| r.copy.map_or(0, |c| c.size[0] as u64 * c.size[1] as u64);
            order.sort_by_key(|&i| std::cmp::Reverse(size(&all[i])));
        }
        let mut bound = vec![false; all.len()];
        let mut left = painter::PICTURES;
        for i in order {
            if all[i].samples <= left {
                left -= all[i].samples;
                bound[i] = true;
            }
        }
        let mut pictures = vec![None; inputs.len() + plates.of.len()];
        let (mut copies, mut from, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        for (r, bound) in all.iter().zip(bound) {
            let samples = (0..r.samples).map(|s| Some((r.input, s)));
            let how = match (bound, r.copy) {
                (true, _) => {
                    from.extend(samples);
                    paint::What::Picture((from.len() - r.samples) as u8)
                }
                (false, None) => continue,
                (false, Some(copy)) => {
                    let first = copies.len() as u32;
                    for s in samples {
                        rest.push(s);
                        let input = painter::PICTURES + rest.len() - 1;
                        copies.push(paint::Copied { input, ..copy });
                    }
                    paint::What::Copied(first)
                }
            };
            pictures[r.input] = Some(paint::Shown {
                bounds: r.at,
                how,
                own: own.get(&r.input).map_or(0, |all| all.len() as u32),
            });
        }
        if !rest.is_empty() {
            from.resize(painter::PICTURES, None);
            from.append(&mut rest);
        }
        Reads { pictures, copies, from }
    }
}

impl Renderer {
    /// Draws canvas group `gi`, where it is read outside the frame (`region`)
    /// or on the frame. Returns that, where it drew anything (frame px), and a
    /// number for what that is: the same one for the same picture, 0 where that
    /// isn't known. `own`: the inputs that are another picture at each sample,
    /// when it draws them all.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_canvas(
        &mut self,
        plan: &Plan,
        gi: usize,
        inputs: &[Placed],
        own: &HashMap<usize, Vec<Placed>>,
        content: &[ops::Rect],
        region: Option<Region>,
        doc: &Document,
        run: Run,
        onto: Onto,
        list: &mut CommandList,
    ) -> Result<(Placed, ops::Rect, u64), RenderError> {
        let node = plan.groups[gi].canvas.as_ref().expect("a canvas").node;
        let look = self.canvases.look(plan, doc, node)?;
        let (mut sample, samples) = match run {
            Run::All(t) => (0, t.len()),
            Run::One(_, s) => (s, 1),
        };
        let one = matches!(run, Run::One(..));
        let c = &mut self.canvases;
        // More samples than a tile's steps are worked out for at once are drawn
        // in several goes.
        let goes = match c.painter.plain {
            true => 1,
            false => samples.div_ceil(paint::STEPPED),
        };
        let each = samples.div_ceil(goes);
        if c.ready.0 != self.frame_no {
            c.ready = (self.frame_no, HashMap::new());
        }
        let known = c.ready.1.get(&gi).filter(|_| one).cloned();
        let area = match region {
            Some(r) => Area {
                origin: [r.x, r.y],
                size: [r.w, r.h],
            },
            None => Area {
                origin: [0, 0],
                size: [self.view.w, self.view.h],
            },
        };
        // (What holds still needn't be laid out to know that it does. Tests do so all
        // the same, and look whether it did.)
        let now = (look.mark, area, samples, self.needs.cut(gi));
        let drew = c.drew.get(&gi).filter(|d| d.of == now && !one).copied();
        if let (Onto::Own(Some((held, last))), Some(d)) = (&onto, drew)
            && d.number == *last
            && !self.no_skip
            && !cfg!(debug_assertions)
        {
            if std::env::var_os("ULTRAFAST_DEBUG_CANVAS").is_some() {
                eprintln!("canvas g{gi} t={:.3}: holds still; as it was", look.time());
            }
            return Ok((held.clone(), d.bounds, d.number));
        }
        let plates = match &known {
            Some(k) => k.plates.clone(),
            None => Arc::new(self.encode_plates(plan, gi, &look, (inputs, own), content, area, doc, run, list)?),
        };
        let c = &mut self.canvases;
        let mut gpu = painter::Gpu {
            device: &self.device,
            kernels: &self.kernels,
            placeholder: &self.placeholder,
            frame: self.frame_no,
            turn: 0,
            apart: self.pool.apart,
            copies: COPIES,
        };
        let px = self.view.px as f64;
        let mut number = 0;
        let laid = match known {
            Some(Ready { laid: Some(l), .. }) => l,
            known => {
                // (One sample is all there is of a frame that holds still.)
                let mut apart = known.is_some() || !one && samples == 1;
                let start = Instant::now();
                let mut coarse = 0;
                let laid = loop {
                    // Its samples, the one of them it is for if it is for one, and
                    // when what it reads is read.
                    let (times, alone, read) = match run {
                        Run::One(t, s) if apart => {
                            // (What the others have for one frame goes with it: they
                            // are laid out alone from here on too.)
                            c.ready.1.values_mut().for_each(|r| r.laid = None);
                            (sample, gpu.turn) = (0, s + 1);
                            (t, Some(s), &t[s..=s])
                        }
                        Run::All(t) | Run::One(t, _) => (t, None, t),
                    };
                    // What several samples copy is kept small: each by itself needs
                    // less.
                    gpu.copies = match (apart, c.painter.copies_most) {
                        (_, Some(most)) => most,
                        (true, None) => u64::MAX,
                        (false, None) => COPIES,
                    };
                    let group = &plan.groups[gi];
                    let of = Of::All(&plates.of);
                    let Reads { pictures, copies, from } = Reads::of(
                        &look,
                        of,
                        &plates,
                        group,
                        (inputs, own),
                        content,
                        area,
                        px,
                        read,
                        if one && !apart { &self.mb_spots } else { &[] },
                    );
                    let scene = look.scene(of, times, alone, &pictures, copies, area, coarse)?;
                    let made = start.elapsed();
                    let area = match &onto {
                        Onto::Frame(_) => area,
                        Onto::Own(_) => {
                            let room = scene.room(area);
                            let ([x, y], [w, h]) = (room.origin, room.size.map(i64::from));
                            let frame = [self.view.w, self.view.h].map(i64::from);
                            let r = [x, y, x + w, y + h];
                            // (More than a texture takes: what is nearest to the frame.)
                            let most = reach::nine_frames(frame).max(ALWAYS);
                            let [x0, y0, x1, y1] = reach::held(r, [0, 0, frame[0], frame[1]], most);
                            Area {
                                origin: [x0, y0],
                                size: [(x1 - x0) as u32, (y1 - y0) as u32],
                            }
                        }
                    };
                    let packed = scene.pack(area, each, &c.painter.fits(&gpu), !c.painter.plain);
                    let bounds = intersect(scene.bounds(), area.rect()).map(|v| v * px);
                    // (Before a camera that stands still most of a scene is as it was,
                    // and so is, for a while, a sheet that copies are stamped from.)
                    let same = match &onto {
                        Onto::Own(held) if !one && inputs.is_empty() && plates.of.is_empty() => {
                            number = scene.number(&packed, samples, self.needs.cut(gi));
                            debug_assert!(drew.is_none_or(|d| (d.number, d.bounds) == (number, bounds)));
                            c.drew.insert(
                                gi,
                                Drew {
                                    of: now,
                                    bounds,
                                    number,
                                },
                            );
                            held.as_ref().filter(|(_, last)| *last == number && !self.no_skip)
                        }
                        _ => None,
                    };
                    let laid = start.elapsed();
                    if std::env::var_os("ULTRAFAST_DEBUG_CANVAS").is_some() {
                        eprintln!(
                            "canvas g{gi} t={:.3}{}: {}x{} at {},{}: {}, {} plates, {samples} samples, {} bands, {} KB; look {:.2} ms, \
                         scene {:.2} ms, layout {:.2} ms{}",
                            look.time(),
                            if one { ", one sample" } else { "" },
                            area.size[0],
                            area.size[1],
                            area.origin[0],
                            area.origin[1],
                            scene.describe(),
                            plates.of.len(),
                            packed.bands.len(),
                            packed.words.len() / 256,
                            look.took.as_secs_f64() * 1e3,
                            made.as_secs_f64() * 1e3,
                            (laid - made).as_secs_f64() * 1e3,
                            if same.is_some() { "; as it was" } else { "" },
                        );
                    }
                    if let Some((same, _)) = same {
                        return Ok((same.clone(), bounds, number));
                    }
                    match c.painter.ready(&gpu, &scene, packed, list) {
                        Ok(ready) => {
                            break Laid {
                                ready,
                                area,
                                bounds,
                                reads: from,
                            };
                        }
                        // (What all samples need at once is too much: each is
                        // laid out alone. And what one does: large soft shapes are
                        // drawn coarser, which hardly shows.)
                        Err(RenderError::TooMuchAtOnce(..)) if one && !apart => apart = true,
                        Err(RenderError::TooMuchAtOnce(..)) if apart && coarse < COARSE => coarse += 1,
                        Err(RenderError::TooMuchAtOnce(_, needs, most)) => {
                            return Err(RenderError::TooMuchAtOnce(plan.nodes[node].id.clone(), needs, most));
                        }
                        Err(e) => return Err(e),
                    }
                };
                if one {
                    let laid = (!apart).then(|| laid.clone());
                    c.ready.1.insert(
                        gi,
                        Ready {
                            plates: plates.clone(),
                            laid,
                        },
                    );
                }
                laid
            }
        };
        let (out, area) = match onto {
            Onto::Frame(t) => (t, laid.area),
            Onto::Own(held) => {
                let desc = TextureDesc {
                    width: laid.area.size[0],
                    height: laid.area.size[1],
                    format: PixelFormat::Rgba16Float,
                    cpu_readable: false,
                };
                let tex = match held.map(|(p, _)| p) {
                    Some(p) if p.tex.desc() == desc => p.tex,
                    held => {
                        // (One a later phase may still read lasts the frame.)
                        match (held, self.mb_frame.as_ref().is_some_and(|f| f.crosses[gi])) {
                            (Some(p), true) => self.mb_release.push(p.tex),
                            (Some(p), false) => self.pool.give_back(p.tex),
                            (None, _) => {}
                        }
                        self.pool.lease(&self.device, desc)?
                    }
                };
                (tex, laid.area)
            }
        };
        let c = &mut self.canvases;
        let head = header(doc, self.frame_t, self.view);
        let nothing = Placed {
            tex: self.placeholder.clone(),
            origin: [0.0, 0.0],
            scale: self.view.px,
        };
        let read = |r: &Option<(usize, usize)>| match r {
            Some((k, _)) if *k >= inputs.len() => plates.at[k - inputs.len()].0.clone(),
            Some((k, s)) => own.get(k).map_or(&inputs[*k], |all| &all[*s]).clone(),
            None => nothing.clone(),
        };
        let inputs: Vec<Placed> = laid.reads.iter().map(read).collect();
        if goes == 1 {
            c.painter
                .draw(&gpu, &laid.ready, head, (sample, samples), &inputs, &out, list)?;
        } else {
            let desc = |format| TextureDesc {
                format,
                cpu_readable: false,
                ..out.desc()
            };
            // The sum so far, and how much it counts.
            let mut sum: Option<(Texture, f32)> = None;
            let mut spare = Vec::new();
            for first in (0..samples).step_by(each) {
                let n = each.min(samples - first);
                let some = match spare
                    .iter()
                    .position(|t: &Texture| t.desc().format == PixelFormat::Rgba16Float)
                {
                    Some(k) => spare.swap_remove(k),
                    None => self.pool.lease(&self.device, desc(PixelFormat::Rgba16Float))?,
                };
                c.painter
                    .draw(&gpu, &laid.ready, head, (first, n), &inputs, &some, list)?;
                let Some((far, counts)) = sum.take() else {
                    sum = Some((some, n as f32));
                    continue;
                };
                let last = first + n == samples;
                let to = match last {
                    true => out.clone(),
                    false => match spare.iter().position(|t| t.desc().format == PixelFormat::Rgba32Float) {
                        Some(k) => spare.swap_remove(k),
                        None => self.pool.lease(&self.device, desc(PixelFormat::Rgba32Float))?,
                    },
                };
                let by = if last { samples as f32 } else { 1.0 };
                c.painter
                    .mean(&gpu, (&far, counts), (&some, n as f32), (&to, by), list)?;
                spare.extend([far, some]);
                if !last {
                    sum = Some((to, 1.0));
                }
            }
            for t in spare {
                self.pool.give_back(t);
            }
        }
        // (What is drawn a sample at a time reads them again.)
        if !one {
            for (p, _) in &plates.at {
                self.pool.give_back(p.tex.clone());
            }
        }
        let placed = Placed {
            tex: out,
            origin: area.origin.map(|v| v as f32 * self.view.px),
            scale: self.view.px,
        };
        Ok((placed, laid.bounds, number))
    }

    /// Draws the layers of canvas group `gi` that are drawn once for all samples
    /// of `run`, for what is read in `area` of it.
    #[allow(clippy::too_many_arguments)]
    fn encode_plates(
        &mut self,
        plan: &Plan,
        gi: usize,
        look: &Look,
        (inputs, own): (&[Placed], &HashMap<usize, Vec<Placed>>),
        content: &[ops::Rect],
        area: Area,
        doc: &Document,
        run: Run,
        list: &mut CommandList,
    ) -> Result<Plates, RenderError> {
        /// Their sides are so many texels, times some number: few sizes.
        const STEP: f64 = 64.0;
        /// A texture's side, at most.
        const SIDE: f64 = 16384.0;
        let group = &plan.groups[gi];
        let (times, one) = match run {
            Run::All(t) => (t, false),
            Run::One(t, _) => (t, true),
        };
        let mut out = Plates::default();
        if times.len() < 2 || self.mb_full {
            return Ok(out);
        }
        // (What is drawn at every sample is another picture at each.)
        let sampled = |s: usize| one && self.mb_frame.as_ref().is_none_or(|f| f.turn[s] == f.turn[gi]);
        let goes = |k: usize| match group.textures[k] {
            _ if own.contains_key(&k) => Motion::Own,
            TexSource::Group(s) if sampled(s) => Motion::Own,
            _ => look.carried(k).map_or(Motion::Still, |c| Motion::As(c.goes, 0.0)),
        };
        let px = self.view.px as f64;
        let c = &mut self.canvases;
        let gpu = painter::Gpu {
            device: &self.device,
            kernels: &self.kernels,
            placeholder: &self.placeholder,
            frame: self.frame_no,
            turn: 0,
            apart: self.pool.apart,
            copies: COPIES,
        };
        let always = c.plates_always;
        let head = header(doc, self.frame_t, self.view);
        for p in look.plates(&goes, area.rect(), times.len(), always)? {
            let want = match &p.goes {
                Some(g) => past(look.was(g, times, area.rect())),
                None => area.rect(),
            };
            let [x0, y0, x1, y1] = intersect(want, past(p.bounds));
            let [x0, y0] = [x0, y0].map(|v| (v / STEP).floor() * STEP);
            let [w, h] = [x1 - x0, y1 - y0].map(|v| (v / STEP).ceil() * STEP);
            if !(w > 0.0 && h > 0.0 && w <= SIDE && h <= SIDE) {
                continue;
            }
            let all = Area {
                origin: [x0 as i64, y0 as i64],
                size: [w as u32, h as u32],
            };
            let now = [look.time()];
            let of = Of::One(&p);
            let Reads { pictures, copies, from } = Reads::of(
                look,
                of,
                &Plates::default(),
                group,
                (inputs, own),
                content,
                all,
                px,
                &now,
                &[],
            );
            let scene = look.scene(of, &now, None, &pictures, copies, all, 0)?;
            let on = scene.room(all);
            let packed = scene.pack(on, 1, &c.painter.fits(&gpu), !c.painter.plain);
            let ready = match c.painter.ready(&gpu, &scene, packed, list) {
                Err(RenderError::TooMuchAtOnce(..)) => {
                    // (Then all of it is drawn at each sample after all.)
                    for (p, _) in out.at.drain(..) {
                        self.pool.give_back(p.tex);
                    }
                    return Ok(Plates::default());
                }
                r => r?,
            };
            let tex = self.pool.lease(
                &self.device,
                TextureDesc {
                    width: on.size[0],
                    height: on.size[1],
                    format: PixelFormat::Rgba16Float,
                    cpu_readable: false,
                },
            )?;
            let read = |r: &Option<(usize, usize)>| match r {
                Some((k, _)) => inputs[*k].clone(),
                None => Placed {
                    tex: self.placeholder.clone(),
                    origin: [0.0, 0.0],
                    scale: self.view.px,
                },
            };
            let reads: Vec<Placed> = from.iter().map(read).collect();
            c.painter.draw(&gpu, &ready, head, (0, 1), &reads, &tex, list)?;
            let bounds = intersect(scene.bounds(), on.rect()).map(|v| v * px);
            let placed = Placed {
                tex,
                origin: on.origin.map(|v| v as f32 * self.view.px),
                scale: self.view.px,
            };
            if one {
                // (Until the frame is done.)
                self.mb_release.push(placed.tex.clone());
            }
            out.at.push((placed, bounds));
            out.of.push(p);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Many shapes that go, over their shadow; that grows without end past half a
    /// second.
    fn two() -> (Flat, Plan, Vec<Arc<Canvas>>) {
        let mut nodes = json!({"none": {"op": "solid", "params": {"color": "#00000000"}}});
        let mut below = "none".to_string();
        for i in 0..WORTH + 10 {
            let place = json!({"expr": [format!("{} + 40 * t", i % 40 * 7), format!("{} - 9 * t", i / 40 * 9)]});
            let params = json!({"d": format!("M{} 0h9v{}q-9 4 -9 -9z", i % 3, 5 + i % 7), "position": place});
            nodes[format!("s{i}")] = json!({"op": "path", "params": params});
            nodes[format!("o{i}")] = json!({"op": "over", "inputs": {"fg": format!("s{i}"), "bg": below}});
            below = format!("o{i}");
        }
        let grows = json!({"expr": ["1 + max(0, t - 0.5) * 1e12", "0.5"]});
        nodes["lying"] = json!({"op": "transform", "inputs": {"source": below}, "params": {"scale": grows}});
        nodes["shade"] = json!({"op": "blur", "inputs": {"source": "lying"}, "params": {"radius": 3}});
        nodes["all"] = json!({"op": "over", "inputs": {"fg": below, "bg": "shade"}});
        let doc = json!({"version": 1, "output": "all", "nodes": nodes,
            "format": {"width": 320, "height": 180, "fps": 30, "duration": 1, "motion_blur": {"samples": 4, "shutter": 0.5}}});
        let mut flat = Document::from_json(&doc.to_string()).unwrap().flatten().unwrap();
        let canvases = take(&mut flat, &mut geom::Fonts::new(), std::path::Path::new("."));
        let plan = plan::compile(&flat.doc, Some(&flat.chains)).unwrap();
        (flat, plan, canvases)
    }

    /// What large canvases show is found for all of them when the first is asked for,
    /// the same as for each alone; what is wrong with one is said of that one only;
    /// and one that nobody asked for isn't looked at any more in the next frame.
    #[test]
    fn large_canvases_are_looked_at_side_by_side() {
        let (flat, plan, list) = two();
        let doc = &flat.doc;
        let all: Vec<usize> = (0..plan.nodes.len())
            .filter(|i| number(&plan, doc, *i).is_some())
            .collect();
        let [shade, shapes] = all[..] else { panic!("{all:?}") };
        let canvases = || Canvases {
            list: list.clone(),
            ..Default::default()
        };
        let mut going = canvases();
        // (When, whether the shadow is known once the shapes are asked for, and
        // whether it is asked for.)
        let frames = [
            (0.1, false, true),
            (0.13, true, true),
            (0.4, true, true),
            (0.6, false, true),
            (0.2, false, true),
            (0.23, true, false),
            (0.26, false, false),
            (0.3, false, true),
        ];
        for (t, ahead, asked) in frames {
            let begin = |c: &mut Canvases| c.begin(doc, View::native(doc), (t, 0.01), false);
            begin(&mut going);
            for i in if asked { vec![shapes, shade] } else { vec![shapes] } {
                let look = going.look(&plan, doc, i);
                let mut alone = canvases();
                begin(&mut alone);
                match (look, alone.look(&plan, doc, i)) {
                    (Ok(a), Ok(b)) => assert!(a.is_as(&b) && a.work() >= WORTH, "{i} at {t}"),
                    (Err(a), Err(b)) => assert!(a.to_string() == b.to_string() && (i, t) == (shade, 0.6)),
                    (a, b) => panic!("{i} at {t}: {:?}, {:?}", a.err(), b.err()),
                }
                assert_eq!(going.ahead.contains_key(&shade), ahead && i == shapes, "{i} at {t}");
            }
        }
    }
}
