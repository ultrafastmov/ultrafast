//! A look at a film before it is rendered: a frame of every shot, one shot
//! from its start to its end, a movement frame by frame, or what looks
//! different than at the last look, with the frames as they were beside
//! them; and what is wrong with the document, in one go.
//!
//! The frames are the ones the export makes, motion blur and all, at a size
//! that fits a sheet. They are kept in an album, so a frame that would come
//! out as it did the last time isn't drawn again, and there is something to
//! compare a change with.

use crate::resume::Keys;
use crate::scenes::{Scene, scenes};
use crate::{export, label, output, turns};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ultrafast_gpu::{PixelFormat, Texture, TextureDesc};
use ultrafast_graph::Document;
use ultrafast_render::{Mode, Renderer};

/// The most a sheet is across or down, in px, and how many frames it holds:
/// as large as images are seen without being made smaller.
const SIDE: u32 = 1920;
const CELLS: usize = 28;
/// Between frames on a sheet.
const GAP: u32 = 6;

/// Frames on sheets of many are drawn this long.
const SMALL: u32 = 960;

/// Sheets of one look.
const SHEETS: usize = 10;

/// What to look at.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ask {
    /// These shots (none: the film).
    pub shots: Vec<String>,
    /// These moments, in seconds (from the start of a shot that is named).
    pub at: Vec<f64>,
    /// Frames in a row.
    pub motion: Option<Motion>,
    /// What looks different than at the last look.
    pub changed: bool,
    /// How many frames, of the film or of each shot.
    pub count: Option<usize>,
    /// The size to draw them at.
    pub size: Option<(u32, u32)>,
    /// Only this part of them, close up: x, y, width and height in the
    /// document's px.
    pub part: Option<[f64; 4]>,
}

/// From when, and for how long, in seconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Motion {
    pub from: Option<f64>,
    pub span: Option<f64>,
}

impl std::str::FromStr for Motion {
    type Err = String;
    /// `3.2`, or `3.2,0.5`.
    fn from_str(s: &str) -> Result<Self, String> {
        let number = |v: &str| v.trim().parse::<f64>().map_err(|_| format!("bad time `{v}`"));
        let (from, span) = match s.split_once(',') {
            Some((a, b)) => (a, Some(number(b)?)),
            None => (s, None),
        };
        Ok(Motion {
            from: Some(number(from)?),
            span,
        })
    }
}

/// What a look shows and says.
pub struct Look {
    pub sheets: Vec<Picture>,
    pub said: Vec<String>,
}

/// An opaque picture: red, green and blue, a byte each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
}

/// Looks at `doc`. `folder` is its album's (None: nothing is kept).
pub fn look(r: &mut Renderer, doc: &Document, ask: &Ask, folder: Option<&Path>) -> Result<Look, String> {
    let (size, mode) = (r.output_size(), r.mode());
    r.set_mode(Mode::Exact);
    let seen = Eyes::open(r, doc, ask, folder).and_then(|mut eyes| eyes.look(ask));
    r.set_mode(mode);
    r.set_output_size(size);
    seen
}

/// Where the album of the document at `path` is.
pub fn album_of(path: &Path) -> Option<PathBuf> {
    let path = std::fs::canonicalize(path).ok()?;
    let name = blake3::hash(path.to_string_lossy().as_bytes()).to_hex();
    Some(crate::cache_dir("looks")?.join(&name[..16]))
}

/// A frame to look at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Moment {
    /// Which shot it is of, if it is in one.
    shot: Option<usize>,
    /// The film's frame.
    frame: u64,
}

/// A frame that was drawn, and how it was before, if it was another.
struct Frame {
    moment: Moment,
    now: Picture,
    before: Option<Picture>,
}

/// A picture on a sheet: its labels, and where they start (px from its
/// left).
struct Cell {
    picture: Picture,
    labels: Vec<(u32, String)>,
}

impl Cell {
    fn new(picture: Picture, label: String) -> Cell {
        Cell {
            picture,
            labels: vec![(0, label)],
        }
    }
}

struct Eyes<'a> {
    r: &'a mut Renderer,
    /// The film as the export renders it.
    film: std::borrow::Cow<'a, Document>,
    keys: Keys<'a>,
    /// Its shots, in order; one without a name when it is all one.
    shots: Vec<Scene>,
    size: (u32, u32),
    album: Album,
    /// What frames of a size are read back from.
    texture: Option<((u32, u32), Texture)>,
    drawn: usize,
    kept: usize,
    /// What is wrong with the document.
    wrong: BTreeSet<Wrong>,
}

/// Something wrong: errors come first.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct Wrong {
    warning: bool,
    text: String,
    /// Found by drawing a frame (which isn't drawn again every time).
    #[serde(default)]
    drawn: bool,
}

impl Wrong {
    fn new(severity: &str, node: &str, message: &str) -> Wrong {
        let node = match node {
            "" => String::new(),
            n => format!(" node `{n}`:"),
        };
        Wrong {
            warning: severity != "error",
            text: format!("{severity}{node} {message}"),
            drawn: false,
        }
    }
}

impl<'a> Eyes<'a> {
    fn open(r: &'a mut Renderer, doc: &'a Document, ask: &Ask, folder: Option<&Path>) -> Result<Eyes<'a>, String> {
        let base = r.base_dir().to_path_buf();
        let mut wrong: BTreeSet<Wrong> = ultrafast_render::schema::check(doc)
            .into_iter()
            .filter(|i| i.severity != "info")
            .map(|i| Wrong::new(i.severity, &i.node, &i.message))
            .collect();
        // What should touch and doesn't, and what is stretched, as `uf check` says it
        // (worked out without drawing).
        let found = r.look_through(doc);
        wrong.extend(
            found
                .misses
                .iter()
                .map(|p| Wrong::new(p.severity(), &p.node, &p.message)),
        );
        let stretched = found.stretched.iter();
        wrong.extend(stretched.map(|(node, message)| Wrong::new("warning", node, message)));
        let mut shots = scenes(doc);
        if shots.is_empty() {
            shots.push(Scene {
                name: String::new(),
                first: 0,
                end: doc.format.frame_count().max(1),
            });
        }
        // (What a frame shows doesn't depend on the size it is looked at in.)
        let target = output::Target::of(&doc.format);
        let film = match export::tuned(doc, &target) {
            Some(d) => std::borrow::Cow::Owned(d),
            None => std::borrow::Cow::Borrowed(doc),
        };
        let size = ask.size.unwrap_or_else(|| {
            let n = match ask.motion {
                Some(_) => 1,
                None => cells(ask, &shots),
            };
            let (w, h) = (doc.format.width, doc.format.height);
            match ask.part {
                Some(part) => close_up(n, w, h, part),
                None => drawn_at(n, w, h),
            }
        });
        r.clear_diagnostics();
        let keys = Keys::new(export::by_shot(doc, &base), &base, &target, &r.device().name());
        Ok(Eyes {
            film,
            keys,
            shots,
            size,
            album: Album::open(folder),
            texture: None,
            drawn: 0,
            kept: 0,
            wrong,
            r,
        })
    }

    fn look(&mut self, ask: &Ask) -> Result<Look, String> {
        let seen = match (&ask.motion, ask.changed) {
            (Some(m), _) => self.movement(ask, m),
            (None, true) if !self.album.shots.is_empty() => self.changes(),
            _ => self.frames(ask),
        };
        // What drawing it found.
        for d in self.r.diagnostics() {
            self.wrong.insert(Wrong {
                drawn: true,
                ..Wrong::new(d.severity(), &d.node, &d.message)
            });
        }
        let wrong = said_wrong(&self.wrong, &self.album.wrong);
        let (sheets, mut more) = seen.map_err(|e| match wrong.is_empty() {
            true => e.clone(),
            false => format!("{e}\n{}", wrong.join("\n")),
        })?;
        self.album.wrong.retain(|w| w.drawn);
        self.album.wrong.append(&mut self.wrong);
        self.album.save();
        let mut said = vec![self.film_line()];
        said.extend(wrong);
        said.append(&mut more);
        Ok(Look { sheets, said })
    }

    /// `47 shots, 8:52, 1920x1080 at 60 fps`.
    fn film_line(&self) -> String {
        let f = self.film.format;
        let shots = match self.shots.len() {
            1 => String::new(),
            n => format!("{n} shots, "),
        };
        let fps = (f.fps * 1000.0).round() / 1000.0;
        format!("{shots}{}, {}x{} at {fps} fps", clock(f.duration), f.width, f.height)
    }

    fn fps(&self) -> f64 {
        self.film.format.fps
    }

    /// The shots asked for.
    fn named(&self, names: &[String]) -> Result<Vec<usize>, String> {
        let find = |n: &String| {
            self.shots.iter().position(|s| s.name == *n).ok_or_else(|| {
                let names: Vec<&str> = self.shots.iter().map(|s| s.name.as_str()).collect();
                match names.as_slice() {
                    [""] => format!("no shot `{n}`: the film is all one (give moments with --at)"),
                    _ => format!("no shot `{n}` (the shots: {})", names.join(", ")),
                }
            })
        };
        names.iter().map(find).collect()
    }

    /// The moment `t` seconds into the film.
    fn moment_at(&self, t: f64) -> Moment {
        let last = self.film.format.frame_count().saturating_sub(1);
        let frame = ((t * self.fps()).round().max(0.0) as u64).min(last);
        Moment {
            shot: self.shot_at(frame),
            frame,
        }
    }

    fn shot_at(&self, frame: u64) -> Option<usize> {
        self.shots.iter().position(|s| (s.first..s.end).contains(&frame))
    }

    /// Its shot's name, and which of the shot's frames it is (of the film's,
    /// outside of shots).
    fn place(&self, m: Moment) -> (&str, u64) {
        match m.shot.map(|i| &self.shots[i]) {
            Some(s) if !s.name.is_empty() => (&s.name, m.frame - s.first),
            _ => ("", m.frame),
        }
    }

    /// The frames asked for: of shots, at moments, or a few of the film.
    fn moments(&self, ask: &Ask) -> Result<Vec<Moment>, String> {
        let named = self.named(&ask.shots)?;
        if named.is_empty() {
            if !ask.at.is_empty() {
                return Ok(ask.at.iter().map(|t| self.moment_at(*t)).collect());
            }
            let count = ask.count.unwrap_or(12).max(1) as u64;
            if self.shots.len() > 1 && ask.count.is_none() {
                let of = |(shot, s): (usize, &Scene)| Moment {
                    shot: Some(shot),
                    frame: s.middle(),
                };
                return Ok(self.shots.iter().enumerate().map(of).collect());
            }
            // (A part of a film has shots in a part of its time.)
            let first = self.shots.first().map_or(0, |s| s.first);
            let total = self.shots.last().map_or(1, |s| s.end) - first;
            let frames: BTreeSet<u64> = (0..count).map(|i| first + total * (2 * i + 1) / (2 * count)).collect();
            return Ok(frames
                .into_iter()
                .map(|frame| Moment {
                    shot: self.shot_at(frame),
                    frame,
                })
                .collect());
        }
        let mut out = Vec::new();
        for shot in &named {
            let (shot, s) = (*shot, &self.shots[*shot]);
            if ask.at.is_empty() {
                let count = ask.count.unwrap_or(if named.len() == 1 { 6 } else { 3 }).max(1) as u64;
                let frames = spread(s.first, s.end - 1, count);
                out.extend(frames.into_iter().map(|frame| Moment {
                    shot: Some(shot),
                    frame,
                }));
            }
            for t in &ask.at {
                let frame = s.first + (t * self.fps()).round().max(0.0) as u64;
                out.push(Moment {
                    shot: Some(shot),
                    frame: frame.min(s.end - 1),
                });
            }
        }
        Ok(out)
    }

    /// What a frame is called on a sheet: its shot and when in it, or when in
    /// the film.
    fn label(&self, m: Moment) -> String {
        match self.place(m) {
            ("", frame) => format!("{:.2}s", frame as f64 / self.fps()),
            (shot, frame) => format!("{shot} +{:.2}", frame as f64 / self.fps()),
        }
    }

    /// Frames as they are now.
    fn frames(&mut self, ask: &Ask) -> Result<(Vec<Picture>, Vec<String>), String> {
        let mut said = Vec::new();
        if ask.changed {
            said.push("Nothing to compare with yet: this is the first look.".to_string());
        }
        let mut moments = self.moments(ask)?;
        let most = SHEETS * CELLS;
        if moments.len() > most {
            said.push(format!("The first {most} of {} frames.", moments.len()));
            moments.truncate(most);
        }
        let mut cells = Vec::new();
        for m in &moments {
            let f = self.frame(*m, self.size, false)?;
            cells.push(Cell::new(self.part(f.now, ask), self.label(*m)));
        }
        self.looked_at(moments.iter().filter_map(|m| m.shot));
        said.push(self.counted(cells.len()));
        Ok((sheets(&cells, CELLS), said))
    }

    /// The part of a picture that was asked for.
    fn part(&self, p: Picture, ask: &Ask) -> Picture {
        let Some([x, y, w, h]) = ask.part else { return p };
        let f = self.film.format;
        let (kx, ky) = (p.w as f64 / f.width as f64, p.h as f64 / f.height as f64);
        let px = |v: f64, k: f64, most: u32| ((v * k).round().max(0.0) as u32).min(most);
        let (x0, y0) = (px(x, kx, p.w - 1), px(y, ky, p.h - 1));
        p.cut([x0, y0, px(x + w, kx, p.w).max(x0 + 1), px(y + h, ky, p.h).max(y0 + 1)])
    }

    /// `12 frames (9 drawn, 3 as at the last look)`.
    fn counted(&self, shown: usize) -> String {
        match self.kept {
            0 => frames(shown),
            kept => format!("{} ({} drawn, {kept} as at the last look)", frames(shown), self.drawn),
        }
    }

    /// The frame at `m` in this size, drawn unless it would come out as it
    /// did the last time. `row`: one of many in a row.
    fn frame(&mut self, m: Moment, size: (u32, u32), row: bool) -> Result<Frame, String> {
        let (shot, at) = self.place(m);
        let place = Place {
            shot: shot.to_string(),
            at,
            size,
        };
        let t = self.film.format.time_of(m.frame);
        let key = self.keys.part(t, t);
        let seen = self.album.seen(&place).cloned();
        if let Some(seen) = seen.as_ref().filter(|s| s.key == key)
            && let Some(now) = self.album.picture(&seen.file)
        {
            self.kept += 1;
            return Ok(Frame {
                moment: m,
                now,
                before: None,
            });
        }
        let before = seen.and_then(|s| self.album.picture(&s.file));
        let now = self.draw(t, size)?;
        self.drawn += 1;
        self.album.add(place, key, &now, row);
        Ok(Frame { moment: m, now, before })
    }

    /// Draws the film at `t`, opaque, as a film without alpha shows it.
    fn draw(&mut self, t: f64, size: (u32, u32)) -> Result<Picture, String> {
        self.r.set_output_size(Some(size));
        let (w, h) = self.r.frame_size(&self.film);
        let texture = match &self.texture {
            Some((of, t)) if *of == size => t.clone(),
            _ => {
                let desc = TextureDesc {
                    width: w,
                    height: h,
                    format: PixelFormat::Rgba8Unorm,
                    cpu_readable: true,
                };
                let t = self.r.device().create_texture(desc).map_err(|e| e.to_string())?;
                self.texture.insert((size, t)).1.clone()
            }
        };
        let mut turn = None;
        let (frame, _) = self
            .r
            .submit_frame_with(&self.film, t, |o| {
                let mut p = o.header.to_vec();
                p.extend(o.origin);
                p.push(1.0);
                let kernel = o.kernels.utility("k_encode_srgb8");
                o.list.dispatch(&kernel, &texture, &[o.texture], &p);
                // (Exports wait for what the GPU does, not for what came
                // before.)
                turn = Some(turns::take());
            })
            .map_err(|e| e.to_string())?;
        frame.wait().map_err(|e| e.to_string())?;
        let px = self.r.device().readback(&texture).map_err(|e| e.to_string())?;
        drop(turn);
        let rgb = px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        Ok(Picture { w, h, rgb })
    }

    /// The keys of all the frames of `shots`, worked out side by side.
    fn shot_keys(&self, shots: &[usize]) -> Vec<String> {
        let (keys, all, format) = (&self.keys, &self.shots, self.film.format);
        let key = move |shot: usize| {
            let s = &all[shot];
            keys.part(format.time_of(s.first), format.time_of(s.end.max(s.first + 1) - 1))
        };
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let mut out = vec![String::new(); shots.len()];
        let each = shots.len().div_ceil(workers).max(1);
        std::thread::scope(|scope| {
            for (shots, out) in shots.chunks(each).zip(out.chunks_mut(each)) {
                scope.spawn(move || {
                    for (shot, out) in shots.iter().zip(out) {
                        *out = key(*shot);
                    }
                });
            }
        });
        out
    }

    /// These shots have been looked at as they are now.
    fn looked_at(&mut self, shots: impl Iterator<Item = usize>) {
        let shots: Vec<usize> = shots.collect::<BTreeSet<_>>().into_iter().collect();
        for (shot, key) in shots.iter().zip(self.shot_keys(&shots)) {
            let name = self.shots[*shot].name.clone();
            self.album.looked_at(name, key);
        }
    }

    /// The shots that look different than at the last look, and how they
    /// looked then.
    fn changes(&mut self) -> Result<(Vec<Picture>, Vec<String>), String> {
        // Those looked at before that other things make up now.
        let known: Vec<usize> = (0..self.shots.len())
            .filter(|i| self.album.shots.contains_key(&self.shots[*i].name))
            .collect();
        let keys = self.shot_keys(&known);
        let touched: Vec<(usize, String)> = known
            .iter()
            .copied()
            .zip(keys)
            .filter(|(i, key)| self.album.shots[&self.shots[*i].name].key != *key)
            .collect();
        let mut different = Vec::new();
        let (mut same, mut alone) = (Vec::new(), Vec::new());
        for (shot, key) in &touched {
            let s = self.shots[*shot].clone();
            let mut frames = Vec::new();
            for (at, size) in self.album.moments(&s.name) {
                let frame = s.first + at;
                if frame < s.end {
                    let shot = Some(*shot);
                    frames.push(self.frame(Moment { shot, frame }, size, false)?);
                }
            }
            let compared = !frames.is_empty();
            let mut found: Vec<(Frame, Difference)> = Vec::new();
            for f in frames {
                if let Some(before) = &f.before
                    && let Some(d) = difference(before, &f.now)
                {
                    found.push((f, d));
                }
            }
            match found.is_empty() {
                true if compared => same.push(*shot),
                true => alone.push(*shot),
                false => {
                    // The moments that changed most, in order.
                    found.sort_by(|a, b| b.1.share.total_cmp(&a.1.share));
                    found.truncate(4);
                    found.sort_by_key(|(f, _)| f.moment.frame);
                    different.push((*shot, found));
                }
            }
            self.album.looked_at(s.name, key.clone());
        }
        let name = |i: &usize| match self.shots[*i].name.as_str() {
            "" => "the film".to_string(),
            n => n.to_string(),
        };
        let mut said = Vec::new();
        for (shot, found) in &different {
            let most = found.iter().max_by(|a, b| a.1.share.total_cmp(&b.1.share));
            if let Some((f, d)) = most {
                let [x0, y0, x1, y1] = self.in_document(d.place, &f.now);
                said.push(format!(
                    "{} looks different: {:.0}% of the frame at {}, between ({x0:.0}, {y0:.0}) and ({x1:.0}, {y1:.0})",
                    name(shot),
                    (d.share * 100.0).max(1.0),
                    self.label(f.moment)
                ));
            }
        }
        if !same.is_empty() {
            let names: Vec<String> = same.iter().map(name).collect();
            said.push(format!(
                "Changed, but as they were at the moments looked at: {}",
                some(&names)
            ));
        }
        if !alone.is_empty() {
            let names: Vec<String> = alone.iter().map(name).collect();
            said.push(format!("Changed, with no frame to compare: {}", some(&names)));
        }
        let there: HashSet<&str> = self.shots.iter().map(|s| s.name.as_str()).collect();
        let gone: Vec<String> = self
            .album
            .shots
            .keys()
            .filter(|n| !n.is_empty() && !there.contains(n.as_str()))
            .cloned()
            .collect();
        if !gone.is_empty() {
            said.push(format!("Gone: {}", some(&gone)));
            self.album.forget(gone);
        }
        let new: Vec<String> = self
            .shots
            .iter()
            .map(|s| s.name.clone())
            .filter(|n| !self.album.shots.contains_key(n))
            .collect();
        if !new.is_empty() {
            said.push(format!("Not looked at yet: {}", some(&new)));
        }
        if touched.is_empty() {
            said.push("Nothing has changed since the last look.".into());
        }
        let mut pairs = Vec::new();
        for (f, d) in different.into_iter().flat_map(|(_, found)| found) {
            let label = self.label(f.moment);
            if let Some(before) = f.before {
                pairs.push(pair(&before, &f.now, &d, &label));
            }
        }
        if self.drawn > 0 {
            said.push(format!("{} drawn to compare", frames(self.drawn)));
        }
        Ok((sheets(&pairs, CELLS / 2), said))
    }

    /// A place in a picture of a frame, in the document's px.
    fn in_document(&self, [x0, y0, x1, y1]: [u32; 4], p: &Picture) -> [f64; 4] {
        let f = self.film.format;
        let (kx, ky) = (f.width as f64 / p.w as f64, f.height as f64 / p.h as f64);
        [x0 as f64 * kx, y0 as f64 * ky, x1 as f64 * kx, y1 as f64 * ky]
    }

    /// Frames in a row, cut to what moves.
    fn movement(&mut self, ask: &Ask, m: &Motion) -> Result<(Vec<Picture>, Vec<String>), String> {
        let named = self.named(&ask.shots)?;
        let (first, last) = match named.as_slice() {
            [] => (0, self.film.format.frame_count().max(1) - 1),
            [i] => (self.shots[*i].first, self.shots[*i].end - 1),
            _ => return Err("frames in a row are of one shot".into()),
        };
        if named.is_empty() && m.from.is_none() {
            return Err("from when? (--motion T[,SECONDS], or name a shot)".into());
        }
        let frames = |s: f64| (s * self.fps()).round().max(0.0) as u64;
        let from = (first + m.from.map_or(0, frames)).min(last);
        let span = match (m.span, m.from) {
            (Some(s), _) => frames(s),
            (None, Some(_)) => frames(1.0),
            (None, None) => last - first,
        };
        let to = (from + span).min(last);
        let row = spread(from, to, ask.count.unwrap_or(12).clamp(2, CELLS) as u64);
        let mut shown = Vec::new();
        for frame in row {
            let m = Moment {
                shot: self.shot_at(frame),
                frame,
            };
            shown.push(self.frame(m, self.size, true)?);
        }
        self.looked_at(named.into_iter());
        let pictures: Vec<&Picture> = shown.iter().map(|f| &f.now).collect();
        let steps: Vec<Option<Difference>> = pictures.windows(2).map(|w| moved(w[0], w[1])).collect();
        let mut said = vec![self.counted(shown.len())];
        // Where it moves, with some room around it.
        let full = [0, 0, u32::MAX, u32::MAX];
        let area = steps.iter().flatten().map(|d| d.place).reduce(union);
        let cut = area.map(|a| grow(a, self.size)).filter(|a| {
            let part = (a[2] - a[0]) as f64 * (a[3] - a[1]) as f64;
            part < 0.55 * self.size.0 as f64 * self.size.1 as f64
        });
        let cut = cut.filter(|_| ask.part.is_none());
        if let (Some(cut), Some(f)) = (cut, shown.first()) {
            let [x0, y0, x1, y1] = self.in_document(cut, &f.now);
            said.push(format!(
                "Cut to where it moves: ({x0:.0}, {y0:.0}) to ({x1:.0}, {y1:.0})."
            ));
        }
        said.extend(self.said_movement(&shown, &steps));
        let cells: Vec<Cell> = shown
            .into_iter()
            .map(|f| {
                let picture = self.part(f.now, ask).cut(cut.unwrap_or(full));
                Cell::new(picture, self.label(f.moment))
            })
            .collect();
        Ok((sheets(&cells, CELLS), said))
    }

    /// When it moves most, and when nothing does.
    fn said_movement(&self, shown: &[Frame], steps: &[Option<Difference>]) -> Vec<String> {
        let mut said = Vec::new();
        let when = |i: usize| self.label(shown[i].moment);
        let most = steps
            .iter()
            .enumerate()
            .filter_map(|(i, d)| Some((i, d.as_ref()?.amount)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match most {
            Some((i, _)) if steps.len() > 1 => {
                said.push(format!("Moves most between {} and {}.", when(i), when(i + 1)));
            }
            Some(_) => {}
            None => said.push("Nothing moves.".into()),
        }
        let mut i = 0;
        while i < steps.len() && most.is_some() {
            let still = steps[i..].iter().take_while(|d| d.is_none()).count();
            if still >= 2 {
                said.push(format!("Nothing moves between {} and {}.", when(i), when(i + still)));
            }
            i += still.max(1);
        }
        said
    }
}

/// How many frames a look shows on its fullest sheet.
fn cells(ask: &Ask, shots: &[Scene]) -> usize {
    let named = ask.shots.len();
    let n = match (named, ask.at.len()) {
        (0, 0) if shots.len() > 1 && ask.count.is_none() => shots.len(),
        (0, 0) => ask.count.unwrap_or(12),
        (0, at) => at,
        (n, 0) => n * ask.count.unwrap_or(if n == 1 { 6 } else { 3 }),
        (n, at) => n * at,
    };
    n.clamp(1, CELLS)
}

/// The size to draw frames of a `w` by `h` film at for a sheet of `n`.
fn drawn_at(n: usize, w: u32, h: u32) -> (u32, u32) {
    let (fw, fh) = within(w, h, SIDE);
    let (_, cw, ch) = layout(n, fw, fh);
    match cw.max(ch) > SMALL {
        true => (fw, fh),
        false => within(w, h, SMALL),
    }
}

/// The size to draw frames at for a sheet of `n` of them, `part` of each
/// close up.
fn close_up(n: usize, w: u32, h: u32, part: [f64; 4]) -> (u32, u32) {
    /// Frames drawn no longer than that.
    const MOST: u32 = 3840;
    let long = part[2].max(part[3]).clamp(1.0, w.max(h) as f64);
    let want = if n <= 4 { 1280.0 } else { 640.0 };
    let k = (want / long).max(0.25);
    let side = ((w.max(h) as f64 * k) as u32).clamp(SMALL.min(w.max(h)), MOST);
    let k = side as f64 / w.max(h) as f64;
    let scaled = |v: u32| ((v as f64 * k).round() as u32).max(1);
    (scaled(w), scaled(h))
}

/// `w` by `h`, no longer than `side`.
fn within(w: u32, h: u32, side: u32) -> (u32, u32) {
    let k = (side as f64 / w.max(h) as f64).min(1.0);
    let scaled = |v: u32| ((v as f64 * k).round() as u32).max(1);
    (scaled(w), scaled(h))
}

/// How `n` frames of `w` by `h` px go on a sheet: columns, and a frame's size
/// there. As large as they fit, and no larger than they are.
fn layout(n: usize, w: u32, h: u32) -> (usize, u32, u32) {
    let n = n.max(1);
    for cols in 1..=n {
        let room = SIDE.saturating_sub(GAP * (cols as u32 - 1)) / cols as u32;
        let cw = room.min(w).max(1);
        let ch = ((cw as f64 * h as f64 / w as f64).round() as u32).max(1);
        let rows = n.div_ceil(cols) as u32;
        if rows * ch + GAP * (rows - 1) <= SIDE {
            return (cols, cw, ch);
        }
    }
    // One tall frame.
    let k = SIDE as f64 / h as f64 / n as f64;
    let side = |v: u32| ((v as f64 * k.min(1.0)) as u32).max(1);
    (n, side(w), side(h))
}

/// `n` frames from `first` to `last`, both among them.
fn spread(first: u64, last: u64, n: u64) -> Vec<u64> {
    if n < 2 || first >= last {
        return vec![first + last.saturating_sub(first) / 2];
    }
    let frames: BTreeSet<u64> = (0..n)
        .map(|i| first + ((last - first) as f64 * i as f64 / (n - 1) as f64).round() as u64)
        .collect();
    frames.into_iter().collect()
}

/// `1 frame`, `12 frames`.
fn frames(n: usize) -> String {
    format!("{n} frame{}", if n == 1 { "" } else { "s" })
}

/// Pictures with their labels on sheets of at most `most`.
fn sheets(cells: &[Cell], most: usize) -> Vec<Picture> {
    cells.chunks(most.max(1)).map(sheet).collect()
}

fn sheet(cells: &[Cell]) -> Picture {
    let Some(first) = cells.first().map(|c| &c.picture) else {
        return Picture::dark(1, 1);
    };
    let (cols, cw, ch) = layout(cells.len(), first.w, first.h);
    let (cols, rows) = (cols as u32, cells.len().div_ceil(cols) as u32);
    let mut out = Picture::dark(cols * cw + GAP * (cols - 1), rows * ch + GAP * (rows - 1));
    for (i, c) in cells.iter().enumerate() {
        let (x, y) = ((i as u32 % cols) * (cw + GAP), (i as u32 / cols) * (ch + GAP));
        out.put(&c.picture.scaled(cw, ch), x, y);
        // (Letters stay as large as they are.)
        for (from, text) in &c.labels {
            let from = *from as u64 * cw as u64 / c.picture.w as u64;
            let w = out.w as usize;
            label::draw(&mut out.rgb, w, 3, x as usize + from as usize + 4, y as usize + 4, text);
        }
    }
    out
}

/// A frame as it was, and beside it as it is, with a line around what
/// changed.
fn pair(before: &Picture, now: &Picture, d: &Difference, name: &str) -> Cell {
    let mut out = Picture::dark(now.w * 2 + GAP, now.h);
    out.put(&before.scaled(now.w, now.h), 0, 0);
    out.put(now, now.w + GAP, 0);
    let [x0, y0, x1, y1] = d.place;
    let part = (x1 - x0) as f64 * (y1 - y0) as f64 / (now.w as f64 * now.h as f64);
    if part < 0.6 {
        out.outline([x0 + now.w + GAP, y0, x1 + now.w + GAP, y1]);
    }
    Cell {
        picture: out,
        labels: vec![(0, format!("{name} was")), (now.w + GAP, "now".into())],
    }
}

/// Where two pictures of one size differ, and by how much.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Difference {
    /// The part of the frame that differs, 0 to 1.
    share: f64,
    /// How much, over the whole frame.
    amount: f64,
    /// What all of it is in: x0, y0, x1, y1 px.
    place: [u32; 4],
}

/// Compares two pictures in squares of `side` px: `far` is how far apart a
/// square has to be, by `of`, to count.
fn compare(
    a: &Picture,
    b: &Picture,
    side: u32,
    far: f64,
    of: impl Fn(&Picture, &Picture, [u32; 4]) -> f64,
) -> Option<Difference> {
    if (a.w, a.h) != (b.w, b.h) {
        // Another shape altogether.
        return Some(Difference {
            share: 1.0,
            amount: 255.0,
            place: [0, 0, b.w, b.h],
        });
    }
    let (mut n, mut differ, mut amount) = (0u64, 0u64, 0.0);
    let mut place: Option<[u32; 4]> = None;
    for y in (0..a.h).step_by(side as usize) {
        for x in (0..a.w).step_by(side as usize) {
            let square = [x, y, (x + side).min(a.w), (y + side).min(a.h)];
            let d = of(a, b, square);
            n += 1;
            if d > far {
                differ += 1;
                amount += d;
                place = Some(place.map_or(square, |p| union(p, square)));
            }
        }
    }
    place.map(|place| Difference {
        share: differ as f64 / n.max(1) as f64,
        amount: amount / n.max(1) as f64,
        place,
    })
}

/// What looks different between a frame as it was and as it is. (Both as
/// the album keeps them, so that keeping them makes no difference.)
fn difference(before: &Picture, now: &Picture) -> Option<Difference> {
    let now = now.jpeg().ok().and_then(|j| Picture::read(&j)).unwrap_or(now.clone());
    compare(before, &now, 8, 4.0, |a, b, s| {
        let (mut sum, mut n) = (0u64, 0u64);
        for y in s[1]..s[3] {
            let row = ((y * a.w + s[0]) * 3) as usize..((y * a.w + s[2]) * 3) as usize;
            for (a, b) in a.rgb[row.clone()].iter().zip(&b.rgb[row]) {
                sum += a.abs_diff(*b) as u64;
                n += 1;
            }
        }
        sum as f64 / n.max(1) as f64
    })
}

/// What moved between two frames: grain, which is different in every one,
/// evens out over a square.
fn moved(a: &Picture, b: &Picture) -> Option<Difference> {
    compare(a, b, 16, 2.5, |a, b, s| {
        let mean = |p: &Picture| {
            let (mut sum, mut n) = ([0u64; 3], 0u64);
            for y in s[1]..s[3] {
                let row = ((y * p.w + s[0]) * 3) as usize..((y * p.w + s[2]) * 3) as usize;
                for px in p.rgb[row].chunks_exact(3) {
                    (0..3).for_each(|c| sum[c] += px[c] as u64);
                    n += 1;
                }
            }
            sum.map(|v| v as f64 / n.max(1) as f64)
        };
        let (a, b) = (mean(a), mean(b));
        (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f64::max)
    })
}

fn union(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// `a` with some room around it, inside a frame of `size`.
fn grow(a: [u32; 4], (w, h): (u32, u32)) -> [u32; 4] {
    let room = (w.max(h) as f64 * 0.05) as u32;
    [
        a[0].saturating_sub(room),
        a[1].saturating_sub(room),
        (a[2] + room).min(w),
        (a[3] + room).min(h),
    ]
}

impl Picture {
    fn dark(w: u32, h: u32) -> Picture {
        Picture {
            w,
            h,
            rgb: vec![24; w as usize * h as usize * 3],
        }
    }

    fn put(&mut self, p: &Picture, x: u32, y: u32) {
        for row in 0..p.h.min(self.h.saturating_sub(y)) {
            let n = p.w.min(self.w.saturating_sub(x)) as usize * 3;
            let from = row as usize * p.w as usize * 3;
            let to = ((y + row) as usize * self.w as usize + x as usize) * 3;
            self.rgb[to..to + n].copy_from_slice(&p.rgb[from..from + n]);
        }
    }

    fn cut(&self, [x0, y0, x1, y1]: [u32; 4]) -> Picture {
        let (w, h) = (x1.min(self.w) - x0, y1.min(self.h) - y0);
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        for y in y0..y0 + h {
            let from = (y as usize * self.w as usize + x0 as usize) * 3;
            rgb.extend_from_slice(&self.rgb[from..from + w as usize * 3]);
        }
        Picture { w, h, rgb }
    }

    /// At another size: smaller ones average the light of what they cover.
    fn scaled(&self, w: u32, h: u32) -> Picture {
        if (w, h) == (self.w, self.h) {
            return self.clone();
        }
        let light: Vec<f32> = (0..256)
            .map(|v| match v as f32 / 255.0 {
                c if c <= 0.04045 => c / 12.92,
                c => ((c + 0.055) / 1.055).powf(2.4),
            })
            .collect();
        // What each px covers along one side: px, and how much of them.
        let cover = |from: u32, to: u32| -> Vec<Vec<(usize, f32)>> {
            let k = from as f64 / to as f64;
            (0..to)
                .map(|i| {
                    let (a, b) = (i as f64 * k, ((i + 1) as f64 * k).max(i as f64 * k + 1e-6));
                    let (a, b) = match k < 1.0 {
                        // (Larger: the px under its middle.)
                        true => {
                            let c = ((a + b) / 2.0).floor();
                            (c, c + 1.0)
                        }
                        false => (a, b),
                    };
                    (a.floor() as u32..(b.ceil() as u32).min(from))
                        .map(|p| (p as usize, (b.min(p as f64 + 1.0) - a.max(p as f64)) as f32))
                        .filter(|(_, part)| *part > 0.0)
                        .collect()
                })
                .collect()
        };
        let (across, down) = (cover(self.w, w), cover(self.h, h));
        // Along the rows, then down the columns.
        let mut rows = vec![0f32; w as usize * self.h as usize * 3];
        for y in 0..self.h as usize {
            for (x, px) in across.iter().enumerate() {
                let mut sum = [0f32; 3];
                let mut all = 0.0;
                for &(p, part) in px {
                    let at = (y * self.w as usize + p) * 3;
                    (0..3).for_each(|c| sum[c] += light[self.rgb[at + c] as usize] * part);
                    all += part;
                }
                let to = (y * w as usize + x) * 3;
                (0..3).for_each(|c| rows[to + c] = sum[c] / all);
            }
        }
        let mut rgb = vec![0u8; w as usize * h as usize * 3];
        let shade = |v: f32| match v {
            v if v <= 0.0031308 => v * 12.92,
            v => 1.055 * v.powf(1.0 / 2.4) - 0.055,
        };
        for (y, px) in down.iter().enumerate() {
            for x in 0..w as usize {
                let mut sum = [0f32; 3];
                let mut all = 0.0;
                for &(p, part) in px {
                    let at = (p * w as usize + x) * 3;
                    (0..3).for_each(|c| sum[c] += rows[at + c] * part);
                    all += part;
                }
                let to = (y * w as usize + x) * 3;
                (0..3).for_each(|c| rgb[to + c] = (shade(sum[c] / all) * 255.0).round() as u8);
            }
        }
        Picture { w, h, rgb }
    }

    /// A line around a place, where it is inside the picture.
    fn outline(&mut self, [x0, y0, x1, y1]: [u32; 4]) {
        const WIDE: u32 = 2;
        for y in y0..y1.min(self.h) {
            for x in x0..x1.min(self.w) {
                if x < x0 + WIDE || y < y0 + WIDE || x + WIDE >= x1 || y + WIDE >= y1 {
                    let at = (y as usize * self.w as usize + x as usize) * 3;
                    self.rgb[at..at + 3].copy_from_slice(&[255, 230, 90]);
                }
            }
        }
    }

    /// Opaque RGBA.
    pub fn rgba(&self) -> Vec<u8> {
        self.rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
    }

    /// As the album keeps it.
    fn jpeg(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
            .encode(&self.rgb, self.w, self.h, image::ExtendedColorType::Rgb8)
            .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn read(jpeg: &[u8]) -> Option<Picture> {
        let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
            .ok()?
            .into_rgb8();
        Some(Picture {
            w: img.width(),
            h: img.height(),
            rgb: img.into_raw(),
        })
    }
}

/// What was looked at before.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Album {
    /// By name (one without, when the film is all one).
    shots: BTreeMap<String, Shot>,
    /// What was wrong at the last look.
    #[serde(default)]
    wrong: BTreeSet<Wrong>,
    #[serde(skip)]
    folder: Option<PathBuf>,
    /// The shots looked at now, and those that are no more.
    #[serde(skip)]
    looked: BTreeSet<String>,
    #[serde(skip)]
    gone: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Shot {
    /// The key of all its frames at the last look.
    key: String,
    /// The moments looked at, by their frame (from the shot's start) and
    /// size.
    moments: BTreeMap<String, Seen>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Seen {
    key: String,
    file: String,
    /// When it was drawn (seconds since 1970).
    at: u64,
    /// One of many in a row.
    #[serde(default)]
    row: bool,
}

/// Where a picture is in the album.
#[derive(Debug, Clone)]
struct Place {
    shot: String,
    at: u64,
    size: (u32, u32),
}

impl Place {
    fn name(&self) -> String {
        format!("{}@{}x{}", self.at, self.size.0, self.size.1)
    }
}

impl Album {
    const LIST: &str = "album.json";
    /// Moments of a shot that are kept.
    const MOMENTS: usize = 40;
    /// Albums nobody has looked into for so long go.
    const DAYS: u64 = 14;

    fn open(folder: Option<&Path>) -> Album {
        let Some(folder) = folder else {
            return Album::default();
        };
        forget_old(folder);
        Album {
            folder: std::fs::create_dir_all(folder).is_ok().then(|| folder.to_path_buf()),
            ..Album::read(folder).unwrap_or_default()
        }
    }

    fn read(folder: &Path) -> Option<Album> {
        serde_json::from_slice(&std::fs::read(folder.join(Self::LIST)).ok()?).ok()
    }

    fn seen(&self, p: &Place) -> Option<&Seen> {
        self.shots.get(&p.shot)?.moments.get(&p.name())
    }

    /// The moments of a shot that were looked at by themselves: each frame
    /// (from the shot's start), and the size.
    fn moments(&self, shot: &str) -> Vec<(u64, (u32, u32))> {
        let moment = |name: &str| {
            let (at, size) = name.split_once('@')?;
            let (w, h) = size.split_once('x')?;
            Some((at.parse().ok()?, (w.parse().ok()?, h.parse().ok()?)))
        };
        let seen = self.shots.get(shot).into_iter().flat_map(|s| &s.moments);
        let mut out: Vec<_> = seen
            .filter(|(_, seen)| !seen.row)
            .filter_map(|(name, _)| moment(name))
            .collect();
        out.sort_unstable();
        out
    }

    fn picture(&self, file: &str) -> Option<Picture> {
        Picture::read(&std::fs::read(self.folder.as_ref()?.join(file)).ok()?)
    }

    fn add(&mut self, place: Place, key: String, p: &Picture, row: bool) {
        let Some(folder) = &self.folder else { return };
        let Ok(jpeg) = p.jpeg() else { return };
        let file = format!("{}.jpg", &blake3::hash(&jpeg).to_hex()[..24]);
        if std::fs::write(folder.join(&file), jpeg).is_err() {
            return;
        }
        self.looked.insert(place.shot.clone());
        let shot = self.shots.entry(place.shot.clone()).or_default();
        let at = now();
        shot.moments.insert(place.name(), Seen { key, file, at, row });
        while shot.moments.len() > Self::MOMENTS {
            let oldest = shot.moments.iter().min_by_key(|(_, s)| s.at).map(|(k, _)| k.clone());
            let Some(oldest) = oldest else { break };
            shot.moments.remove(&oldest);
        }
    }

    fn looked_at(&mut self, shot: String, key: String) {
        self.looked.insert(shot.clone());
        self.shots.entry(shot).or_default().key = key;
    }

    fn forget(&mut self, shots: Vec<String>) {
        shots.iter().for_each(|s| drop(self.shots.remove(s)));
        self.gone.extend(shots);
    }

    /// Into the folder, with what others have looked at meanwhile.
    fn save(&self) {
        let Some(folder) = &self.folder else { return };
        let Ok(lock) = std::fs::File::create(folder.join("lock")) else {
            return;
        };
        let _ = lock.lock();
        let mut all = Album::read(folder).unwrap_or_default();
        for name in &self.looked {
            if let Some(s) = self.shots.get(name) {
                all.shots.insert(name.clone(), s.clone());
            }
        }
        self.gone.iter().for_each(|s| drop(all.shots.remove(s)));
        all.wrong = self.wrong.clone();
        let new = folder.join("album.json.new");
        let text = serde_json::to_vec(&all).unwrap_or_default();
        if std::fs::write(&new, text).is_ok() && std::fs::rename(&new, folder.join(Self::LIST)).is_ok() {
            all.sweep(folder);
        }
    }

    /// Takes away the pictures nothing is said of (but for those a look
    /// that still goes on may have made).
    fn sweep(&self, folder: &Path) {
        let used: HashSet<&str> = self
            .shots
            .values()
            .flat_map(|s| s.moments.values())
            .map(|s| s.file.as_str())
            .collect();
        for f in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let name = f.file_name();
            let gone = name.to_str().is_some_and(|n| n.ends_with(".jpg") && !used.contains(n));
            if gone && age(&f.path()).is_some_and(|a| a > Duration::from_secs(600)) {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }
}

/// Takes away the albums beside `folder` that nobody looks into.
fn forget_old(folder: &Path) {
    let Some(all) = folder.parent() else { return };
    for f in std::fs::read_dir(all).into_iter().flatten().flatten() {
        let old = age(&f.path().join(Album::LIST)).is_some_and(|a| a.as_secs() > Album::DAYS * 86_400);
        if old && f.path() != folder {
            let _ = std::fs::remove_dir_all(f.path());
        }
    }
}

fn age(path: &Path) -> Option<Duration> {
    path.metadata().and_then(|m| m.modified()).ok()?.elapsed().ok()
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// What is wrong: what is new of it in full, the rest counted.
fn said_wrong(wrong: &BTreeSet<Wrong>, before: &BTreeSet<Wrong>) -> Vec<String> {
    const SHOWN: usize = 8;
    // (Errors are said every time.)
    let (known, new): (Vec<&Wrong>, Vec<&Wrong>) = wrong.iter().partition(|w| w.warning && before.contains(w));
    let mut said: Vec<String> = new.iter().take(SHOWN).map(|w| w.text.clone()).collect();
    if new.len() > SHOWN {
        said.push(format!("and {} more (`uf check` lists them all)", new.len() - SHOWN));
    }
    match known.len() {
        0 => {}
        1 => said.push("1 warning as at the last look (`uf check` says which)".into()),
        n => said.push(format!("{n} warnings as at the last look (`uf check` lists them)")),
    }
    said
}

/// The first names of a list.
fn some(names: &[String]) -> String {
    const SHOWN: usize = 12;
    match names.len() {
        n if n > SHOWN => format!("{} and {} more", names[..SHOWN].join(", "), n - SHOWN),
        _ => names.join(", "),
    }
}

/// `8:52`.
fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0);
    let whole = s.round() as u64;
    match s < 60.0 {
        true => format!("{} s", (s * 100.0).round() / 100.0),
        false => format!("{}:{:02}", whole / 60, whole % 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(w: u32, h: u32, c: [u8; 3]) -> Picture {
        Picture {
            w,
            h,
            rgb: c.repeat((w * h) as usize),
        }
    }

    #[test]
    fn sheets_hold_frames_as_large_as_they_fit() {
        // (columns, frame)
        assert_eq!(layout(1, 1920, 1080), (1, 1920, 1080));
        assert_eq!(layout(4, 1920, 1080), (2, 957, 538));
        assert_eq!(layout(9, 1920, 1080), (3, 636, 358));
        assert_eq!(layout(28, 1920, 1080), (4, 475, 267));
        assert_eq!(layout(1, 1080, 1920), (1, 1080, 1920));
        assert_eq!(layout(2, 1080, 1920).0, 2);
        // No larger than they are.
        assert_eq!(layout(2, 320, 180), (1, 320, 180));
        for (w, h) in [(1920, 1080), (1080, 1920), (1080, 1080), (960, 540), (500, 40)] {
            for n in 1..=CELLS {
                let (cols, cw, ch) = layout(n, w, h);
                let rows = n.div_ceil(cols) as u32;
                assert!(cols as u32 * cw + GAP * (cols as u32 - 1) <= SIDE, "{n} of {w}x{h}");
                assert!(rows * ch + GAP * (rows - 1) <= SIDE, "{n} of {w}x{h}");
            }
        }
        // Few frames are drawn large, many small.
        assert_eq!(drawn_at(1, 3840, 2160), (1920, 1080));
        assert_eq!(drawn_at(12, 3840, 2160), (960, 540));
        assert_eq!(drawn_at(6, 1080, 1920), (540, 960));
        assert_eq!(drawn_at(2, 640, 360), (640, 360));
        // A part of a frame, close up.
        assert_eq!(close_up(1, 1920, 1080, [100.0, 100.0, 640.0, 360.0]), (3840, 2160));
        assert_eq!(close_up(6, 1920, 1080, [100.0, 100.0, 640.0, 360.0]), (1920, 1080));
        assert_eq!(close_up(1, 1920, 1080, [0.0, 0.0, 1920.0, 1080.0]), (1280, 720));
        assert_eq!(close_up(1, 1920, 1080, [0.0, 0.0, 10.0, 10.0]), (3840, 2160));
    }

    #[test]
    fn a_pair_shows_before_and_now() {
        let (before, now) = (plain(64, 36, [200, 0, 0]), plain(64, 36, [0, 0, 200]));
        let d = Difference {
            share: 0.1,
            amount: 1.0,
            place: [8, 8, 24, 24],
        };
        let c = pair(&before, &now, &d, "B16 +1.20");
        assert_eq!((c.picture.w, c.picture.h), (64 * 2 + GAP, 36));
        let at = |x: u32, y: u32| {
            let i = ((y * c.picture.w + x) * 3) as usize;
            [c.picture.rgb[i], c.picture.rgb[i + 1], c.picture.rgb[i + 2]]
        };
        assert_eq!((at(30, 30), at(64 + GAP + 30, 30)), ([200, 0, 0], [0, 0, 200]));
        // A line around what changed, on the new one alone.
        assert_eq!(at(64 + GAP + 8, 12), [255, 230, 90]);
        assert_eq!(at(8, 12), [200, 0, 0]);
        let s = sheets(&[c], 14);
        assert_eq!((s.len(), s[0].w), (1, 64 * 2 + GAP));
        assert!(sheets(&[], 14).is_empty());
    }

    #[test]
    fn frames_are_spread_from_the_first_to_the_last() {
        assert_eq!(spread(100, 110, 6), [100, 102, 104, 106, 108, 110]);
        assert_eq!(spread(0, 2, 12), [0, 1, 2]);
        assert_eq!(spread(5, 5, 4), [5]);
        assert_eq!(spread(0, 10, 1), [5]);
    }

    #[test]
    fn what_changed_is_found_where_it_is() {
        let before = plain(320, 180, [90, 120, 150]);
        let mut now = before.clone();
        assert_eq!(difference(&before, &now), None);
        // A small red square.
        for y in 80..96 {
            for x in 200..224 {
                let at = ((y * 320 + x) * 3) as usize;
                now.rgb[at..at + 3].copy_from_slice(&[200, 20, 20]);
            }
        }
        let d = difference(&before, &now).unwrap();
        assert_eq!(d.place, [200, 80, 224, 96]);
        assert!(d.share > 0.0 && d.share < 0.01);
        // Another size is another picture.
        assert_eq!(difference(&plain(8, 8, [0; 3]), &now).unwrap().share, 1.0);
    }

    /// Grain, which is new in every frame, is no movement.
    #[test]
    fn grain_does_not_move() {
        let grain = |seed: u32| {
            let mut x = seed;
            let mut p = plain(160, 96, [120, 120, 120]);
            for px in p.rgb.chunks_exact_mut(3) {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let v = (112 + x % 17) as u8;
                px.copy_from_slice(&[v, v, v]);
            }
            p
        };
        let (a, mut b) = (grain(1), grain(2));
        assert_eq!(moved(&a, &b), None);
        for y in 48..64 {
            for x in 64..80 {
                let at = ((y * 160 + x) * 3) as usize;
                b.rgb[at..at + 3].copy_from_slice(&[220, 220, 220]);
            }
        }
        assert_eq!(moved(&a, &b).unwrap().place, [64, 48, 80, 64]);
        assert_eq!(grow([64, 48, 80, 64], (160, 96)), [56, 40, 88, 72]);
    }

    #[test]
    fn smaller_pictures_keep_their_light() {
        // A line of white on black: a quarter of the light, not of the bytes.
        let mut p = plain(8, 8, [0; 3]);
        for y in 0..8 {
            for x in [0, 4] {
                let at = (y * 8 + x) * 3;
                p.rgb[at..at + 3].copy_from_slice(&[255; 3]);
            }
        }
        let s = p.scaled(2, 2);
        assert!(s.rgb.iter().all(|v| *v == 137), "{:?}", s.rgb);
        // Parts of px count as parts.
        let s = plain(7, 5, [200, 100, 50]).scaled(3, 2);
        assert_eq!(s.rgb, [200, 100, 50].repeat(6));
        assert_eq!(plain(3, 3, [9, 8, 7]).scaled(7, 7), plain(7, 7, [9, 8, 7]));
        assert_eq!(p.cut([4, 2, 6, 4]).rgb[..6], [255, 255, 255, 0, 0, 0]);
    }

    #[test]
    fn an_album_holds_what_was_looked_at() {
        let dir = std::env::temp_dir().join(format!("ultrafast-album-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let place = |shot: &str, at: u64| Place {
            shot: shot.into(),
            at,
            size: (64, 36),
        };
        let red = plain(64, 36, [200, 30, 30]);
        let mut a = Album::open(Some(&dir));
        a.add(place("one", 12), "k1".into(), &red, false);
        a.add(place("one", 13), "k2".into(), &red, true);
        a.looked_at("one".into(), "all".into());
        a.save();
        // Somebody else looks at another shot at the same time.
        let mut b = Album::open(Some(&dir));
        let mut c = Album::open(Some(&dir));
        b.add(place("two", 0), "k".into(), &plain(64, 36, [0, 0, 250]), false);
        b.save();
        c.looked_at("one".into(), "all new".into());
        c.save();
        let a = Album::open(Some(&dir));
        assert_eq!(a.shots["one"].key, "all new");
        assert_eq!(a.seen(&place("one", 12)).unwrap().key, "k1");
        let p = a.picture(&a.seen(&place("two", 0)).unwrap().file).unwrap();
        assert!(difference(&p, &plain(64, 36, [0, 0, 250])).is_none());
        // Frames in a row are not among the moments to compare.
        assert_eq!(a.moments("one"), [(12, (64, 36))]);
        // Nothing is kept without a folder.
        let mut none = Album::open(None);
        none.add(place("one", 1), "k".into(), &red, false);
        none.save();
        assert!(none.seen(&place("one", 1)).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_is_wrong_is_said_once() {
        let w = |severity: &str, n: usize| -> Vec<Wrong> {
            (0..n)
                .map(|i| Wrong::new(severity, &format!("n{i}"), "is odd"))
                .collect()
        };
        let all: BTreeSet<Wrong> = [w("warning", 10), w("error", 1)].concat().into_iter().collect();
        let said = said_wrong(&all, &BTreeSet::new());
        assert_eq!(said[0], "error node `n0`: is odd");
        assert_eq!(said.len(), 9);
        assert!(said[8].starts_with("and 3 more"));
        let said = said_wrong(&all, &all);
        assert_eq!(
            said,
            [
                "error node `n0`: is odd",
                "10 warnings as at the last look (`uf check` lists them)"
            ]
        );
    }

    #[test]
    fn movement_is_asked_for_by_time() {
        assert_eq!(
            "3.2,0.5".parse::<Motion>(),
            Ok(Motion {
                from: Some(3.2),
                span: Some(0.5)
            })
        );
        assert_eq!("4".parse::<Motion>().unwrap().span, None);
        assert!("B16".parse::<Motion>().is_err());
        assert_eq!((clock(12.5), clock(552.5)), ("12.5 s".into(), "9:13".into()));
    }
}
