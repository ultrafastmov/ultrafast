//! A film laid out once for all who draw it: the workers of an export draw
//! other frames of the same shots. And ahead of them: the shots each will
//! draw next are laid out while it draws those before them. And a film looked
//! through for what is wrong with it.

use crate::expand::{Expander, Found, Kept, lay_out, needs_flat, uses_op};
use crate::{Diagnostic, RenderError, Renderer, WINDOW, canvas, geom, windows};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;
use ultrafast_graph::{Document, Flat};

/// A document laid out.
pub(crate) struct Laid {
    pub flat: Arc<Flat>,
    /// Its scenes that are drawn in one go.
    pub canvases: Vec<Arc<canvas::Canvas>>,
    /// The film's own words (see [`geom::Fonts::set_own`]).
    pub words: Option<Arc<Vec<String>>>,
    /// The fonts it names (see [`geom::Fonts::set_named`]).
    pub fonts: Arc<Vec<String>>,
    /// What was found wrong with it.
    pub said: Vec<Diagnostic>,
    /// And what was looked for in it.
    pub found: Found,
}

/// Shots of a long film (see [`crate::Renderer::window_at`]): the film they
/// make (None: the whole film), and the times it draws as the whole film does.
pub(crate) struct Shots {
    pub doc: Option<Arc<Document>>,
    pub from: f64,
    pub to: f64,
}

/// When the window that has the time `t` begins.
pub(crate) fn window_of(t: f64) -> f64 {
    (t / WINDOW).floor() * WINDOW
}

impl Shots {
    /// Those of the window of `doc` that begins at `from`.
    pub fn of(doc: &Document, from: f64) -> Shots {
        match doc.window(from, WINDOW) {
            Some(w) => Shots {
                doc: w.doc.map(Arc::new),
                from,
                to: from + WINDOW,
            },
            None => Shots {
                doc: None,
                from: f64::NEG_INFINITY,
                to: f64::INFINITY,
            },
        }
    }
}

/// A document as it is: which, and which revision of it.
pub(crate) type Which = (u64, u64);

pub(crate) fn which(doc: &Document) -> Which {
    (doc.instance, doc.revision)
}

/// What the renderers that share it have laid out: what one of them needs
/// first, the others find made (see [`crate::Renderer::share_layouts`]).
/// Each is there for as long as somebody draws from it.
#[derive(Default)]
pub struct Layouts {
    shots: Made<(Which, u64), Shots>,
    laid: Made<(Which, bool), Laid>,
    /// The windows somebody will come to, by when they begin.
    soon: Mutex<VecDeque<f64>>,
    changed: Condvar,
    /// What is laid out ahead is looked through ([`Laid::found`]).
    looks: bool,
}

impl std::fmt::Debug for Layouts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Layouts")
    }
}

impl Layouts {
    pub fn new() -> Layouts {
        Layouts::default()
    }

    /// Somebody begins to draw the film's frames from the time `from` until
    /// `to`, and will likely go on at `then`: what is to be laid out for that
    /// in the meantime (see [`Self::ahead`]).
    pub fn on_the_way(&self, from: f64, to: f64, then: Option<f64>) {
        let now = window_of(from);
        let mut soon = lock(&self.soon);
        let mut add = |w: f64| {
            if w != now && !soon.contains(&w) {
                soon.push_back(w);
                self.changed.notify_one();
            }
        };
        let mut w = now + WINDOW;
        while w < to {
            add(w);
            w += WINDOW;
        }
        then.map(window_of).into_iter().for_each(add);
    }

    /// Somebody will come to the window that begins at `from`.
    fn come_to(&self, from: f64) {
        lock(&self.soon).push_back(from);
        self.changed.notify_one();
    }

    /// The shots of `doc` from the time `from` on, for a renderer that begins
    /// to draw them.
    pub(crate) fn shots(&self, doc: &Document, from: f64) -> Arc<Shots> {
        lock(&self.soon).retain(|w| *w != from);
        self.shots_for(doc, from, false)
    }

    fn shots_for(&self, doc: &Document, from: f64, ahead: bool) -> Arc<Shots> {
        let key = (which(doc), from.to_bits());
        let made: Result<_, std::convert::Infallible> = self.shots.get(key, ahead, || Ok(Shots::of(doc, from)));
        match made {
            Ok(s) => s,
        }
    }

    /// `doc` laid out (`whole`: every layer a node of its own).
    pub(crate) fn laid(
        &self,
        doc: &Document,
        whole: bool,
        make: impl FnOnce() -> Result<Laid, RenderError>,
    ) -> Result<Arc<Laid>, RenderError> {
        self.laid.get((which(doc), whole), false, make)
    }

    /// Lays out what comes next in `doc` for the renderers that draw it,
    /// before they get there, while `goes_on` says so (asked every now and
    /// then; it may take its time to answer, for as long as there should be
    /// no more). `base_dir` is theirs, and so are the fonts `named`.
    pub fn ahead(&self, doc: &Document, base_dir: &Path, named: &geom::DocFonts, goes_on: impl Fn() -> bool) {
        let (mut fonts, mut kept) = (geom::Fonts::new(), Kept::default());
        // (Those who draw say what is wrong with them.)
        if fonts.set_for(named).is_err() {
            return;
        }
        while goes_on() {
            let from = {
                let (soon, wait) = (lock(&self.soon), Duration::from_millis(50));
                let waited = self.changed.wait_timeout_while(soon, wait, |s| s.is_empty());
                waited.unwrap_or_else(PoisonError::into_inner).0.pop_front()
            };
            let Some(from) = from else { continue };
            let shots = self.shots_for(doc, from, true);
            let film = shots.doc.as_deref().unwrap_or(doc);
            // (Faces that were never tracked are found on the GPU, by the
            // renderer that draws them.)
            if !needs_flat(film) || uses_op(film, &["clip_camera"]) {
                continue;
            }
            let (mut said, mut found) = (Vec::new(), Found::default());
            let x = Expander {
                device: None,
                base_dir,
                fonts: &mut fonts,
                kept: &mut kept,
                diagnostics: &mut said,
                found: self.looks.then_some(&mut found),
            };
            // (What can't be laid out says so to the one that draws it.)
            let _ = self.laid.get((which(film), false), true, || lay_out(x, film, false));
        }
    }
}

/// How many windows of a film that is looked through are laid out side by side.
/// (One of many figures takes 2.5 GB meanwhile.)
fn side_by_side() -> usize {
    const MOST: usize = 4;
    const EACH: u64 = 4 << 30;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let free = ultrafast_gpu::host_memory().map_or(0, |m| m.free);
    let free = match ultrafast_gpu::memory_limit() {
        Some((held, most)) => free.min(most.saturating_sub(held)),
        None => free,
    };
    usize::try_from(free / EACH)
        .unwrap_or(MOST)
        .min(cores / 2)
        .clamp(1, MOST)
}

/// The windows of `doc`, by when they begin: one if `whole`, all of it.
fn starts(doc: &Document, whole: bool) -> Vec<f64> {
    windows(doc).take(if whole { 1 } else { usize::MAX }).collect()
}

/// What should touch in `doc` and doesn't, and what is wrong with what is stuck:
/// that needs no GPU. (What can't be laid out says so where it is drawn.) `base`:
/// where its files are.
pub(crate) fn look_through(doc: &Document, base: &Path) -> Found {
    let starts = starts(doc, Shots::of(doc, 0.0).doc.is_none());
    let (next, all) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let some = || {
        let (mut fonts, mut kept) = (geom::Fonts::new(), Kept::default());
        while let Some(&from) = starts.get(next.fetch_add(1, Ordering::Relaxed)) {
            let shots = Shots::of(doc, from);
            let mut found = Found::default();
            let mut x = Expander {
                device: None,
                base_dir: base,
                fonts: &mut fonts,
                kept: &mut kept,
                diagnostics: &mut Vec::new(),
                found: Some(&mut found),
            };
            let _ = x.laid_out(shots.doc.as_deref().unwrap_or(doc));
            lock(&all).push((from, shots.doc.is_none(), found));
        }
    };
    std::thread::scope(|s| {
        for _ in 1..side_by_side().min(starts.len()) {
            s.spawn(some);
        }
        some();
    });
    let mut all = std::mem::take(&mut *lock(&all));
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut found = Found::default();
    for (_, whole, more) in all {
        found.add(more);
        // (One that leaves nothing out is the whole film.)
        if whole {
            break;
        }
    }
    found
}

/// Tells those who lay out ahead that nobody draws any more (also when what is
/// drawn falls over).
struct End<'a>(&'a AtomicBool);

impl Drop for End<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Renderer {
    /// Does `work`, which draws some frames of `doc`, while others lay out what it
    /// says it will come to ([`Layouts::on_the_way`]). It is told how many of the
    /// film's windows they lay out side by side: none, if it is all in one.
    pub fn while_laid_out<T>(&mut self, doc: &Document, work: impl FnOnce(&mut Self, &Layouts, usize) -> T) -> T {
        let all = Arc::new(Layouts::new());
        let own = self.layouts.replace(all.clone());
        let (base, named) = (self.base_dir.clone(), self.doc_fonts.clone());
        let ahead = match starts(doc, all.shots_for(doc, 0.0, true).doc.is_none()).len() {
            1 => 0,
            n => side_by_side().min(n - 1),
        };
        let ends = AtomicBool::new(false);
        let done = std::thread::scope(|s| {
            let _end = End(&ends);
            for _ in 0..ahead {
                s.spawn(|| {
                    let goes_on = || !ends.load(Ordering::Relaxed);
                    let ahead = || all.ahead(doc, &base, &named, goes_on);
                    // (Whoever comes to what this fell over says why.)
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ahead));
                });
            }
            work(self, &all, ahead)
        });
        self.layouts = own;
        done
    }

    /// What is wrong with `doc`, and an error if it can't be drawn. Its first frame
    /// is, small (its long side at most 320 px) and without motion blur: everything
    /// a document can get wrong shows (nodes that don't plan, shaders that don't
    /// compile, missing files), for a hundredth of the GPU memory of a 4K frame. A
    /// long film's other shots are planned.
    pub fn check(&mut self, doc: &Document) -> (Found, Result<(), RenderError>) {
        const SIDE: f64 = 320.0;
        let (w, h) = (doc.format.width as f64, doc.format.height as f64);
        let k = (SIDE / w.max(h)).min(1.0);
        let size = ((w * k).round().max(1.0) as u32, (h * k).round().max(1.0) as u32);
        let (own, off) = (self.out_size.replace(size), std::mem::replace(&mut self.mb_off, true));
        // Layers faded out at first are drawn too: their mistakes show.
        let skip = std::mem::replace(&mut self.no_skip, true);
        let mut drawn = Ok(());
        let mut said = None;
        let found = self.through(doc, |r, film, first| {
            if drawn.is_err() {
                return;
            }
            drawn = match first {
                true => r
                    .submit_frame(doc, 0.0, false)
                    .and_then(|(sub, _)| sub.wait().map_err(Into::into))
                    .map(|_| ()),
                false => r.prepare(film),
            };
            // (Of what comes after it only this is asked.)
            said = drawn.is_err().then(|| r.diagnostics.clone());
        });
        if let Some(said) = said {
            self.diagnostics = said;
        }
        self.out_size = own;
        self.mb_off = off;
        self.no_skip = skip;
        (found, drawn)
    }

    /// What is wrong with `doc` that shows without a picture. (Nothing is kept of
    /// it.)
    pub fn look_through(&mut self, doc: &Document) -> Found {
        let found = self.through(doc, |_, _, _| {});
        self.release_document();
        found
    }

    /// Lays `doc` out a window at a time, looks through it, and does `each` with the
    /// film of every window (and whether it is the first). The next ones are laid
    /// out meanwhile.
    fn through(&mut self, doc: &Document, mut each: impl FnMut(&mut Self, &Document, bool)) -> Found {
        let all = Arc::new(Layouts {
            looks: true,
            ..Default::default()
        });
        let own = self.layouts.replace(all.clone());
        (self.laid, self.window) = (None, None);
        self.found = Some(Found::default());
        let (base, named) = (self.base_dir.clone(), self.doc_fonts.clone());
        let starts = starts(doc, self.window_at(doc, 0.0).is_none());
        let ahead = match starts.len() {
            1 => 0,
            n => side_by_side().min(n - 1),
        };
        let ends = AtomicBool::new(false);
        std::thread::scope(|s| {
            let _end = End(&ends);
            let mut next = starts[1..].iter();
            next.by_ref().take(ahead).for_each(|&from| all.come_to(from));
            for _ in 0..ahead {
                s.spawn(|| {
                    let goes_on = || !ends.load(Ordering::Relaxed);
                    let ahead = || all.ahead(doc, &base, &named, goes_on);
                    // (Whoever comes to what this fell over says why.)
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ahead));
                });
            }
            for (k, &from) in starts.iter().enumerate() {
                if let Some(&from) = (k > 0).then(|| next.next()).flatten() {
                    all.come_to(from);
                }
                let window = self.window_at(doc, from);
                let film = window.as_deref().unwrap_or(doc);
                each(self, film, k == 0);
                // (Not every film has to be laid out to be drawn.)
                let _ = self.flattened(film);
                if window.is_none() {
                    break;
                }
            }
        });
        self.layouts = own;
        self.found.take().unwrap_or_default()
    }
}

/// Things made once, by what they were made for: they are there while somebody
/// has them, or until somebody takes what was asked for ahead. Who asks for
/// one that is being made waits for it.
struct Made<K, V>(Mutex<Vec<(K, Slot<V>)>>);

type Slot<V> = Arc<Mutex<One<V>>>;

enum One<V> {
    /// It stays for who comes next.
    Ahead(Arc<V>),
    Taken(Weak<V>),
}

/// The most that is kept for who may never come.
const AHEAD: usize = 16;

impl<V> Default for One<V> {
    fn default() -> Self {
        One::Taken(Weak::new())
    }
}

impl<V> One<V> {
    fn get(&self) -> Option<Arc<V>> {
        match self {
            One::Ahead(v) => Some(v.clone()),
            One::Taken(v) => v.upgrade(),
        }
    }
}

impl<K, V> Default for Made<K, V> {
    fn default() -> Self {
        Made(Mutex::new(Vec::new()))
    }
}

/// (Whoever failed while it held one left nothing half made in it.)
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<K: PartialEq, V> Made<K, V> {
    /// The one for `key`, made now if there is none; `ahead`: for whoever
    /// comes next. (If it can't be made, who waits for it tries for itself.)
    fn get<E>(&self, key: K, ahead: bool, make: impl FnOnce() -> Result<V, E>) -> Result<Arc<V>, E> {
        let slot = {
            let mut all = lock(&self.0);
            // (One that is asked for is held by who asks.)
            let still = |s: &Slot<V>| Arc::strong_count(s) == 1;
            let kept = |s: &Slot<V>| still(s) && matches!(&*lock(s), One::Ahead(v) if Arc::strong_count(v) == 1);
            let mut too_many = all.iter().filter(|(_, s)| kept(s)).count().saturating_sub(AHEAD);
            all.retain(|(k, s)| {
                let old = too_many > 0 && kept(s);
                too_many -= old as usize;
                *k == key || !old && !(still(s) && lock(s).get().is_none())
            });
            match all.iter().find(|(k, _)| *k == key) {
                Some((_, s)) => s.clone(),
                None => {
                    let slot = Slot::default();
                    all.push((key, slot.clone()));
                    slot
                }
            }
        };
        let mut one = lock(&slot);
        let there = one.get();
        let made = match &there {
            Some(v) => v.clone(),
            None => Arc::new(make()?),
        };
        *one = match ahead {
            true => One::Ahead(made.clone()),
            false => One::Taken(Arc::downgrade(&made)),
        };
        Ok(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Asked for by many at once, it is made once, and all have it.
    #[test]
    fn many_who_ask_share_one() {
        let (made, times) = (Made::<u32, u32>::default(), AtomicUsize::new(0));
        let ask = |key: u32| {
            made.get(key, false, || {
                times.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(20));
                Ok::<_, ()>(key * 10)
            })
        };
        let all = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for k in 0..8 {
                let (ask, all) = (&ask, &all);
                s.spawn(move || {
                    let v = ask(k % 2).unwrap();
                    assert_eq!(*v, k % 2 * 10);
                    // (Nobody lets go before all have it.)
                    all.wait();
                });
            }
        });
        assert_eq!(times.load(Ordering::SeqCst), 2);
    }

    /// It is there as long as somebody has it; one made ahead, until somebody
    /// takes it.
    #[test]
    fn what_nobody_has_is_gone() {
        let made = Made::<u32, u32>::default();
        let none = || Err::<u32, _>("made again");
        assert_eq!(made.get(1, false, || Err("no")).unwrap_err(), "no");
        let a = made.get(1, false, || Ok::<_, &str>(7)).unwrap();
        assert_eq!(*made.get(1, false, none).unwrap(), 7);
        drop(a);
        assert!(made.get(1, false, none).is_err());
        // Ahead of who needs it.
        drop(made.get(2, true, || Ok::<_, &str>(8)).unwrap());
        drop(made.get(2, true, none).unwrap());
        let b = made.get(2, false, none).unwrap();
        assert_eq!(*b, 8);
        // Somebody else will come to it: it stays.
        drop(made.get(2, true, none).unwrap());
        drop(b);
        drop(made.get(2, false, none).unwrap());
        assert!(made.get(2, false, none).is_err());
        // No more is kept than what is there.
        drop(made.get(3, false, || Ok::<_, &str>(9)));
        assert_eq!(lock(&made.0).len(), 1);
        // Nor much of what nobody comes for: the oldest go.
        let keys = 10..100;
        for k in keys.clone() {
            drop(made.get(k, true, || Ok::<_, &str>(k)).unwrap());
        }
        let there = keys.filter(|k| made.get(*k, false, none).is_ok());
        assert_eq!(there.collect::<Vec<_>>(), (100 - AHEAD as u32..100).collect::<Vec<_>>());
    }

    /// What somebody comes to is laid out for them, but for where they are.
    #[test]
    fn windows_on_the_way() {
        let all = Layouts::new();
        let asked = || std::mem::take(&mut *lock(&all.soon)).into_iter().collect::<Vec<_>>();
        all.on_the_way(3.0, 11.0, Some(11.0));
        assert!(asked().is_empty());
        all.on_the_way(15.0, 23.0, Some(23.0));
        assert_eq!(asked(), [20.0]);
        all.on_the_way(15.0, 20.0, Some(20.0));
        assert_eq!(asked(), [20.0]);
        all.on_the_way(95.0, 130.0, Some(47.0));
        all.on_the_way(75.0, 101.0, None);
        assert_eq!(asked(), [100.0, 120.0, 40.0, 80.0]);
    }
}
