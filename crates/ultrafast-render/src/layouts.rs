//! A film laid out once for all who draw it: the workers of an export draw
//! other frames of the same shots. And ahead of them: the shots each will
//! draw next are laid out while it draws those before them.

use crate::expand::{Expander, Kept, lay_out, needs_flat, uses_op};
use crate::{Diagnostic, RenderError, WINDOW, canvas, geom};
use std::collections::VecDeque;
use std::path::Path;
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
            let mut said = Vec::new();
            let x = Expander {
                device: None,
                base_dir,
                fonts: &mut fonts,
                kept: &mut kept,
                diagnostics: &mut said,
                inspect: false,
            };
            // (What can't be laid out says so to the one that draws it.)
            let _ = self.laid.get((which(film), false), true, || lay_out(x, film, false));
        }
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
