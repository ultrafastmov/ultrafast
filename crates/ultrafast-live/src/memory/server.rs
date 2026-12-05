//! A server draws films that others send it. Whatever they use, none may take
//! so much memory that the computer ends the server, and with it everyone
//! else's films: such a film ends alone, and the next is drawn. How much a film
//! takes is not limited, only how little it may leave.

use super::{Now, WATCH, gb, go_on, halt, stop};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use ultrafast_gpu::HostMemory;

/// Less than this share of the memory left is too little (or than `LEAST`).
const LEFT: u64 = 32;
const LEAST: u64 = 64 << 20;
/// What the computer can still put elsewhere (swap) is left too, unless films
/// took this much of its memory: three parts of four. (It would draw them very
/// slowly, and do everything else as slowly.)
const MUCH: u64 = 4;
/// A film that took less than this share of it isn't why little is left.
const PART: u64 = 32;
/// Memory that fills so soon, in milliseconds, is full (with less than this
/// share of it left): other programs fill it too.
const SOON: u64 = 30;
const NEAR: u64 = 8;
/// So little that a film which was told to stop is no longer waited for.
const GONE: u64 = 64;
const SOONER: u64 = 10;
/// It is looked at whenever this share of what is left was taken, and at least
/// this often.
const PIECE: u64 = 8;
const PIECES: (u64, u64) = (16 << 20, 1 << 30);
/// What earlier films left is let go before the next one if it is more than
/// this share of what is free.
const SHARE: u64 = 4;
/// What the server may use in all, in megabytes, said by whoever runs it
/// (otherwise all there is, or what its container may).
const MEMORY_VAR: &str = "ULTRAFAST_MEMORY_MB";

static ON: AtomicBool = AtomicBool::new(false);
/// How often work on a film began or ended: while there is one, this is odd.
static TIMES: AtomicU64 = AtomicU64::new(0);
/// What the program holds without films: the least it did when one began.
static BASE: AtomicU64 = AtomicU64::new(u64::MAX);
/// Why the film that is worked on was told to stop, if it was. (Held while it
/// is told, so that the next isn't.)
static TOLD: Mutex<Option<String>> = Mutex::new(None);

fn told() -> MutexGuard<'static, Option<String>> {
    TOLD.lock().unwrap_or_else(|e| e.into_inner())
}

/// This program is a server: every film is minded, from [`begin`] to [`rest`].
/// (What it ends with, see [`super::end_film`].)
pub fn mind_every_film() {
    let said = std::env::var(MEMORY_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok());
    if let Some(mb) = said.filter(|mb| *mb > 0) {
        ultrafast_gpu::allow_memory(mb << 20);
    }
    ultrafast_gpu::when_taken(taken);
    ON.store(true, Ordering::SeqCst);
}

/// A film is worked on from here on (see [`room_is_short`]).
pub fn begin() {
    if !ON.load(Ordering::SeqCst) {
        return;
    }
    let mut told = told();
    let Some(now) = look_once() else { return };
    BASE.fetch_min(now.own, Ordering::SeqCst);
    if turn().is_none() {
        *told = None;
        TIMES.fetch_add(1, Ordering::SeqCst);
    }
    ultrafast_gpu::look_every(piece(now.host));
    super::begin_watching();
}

/// Whether what earlier films left is much next to what is free: it should go
/// before the next one, which may need the room for something else.
pub fn room_is_short() -> bool {
    ON.load(Ordering::SeqCst) && look_once().is_some_and(|now| kept(now) > now.host.free / SHARE)
}

/// Whether the program that has just begun holds much next to what is free: it
/// should give back what it only began with.
pub fn began_with_much() -> bool {
    ON.load(Ordering::SeqCst) && look_once().is_some_and(|now| now.own > now.host.free / 2)
}

/// The film is no longer worked on.
pub fn rest() {
    let mut told = told();
    if turn().is_some() {
        TIMES.fetch_add(1, Ordering::SeqCst);
        ultrafast_gpu::look_every(u64::MAX);
        *told = None;
        go_on();
    }
}

/// Why the film that is worked on was told to stop, and the limit it went over.
pub fn over() -> Option<(&'static str, String)> {
    let why = told().clone();
    match why {
        Some(why) => Some(("memory", why)),
        None => ultrafast_gpu::halted().map(|why| ("pack_memory", why)),
    }
}

/// The number of this work on a film, while there is one.
pub(super) fn turn() -> Option<u64> {
    Some(TIMES.load(Ordering::SeqCst)).filter(|n| n % 2 == 1)
}

fn look_once() -> Option<Now> {
    Some(Now {
        host: ultrafast_gpu::host_memory()?,
        own: ultrafast_gpu::held_memory()?,
        other: 0,
        fills: 0,
    })
}

fn kept(now: Now) -> u64 {
    now.own.saturating_sub(BASE.load(Ordering::SeqCst))
}

fn piece(host: HostMemory) -> u64 {
    (host.free / PIECE).clamp(PIECES.0, PIECES.1)
}

/// What draws the film took some memory, and takes so much `next`.
fn taken(next: u64) {
    if let (Some(turn), Some(now)) = (turn(), look_once()) {
        look_for(turn, now, next);
    }
}

/// Ends what must end. How long until it looks again, in milliseconds.
pub(super) fn look(turn: u64, now: Now) -> u64 {
    if look_for(turn, now, 0) && no_time(now, BASE.load(Ordering::SeqCst)) {
        let told = told();
        if let (true, Some(why), Some((_, last))) = (self::turn() == Some(turn), &*told, WATCH.get()) {
            stop(why, *last);
        }
    }
    match left(now.host) {
        left if left < now.host.total / NEAR || left < now.fills.saturating_mul(4 * SOON) => 4,
        left if left < now.host.total / 4 => 20,
        _ => 50,
    }
}

/// Tells the film to stop if it takes too much. Whether it was told before.
fn look_for(turn: u64, now: Now, next: u64) -> bool {
    ultrafast_gpu::look_every(piece(now.host));
    let base = BASE.load(Ordering::SeqCst);
    let why = too_much(now, base, next);
    let mut told = told();
    if self::turn() != Some(turn) {
        return false;
    }
    match (&*told, why) {
        // (Work on packs that ends lets everything go on.)
        (Some(said), _) => {
            halt(said);
            true
        }
        (None, Some(why)) => {
            let said = format!(
                "stopped before the server runs out of memory: {why}. Other films are drawn as before. Make this one smaller (its picture, \
                 or how much it draws at once), or give the server more memory"
            );
            halt(&said);
            *told = Some(said);
            false
        }
        (None, None) => false,
    }
}

/// What is left, with what the computer can still put elsewhere.
fn left(host: HostMemory) -> u64 {
    host.free.saturating_add(host.swap)
}

/// Why the film should end: what it takes `next` at once no longer fits, or too
/// little is left and films took much of it.
fn too_much(now: Now, base: u64, next: u64) -> Option<String> {
    let Now { host, own, fills, .. } = now;
    let (taken, left) = (own.saturating_sub(base), left(host));
    let least = (host.total / LEFT).max(LEAST);
    if next > left.saturating_sub(least / 2) && next > LEAST / 2 {
        return Some(format!(
            "one of its pictures takes {}, and {} of {} are left",
            gb(next),
            gb(left),
            gb(host.total)
        ));
    }
    let much = taken > host.total / MUCH * (MUCH - 1) && host.free < least;
    let full = left < least || left < host.total / NEAR && left < fills.saturating_mul(SOON);
    (much || full && taken > host.total / PART).then(|| {
        format!(
            "what it draws takes {}, and {} of {} are left",
            gb(taken),
            gb(host.free),
            gb(host.total)
        )
    })
}

/// Whether a film that was told to stop is no longer waited for.
fn no_time(now: Now, base: u64) -> bool {
    let (taken, left) = (now.own.saturating_sub(base), left(now.host));
    let least = (now.host.total / GONE).max(LEAST / 4);
    let full = left < least || left < now.host.total / NEAR && left < now.fills.saturating_mul(SOONER);
    full && taken > now.host.total / PART
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;

    /// A computer of so much memory, so much of it and of its swap free, with a
    /// server of 120 MB that holds so much.
    fn at(total: u64, free: u64, swap: u64, own: u64) -> Now {
        Now {
            host: HostMemory { total, free, swap },
            own,
            other: 0,
            fills: 0,
        }
    }

    const BASE: u64 = 120 * MB;

    #[test]
    fn a_film_may_take_all_but_the_last_of_it() {
        let stops = |n: Now| too_much(n, BASE, 0).is_some();
        for total in [GB, 2 * GB, 4 * GB, 8 * GB, 64 * GB] {
            let least = (total / 32).max(LEAST);
            let own = |free: u64| total - free - 50 * MB;
            assert!(!stops(at(total, total / 4, 0, own(total / 4))), "{total}");
            assert!(!stops(at(total, least + MB, 0, own(least + MB))), "{total}");
            assert!(stops(at(total, least - MB, 0, own(least - MB))), "{total}");
            // Nothing is too much while there is room, whatever it holds.
            assert!(!stops(at(total, total / 2, 0, 3 * total)), "{total}");
        }
        let why = too_much(at(8 * GB, 200 * MB, 0, 7 * GB), BASE, 0).unwrap();
        assert!(
            why.contains("takes 6.9 GiB") && why.contains("0.2 GiB of 8.0 GiB"),
            "{why}"
        );
    }

    #[test]
    fn a_film_that_took_little_is_not_why_little_is_left() {
        let stops = |n: Now| too_much(n, BASE, 0).is_some();
        // Other programs filled it.
        assert!(!stops(at(64 * GB, GB, 0, GB)));
        assert!(stops(at(64 * GB, GB, 0, 3 * GB)));
        assert!(!stops(at(2 * GB, 20 * MB, 0, 150 * MB)), "a small computer");
        assert!(stops(at(GB, 60 * MB, 0, 800 * MB)), "a small one keeps a little more");
        // What can be put elsewhere is left too: a small server that shares
        // its computer with others, which mostly wait.
        assert!(!stops(at(2 * GB, 20 * MB, GB, 700 * MB)));
        assert!(stops(at(2 * GB, 20 * MB, 20 * MB, 700 * MB)));
        // But not for a film that alone is nearly as large as the computer.
        assert!(!stops(at(8 * GB, 200 * MB, 8 * GB, 5 * GB)));
        assert!(stops(at(8 * GB, 200 * MB, 8 * GB, 7 * GB)));
        assert!(!stops(at(8 * GB, 300 * MB, 8 * GB, 7 * GB)));
    }

    #[test]
    fn one_picture_larger_than_what_is_left_is_not_begun() {
        let stops = |free: u64, next: u64| too_much(at(8 * GB, free, 0, 300 * MB), BASE, next).is_some();
        assert!(stops(3 * GB, 4 * GB) && !stops(5 * GB, 4 * GB));
        assert!(!stops(GB, 70 * MB) && stops(GB, GB - 100 * MB));
        // (A small one is not what fills it.)
        assert!(!stops(10 * MB, 20 * MB));
        let why = too_much(at(8 * GB, 3 * GB, 0, 300 * MB), BASE, 4 * GB).unwrap();
        assert!(
            why.contains("one of its pictures takes 4.0 GiB, and 3.0 GiB of 8.0 GiB are left"),
            "{why}"
        );
    }

    #[test]
    fn memory_that_others_fill_too_is_full_sooner() {
        let stops = |free: u64, own: u64, fills: u64| {
            let now = Now {
                fills,
                ..at(8 * GB, free, 0, own)
            };
            (too_much(now, BASE, 0).is_some(), no_time(now, BASE))
        };
        assert_eq!(stops(500 * MB, 600 * MB, 18 * MB), (true, false));
        assert_eq!(stops(700 * MB, 600 * MB, 18 * MB), (false, false));
        assert_eq!(
            stops(500 * MB, 300 * MB, 18 * MB),
            (false, false),
            "it took little of it"
        );
        assert_eq!(stops(150 * MB, 600 * MB, 18 * MB), (true, true));
        assert_eq!(stops(300 * MB, 2 * GB, 3 * MB), (false, false));
        assert_eq!(stops(200 * MB, 2 * GB, 3 * MB), (true, false), "1/32 as always");
        assert_eq!(stops(100 * MB, 2 * GB, 0), (true, true), "1/64");
        // However fast: not with an eighth of it left.
        assert_eq!(stops(1100 * MB, 6 * GB, 4000 * MB), (false, false));
    }

    #[test]
    fn it_looks_more_often_the_less_is_left() {
        let piece = |free: u64| piece(at(64 * GB, free, 0, 0).host);
        assert_eq!(
            [piece(60 * GB), piece(4 * GB), piece(GB), piece(0)],
            [GB, GB / 2, 128 * MB, 16 * MB]
        );
        // (As long as a film isn't stopped, a piece is far from filling it.)
        assert!((1..1000).all(|n| piece(n * LEAST) <= n * LEAST / 4));
    }
}
