//! Minds the computer's memory while a program works with packs: a stranger's
//! pack may ask for more than there is, and a computer whose memory is full
//! stands still and ends other programs first. Work on films without packs
//! runs as it always has: it is not watched, and what it takes counts for
//! nothing.

use crate::unfinished;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};
use std::time::Duration;
use ultrafast_gpu::HostMemory;
use ultrafast_graph::pack;
use ultrafast_render::Renderer;

/// Less than this share of the memory left is too little, for a program that
/// holds `OWN` of it: it is the one to stop.
const LEFT: u64 = 16;
const OWN: u64 = 8;
/// Less than this is, for every program whose work with packs took `PART` of
/// it: ten of them fill it as well as one.
const LAST: u64 = 32;
const PART: u64 = 64;
/// So little that a film which was told to stop is no longer waited for.
const GONE: u64 = 64;
/// What work with packs may always take.
const ENOUGH: u64 = 768 << 20;
/// And the most it may, however much is free: so much and so much for each
/// pixel of its picture (8 GB at 1080p), up to the ceiling. (On a driver that
/// runs on the CPU the largest place of a real pack takes 2.5 GB at 1080p and
/// 7.8 GB at 4K.)
const BASE: u64 = 2 << 30;
const A_PIXEL: u64 = 3 << 10;
const CEILING: u64 = 16 << 30;
/// What films with packs that are done may keep in the renderer that draws the
/// next one, and at most this share of what packs may take.
const LITTLE: u64 = 1 << 30;
const SHARE: u64 = 4;
/// What the program may hold then, in megabytes, said by whoever runs it
/// (more than the ceiling or less).
const MOST_VAR: &str = "ULTRAFAST_PACK_MEMORY_MB";

/// What the program may hold while it works with packs.
static MOST: AtomicU64 = AtomicU64::new(u64::MAX);
/// Whether someone said so.
static SAID: AtomicBool = AtomicBool::new(false);
/// What it holds that work with packs did not take.
static OTHER: AtomicU64 = AtomicU64::new(0);
/// What it took and the program still held when it last ended.
static KEPT: AtomicU64 = AtomicU64::new(0);

/// What ends when a film with packs takes too much.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ends {
    Program,
    Film,
}

static WATCH: OnceLock<(Ends, fn(&str))> = OnceLock::new();

/// This program ends when a film with packs takes too much memory. `last`
/// hears why just before, to tell whoever waits for it.
pub fn end_program(last: fn(&str)) {
    if WATCH.set((Ends::Program, last)).is_ok() {
        pack::when_used(watch);
    }
}

/// The film alone ends (see [`ultrafast_gpu::halt`]), in a program that has
/// others. Only if it takes more all the same, until next to nothing is left,
/// the program does, as [`end_program`] says.
pub fn end_film(last: fn(&str)) {
    if WATCH.set((Ends::Film, last)).is_ok() {
        pack::when_used(watch);
    }
}

/// Gives the computer what was freed: the allocator keeps it for later (after
/// a film that took a lot, GBs of it).
pub fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: it gives up only what nobody uses.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// What work with packs took and this program still holds. It counts as the
/// next film's if that uses packs, so whoever has the films lets it go first.
pub fn theirs() -> u64 {
    if WATCH.get().is_none() {
        return 0;
    }
    let own = || ultrafast_gpu::held_memory().unwrap_or(0);
    match (pack::turn(), KEPT.load(Ordering::SeqCst)) {
        (Some(_), _) => own().saturating_sub(OTHER.load(Ordering::SeqCst)),
        (None, 0) => 0,
        (None, kept) => kept.min(own()),
    }
}

/// Whether that is more than `most`, or than films that are done may keep of
/// what packs may take.
pub fn more_is_kept_than(most: u64) -> bool {
    let for_packs = MOST.load(Ordering::SeqCst).saturating_sub(OTHER.load(Ordering::SeqCst));
    theirs() > most.min(for_packs / SHARE)
}

/// Whether one renderer keeps too much for its next film.
pub fn much_is_kept() -> bool {
    more_is_kept_than(LITTLE)
}

/// Lets go of some of it, as `what` does.
pub fn let_go(what: impl FnOnce()) {
    let before = ultrafast_gpu::held_memory().unwrap_or(0);
    what();
    give_back();
    let freed = before.saturating_sub(ultrafast_gpu::held_memory().unwrap_or(0));
    let kept = KEPT.load(Ordering::SeqCst);
    KEPT.store(kept.saturating_sub(freed), Ordering::SeqCst);
}

/// Lets go of all of it: what the program holds then is its own.
pub fn let_go_of_all(what: impl FnOnce()) {
    let_go(what);
    KEPT.store(0, Ordering::SeqCst);
}

/// Between two films that one renderer draws: what those with packs left in
/// it is let go, if it is much.
pub fn between_films(r: &mut Renderer) {
    if much_is_kept() {
        let_go(|| r.release_gpu());
    }
}

/// The memory as it is.
#[derive(Clone, Copy)]
struct Now {
    host: HostMemory,
    own: u64,
    /// Of `own`, what work with packs did not take.
    other: u64,
}

fn now() -> Option<Now> {
    Some(Now {
        host: ultrafast_gpu::host_memory()?,
        own: ultrafast_gpu::held_memory().unwrap_or(0),
        other: OTHER.load(Ordering::SeqCst),
    })
}

/// Work with packs begins or ends.
fn watch(begins: bool) {
    let own = ultrafast_gpu::held_memory().unwrap_or(0);
    let film = WATCH.get().is_some_and(|(ends, _)| *ends == Ends::Film);
    ultrafast_gpu::mind(begins && film);
    if !begins {
        KEPT.store(own.saturating_sub(OTHER.load(Ordering::SeqCst)), Ordering::SeqCst);
        ultrafast_gpu::go_on();
        return;
    }
    let Some(host) = ultrafast_gpu::host_memory() else { return };
    let kept = KEPT.load(Ordering::SeqCst).min(own);
    let said = std::env::var(MOST_VAR).ok().and_then(|v| v.trim().parse().ok());
    let now = Now { host, own, other: own - kept };
    ultrafast_gpu::largest_drawn(true);
    OTHER.store(now.other, Ordering::SeqCst);
    MOST.store(most(now, said), Ordering::SeqCst);
    SAID.store(said.is_some(), Ordering::SeqCst);
    if let Some(why) = too_much(now, MOST.load(Ordering::SeqCst)) {
        over(&why, now);
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("memory".into()).spawn(watching);
    });
}

/// What the program may hold: what was said, or what it holds besides and,
/// for packs, half of what is free or theirs already.
fn most(now: Now, said: Option<u64>) -> u64 {
    match said {
        Some(mb) => mb << 20,
        None => now.other + ((now.host.free + now.own - now.other) / 2).clamp(ENOUGH, CEILING),
    }
}

/// What packs may take for a picture of so many pixels (until the first is
/// drawn, as for one of 1080p).
fn for_picture(pixels: u64) -> u64 {
    let pixels = match pixels {
        0 => 1920 * 1080,
        n => n,
    };
    (BASE + A_PIXEL.saturating_mul(pixels)).min(CEILING)
}

fn watching() {
    while let Some(wait) = look() {
        std::thread::sleep(Duration::from_millis(wait));
    }
}

/// Ends what must end. How long until it looks again, in milliseconds (None:
/// the memory isn't known here).
fn look() -> Option<u64> {
    let Some(turn) = pack::turn() else {
        return Some(50);
    };
    let now = now()?;
    let mut most = MOST.load(Ordering::SeqCst);
    if !SAID.load(Ordering::SeqCst) {
        most = most.min(now.other + for_picture(ultrafast_gpu::largest_drawn(false)));
    }
    if let Some(why) = too_much(now, most) {
        // (Not what is worked on next.)
        pack::during(turn, || over(&why, now));
    }
    // (Memory fills by a few GB a second, and more if several programs fill it.)
    let near = now.own.saturating_sub(now.other) > most.saturating_sub(now.other) / 4;
    Some(match now.host.free {
        free if free < now.host.total / 8 => 4,
        free if near || free < now.host.total / 4 => 20,
        _ => 50,
    })
}

/// Why work with packs should end.
fn too_much(now: Now, most: u64) -> Option<String> {
    let gb = |b: u64| format!("{:.1} GB", b as f64 / (1u64 << 30) as f64);
    let Now { host, own, other } = now;
    if own > most {
        return Some(format!(
            "this program holds {}, and while a film uses packs it may hold {} (what it held and half of what was free when it began, or less for a \
             small picture; {MOST_VAR} says how many megabytes, if the film is meant to be this large)",
            gb(own),
            gb(most)
        ));
    }
    let theirs = own.saturating_sub(other);
    let full = host.free < host.total / LEFT && own > host.total / OWN || host.free < host.total / LAST;
    (full && theirs > host.total / PART).then(|| {
        format!(
            "this program holds {}, and only {} of the computer's {} are left",
            gb(own),
            gb(host.free),
            gb(host.total)
        )
    })
}

/// Whether a film that was told to stop is no longer waited for.
fn no_time(now: Now) -> bool {
    now.host.free < now.host.total / GONE && now.own.saturating_sub(now.other) > now.host.total / PART
}

fn over(why: &str, now: Now) {
    let Some((ends, last)) = WATCH.get() else { return };
    let said = format!(
        "stopped before the computer runs out of memory: {why}. A pack's part can be larger than it looks: draw smaller (--size), with fewer \
         --workers, or leave parts out to find the one. Nothing half-written is left behind"
    );
    match ends {
        Ends::Film if ultrafast_gpu::halted().is_none() => ultrafast_gpu::halt(&said),
        Ends::Film if !no_time(now) => {}
        _ => stop(&said, *last),
    }
}

fn stop(said: &str, last: fn(&str)) -> ! {
    // Programs this one started (ffmpeg) end with it: on their own they would
    // make a file of what they were given.
    end(&children());
    unfinished::take_away_then(|| {
        end(&children());
        eprintln!("\nError: {said}");
        last(said);
        // (At once: other threads are still asking for memory.)
        #[cfg(unix)]
        unsafe {
            libc::_exit(1)
        }
        #[cfg(not(unix))]
        std::process::exit(1)
    })
}

/// The programs this one started.
#[cfg(not(target_os = "macos"))]
fn children() -> Vec<i32> {
    let own = std::process::id().to_string();
    let parent = |dir: &std::path::Path| {
        let stat = std::fs::read_to_string(dir.join("stat")).ok()?;
        // (Its name, in brackets, may hold anything.)
        Some(stat.rsplit(')').next()?.split_whitespace().nth(1)?.to_string())
    };
    let all = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    let id = |f: &std::fs::DirEntry| f.file_name().to_string_lossy().parse::<i32>().ok();
    all.filter_map(|f| id(&f).filter(|_| parent(&f.path()).as_deref() == Some(&own)))
        .collect()
}

/// The programs this one started. (Compiled, but not run on a Mac yet.)
#[cfg(target_os = "macos")]
fn children() -> Vec<i32> {
    let mut ids = vec![0i32; 256];
    // SAFETY: as many bytes of `ids` may be written as are said.
    let n = unsafe { libc::proc_listchildpids(libc::getpid(), ids.as_mut_ptr().cast(), (ids.len() * 4) as i32) };
    ids.truncate(n.max(0) as usize);
    ids.retain(|id| *id > 0);
    ids
}

/// Ends them, and waits (not long) until they are gone.
#[cfg(unix)]
fn end(programs: &[i32]) {
    for id in programs {
        // SAFETY: a signal to a child of this process.
        unsafe { libc::kill(*id, libc::SIGKILL) };
    }
    // SAFETY: a wait for a child of this process, which may be gone already.
    let gone = |id: &i32| unsafe { libc::waitpid(*id, std::ptr::null_mut(), libc::WNOHANG) } != 0;
    for _ in 0..100 {
        if programs.iter().all(gone) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(not(unix))]
fn end(_: &[i32]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn what_it_started_ends_with_it() {
        let mut child = std::process::Command::new("sleep").arg("60").spawn().unwrap();
        let id = child.id() as i32;
        assert!(children().contains(&id));
        end(&[id]);
        assert!(!children().contains(&id));
        let _ = child.wait();
    }

    const GB: u64 = 1 << 30;

    fn at(free: u64, own: u64, other: u64) -> Now {
        let host = HostMemory { total: 48 * GB, free };
        Now { host, own, other }
    }

    #[test]
    fn packs_take_half_of_what_is_free_and_leave_the_computer_some() {
        // What it holds and half of what is free, or what was said.
        assert_eq!(most(at(20 * GB, GB, GB), None), 11 * GB);
        assert_eq!(most(at(0, GB, GB), None), GB + ENOUGH);
        assert_eq!(most(at(40 * GB, GB, GB), None), GB + CEILING);
        for said in [200, 40_000] {
            assert_eq!(most(at(20 * GB, GB, GB), Some(said)), said << 20);
        }
        assert_eq!(for_picture(1920 * 1080), for_picture(0));
        assert!(for_picture(320 * 180) < 5 * GB / 2 && for_picture(1920 * 1080) > 15 * GB / 2 && for_picture(1920 * 1080) < 8 * GB);
        assert_eq!(for_picture(3840 * 2160), CEILING);
        // What work with packs took before and it still holds raises nothing,
        // however often it begins anew; what others give back does.
        for kept in [0, 4, 8, 10] {
            assert_eq!(most(at((20 - kept) * GB, (1 + kept) * GB, GB), None), 11 * GB, "{kept}");
        }
        assert_eq!(most(at(22 * GB, GB, GB), None), 12 * GB);
        // What films without packs took is no part of it.
        assert_eq!(most(at(20 * GB, 11 * GB, 11 * GB), None), 21 * GB);
        let stops = |free: u64, own: u64, most: u64| too_much(at(free, own, GB), most);
        assert_eq!(stops(20 * GB, 15 * GB, 16 * GB), None);
        assert!(stops(19 * GB, 17 * GB, 16 * GB).unwrap().contains("it may hold 16.0 GB"));
        // Others may have filled the rest since: it stops if it holds much.
        assert!(stops(2 * GB, 15 * GB, 16 * GB).unwrap().contains("only 2.0 GB"));
        assert_eq!(stops(2 * GB, 3 * GB, 16 * GB), None, "another program filled it");
        assert_eq!(too_much(at(2 * GB, 15 * GB, 14 * GB + GB / 2), 16 * GB), None, "a film without packs filled it");
        // Nearly all of it: whoever works with packs, if that took any of it.
        assert!(stops(GB, 3 * GB, 16 * GB).unwrap().contains("only 1.0 GB"));
        assert_eq!(stops(GB, GB + GB / 2, 16 * GB), None, "it took next to nothing of it");
        assert_eq!(too_much(at(0, 15 * GB, 15 * GB), 16 * GB), None, "a film without packs took it");
        assert!(!no_time(at(GB, 15 * GB, GB)) && no_time(at(GB / 2, 15 * GB, GB)) && !no_time(at(0, 15 * GB, 15 * GB)));
        // A small computer, or a container.
        let host = HostMemory { total: 4 * GB, free: 4 * GB / 20 };
        let small = |own: u64| too_much(Now { host, own, other: 0 }, 8 * GB);
        assert!(small(3 * GB).is_some() && small(4 * GB / 10).is_none());
    }

    /// The program itself, which keeps what it took each time.
    #[cfg(target_os = "linux")]
    #[test]
    fn beginning_again_and_again_allows_no_more() {
        const MB: u64 = 1 << 20;
        let room = || ultrafast_gpu::host_memory().unwrap().free + ultrafast_gpu::held_memory().unwrap();
        // What it may hold, and what there is but for other programs: they take
        // and give back meanwhile, so just before and just after.
        let begin = || {
            let before = room();
            watch(true);
            let after = room();
            (MOST.load(Ordering::SeqCst), before.min(after), before.max(after))
        };
        let others = |least: u64, room: u64| room.saturating_sub(least) / 2 + 40 * MB;
        let mut kept = Vec::new();
        let mut take = || kept.push(std::hint::black_box(vec![1u8; (24 * MB) as usize]));
        let (first, least, _) = begin();
        for n in 1..=8 {
            // (Taken while it works with packs.)
            take();
            watch(false);
            let (now, _, room) = begin();
            assert!(now <= first + others(least, room), "{n}: {now} after {first}");
        }
        // Taken by something else, it is no part of it.
        watch(false);
        let (then, least, _) = begin();
        let other = OTHER.load(Ordering::SeqCst);
        watch(false);
        (0..8).for_each(|_| take());
        let (now, _, room) = begin();
        watch(false);
        let more = OTHER.load(Ordering::SeqCst) - other;
        assert!(more > 150 * MB && now <= then + more + others(least, room), "{now} after {then}, {more} more");
    }
}
