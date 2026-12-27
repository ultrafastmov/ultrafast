//! Minds the computer's memory while a program works with packs: a stranger's
//! pack may ask for more than there is, and a computer whose memory is full
//! stands still and ends other programs first. Work on films without packs
//! runs as it always has: it is not watched, and what it takes counts for
//! nothing. Except on a server, which draws strangers' films of every kind
//! (see [`server`]).

pub mod server;

use crate::unfinished;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};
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
/// Memory that fills this soon, at the rate it is filling, is full: more
/// programs fill it faster than any share of it would tell in time (fourteen
/// of them the last GB of 8 in 45 ms). In milliseconds; and for a film that
/// was told to stop.
const SOON: u64 = 60;
const SOONER: u64 = 15;
/// (But never with more than this share left.)
const PLENTY: u64 = 4;
/// What work with packs may always take.
const ENOUGH: u64 = 768 << 20;
/// And the most it may, however much is free.
const CEILING: u64 = 16 << 30;
/// What a worker's first frame may take, before one was drawn: so much and so
/// much for each pixel of its picture (8 GB at 1080p), up to the ceiling. (On
/// a driver that runs on the CPU the largest place of a real pack takes 2.5 GB
/// at 1080p and 7.8 GB at 4K.)
const BASE: u64 = 2 << 30;
const A_PIXEL: u64 = 3 << 10;
/// What films with packs that are done may keep in the renderer that draws the
/// next one, and at most this share of what packs may take.
const LITTLE: u64 = 1 << 30;
const SHARE: u64 = 4;
/// What the program may hold then, in megabytes, said by whoever runs it
/// (more than the ceiling or less).
const MOST_VAR: &str = "ULTRAFAST_PACK_MEMORY_MB";
/// Of what work with packs may hold, so much (in eighths) leaves room for one
/// more frame, while several workers draw (see [`room_for_a_frame`]).
const CROWDED: u64 = 7;
/// How long a worker that was asked to stop has, to let go of what it held
/// (see [`make_room`]), in milliseconds.
const ROOM_TIME: u64 = 1000;

/// What the program may hold while it works with packs.
static MOST: AtomicU64 = AtomicU64::new(u64::MAX);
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
        ultrafast_gpu::when_limited(limit);
    }
}

/// The film alone ends (see [`ultrafast_gpu::halt`]), in a program that has
/// others. Only if it takes more all the same, until next to nothing is left,
/// the program does, as [`end_program`] says.
pub fn end_film(last: fn(&str)) {
    if WATCH.set((Ends::Film, last)).is_ok() {
        pack::when_used(watch);
        ultrafast_gpu::when_limited(limit);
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
    /// How fast what is left gets less, in bytes a millisecond.
    fills: u64,
}

impl Now {
    /// Whether nothing is left in so many milliseconds, if it goes on so.
    fn full_in(&self, ms: u64) -> bool {
        self.host.free < self.fills.saturating_mul(ms)
    }

    /// The same, when not much is left.
    fn runs_out_in(&self, ms: u64) -> bool {
        self.host.free < self.host.total / PLENTY && self.full_in(ms)
    }
}

fn now(left: &mut Left) -> Option<Now> {
    let host = ultrafast_gpu::host_memory()?;
    Some(Now {
        host,
        own: ultrafast_gpu::held_memory().unwrap_or(0),
        other: OTHER.load(Ordering::SeqCst),
        fills: left.fills(Instant::now(), host.free),
    })
}

/// What was left when it last looked.
#[derive(Default)]
struct Left(VecDeque<(Instant, u64)>);

impl Left {
    /// How fast it got less over the last looks (a few of them: one alone may
    /// see a program take a lot once).
    fn fills(&mut self, at: Instant, free: u64) -> u64 {
        let old = |t: &Instant| at.duration_since(*t) > Duration::from_millis(30);
        while self.0.len() > 1 && old(&self.0[1].0) {
            self.0.pop_front();
        }
        self.0.push_back((at, free));
        let (first, was) = self.0[0];
        let ms = at.duration_since(first).as_millis() as u64;
        was.saturating_sub(free).checked_div(ms).unwrap_or(0)
    }
}

/// Work with packs begins or ends.
fn watch(begins: bool) {
    let own = ultrafast_gpu::held_memory().unwrap_or(0);
    let film = WATCH.get().is_some_and(|(ends, _)| *ends == Ends::Film);
    ultrafast_gpu::mind(begins && film);
    if !begins {
        KEPT.store(own.saturating_sub(OTHER.load(Ordering::SeqCst)), Ordering::SeqCst);
        go_on();
        return;
    }
    let Some(host) = ultrafast_gpu::host_memory() else {
        return;
    };
    let kept = KEPT.load(Ordering::SeqCst).min(own);
    let said = std::env::var(MOST_VAR).ok().and_then(|v| v.trim().parse().ok());
    let other = own - kept;
    let now = Now {
        host,
        own,
        other,
        fills: 0,
    };
    ultrafast_gpu::largest_drawn(true);
    OTHER.store(now.other, Ordering::SeqCst);
    MOST.store(most(now, said), Ordering::SeqCst);
    if let Some(why) = too_much(now, MOST.load(Ordering::SeqCst)) {
        over(&why, now);
    }
    begin_watching();
}

fn begin_watching() {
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

/// What a first frame may take, for a picture of so many pixels (until the
/// first is drawn, as for one of 1080p).
fn for_picture(pixels: u64) -> u64 {
    let pixels = match pixels {
        0 => 1920 * 1080,
        n => n,
    };
    (BASE + A_PIXEL.saturating_mul(pixels)).min(CEILING)
}

fn watching() {
    let mut left = Left::default();
    loop {
        let wait = match (pack::turn(), server::turn()) {
            (None, None) => 50,
            (packs, film) => {
                // (The memory isn't known here.)
                let Some(now) = now(&mut left) else { return };
                let waits = [
                    packs.map(|turn| look(turn, now)),
                    film.map(|turn| server::look(turn, now)),
                ];
                waits.into_iter().flatten().min().unwrap_or(50)
            }
        };
        std::thread::sleep(Duration::from_millis(wait));
    }
}

/// What the program may hold while it works with packs: what it was given.
/// (However small the picture: a long film holds more of itself.)
fn most_now() -> u64 {
    MOST.load(Ordering::SeqCst)
}

/// Ends what must end. How long until it looks again, in milliseconds.
fn look(turn: u64, now: Now) -> u64 {
    let most = most_now();
    if let Some(why) = too_much(now, most)
        && !make_room(now, most)
    {
        // (Not what is worked on next.)
        pack::during(turn, || over(&why, now));
    }
    // (Memory fills by a few GB a second, and more if several programs fill it.)
    let near = now.own.saturating_sub(now.other) > most.saturating_sub(now.other) / 4;
    match now.host.free {
        free if free < now.host.total / 8 || now.full_in(4 * SOON) => 4,
        free if near || free < now.host.total / 4 => 20,
        _ => 50,
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Why work with packs should end.
fn too_much(now: Now, most: u64) -> Option<String> {
    let Now { host, own, other, .. } = now;
    if own > most {
        return Some(format!(
            "this program holds {}, and while a film uses packs it may hold {} (what it held and half of what was free when it began; \
             {MOST_VAR} says how many MiB, if the film is meant to be this large)",
            gb(own),
            gb(most)
        ));
    }
    let theirs = own.saturating_sub(other);
    let full = host.free < host.total / LEFT && own > host.total / OWN
        || host.free < host.total / LAST
        || now.runs_out_in(SOON);
    (full && theirs > host.total / PART).then(|| {
        format!(
            "this program holds {}, and only {} of the computer's {} are left",
            gb(own),
            gb(host.free),
            gb(host.total)
        )
    })
}

/// When work with packs holds too much while several workers draw a film, one
/// of them stops instead of the program, and lets go of what it holds (see
/// [`ultrafast_gpu::stop_one`]). True while that may yet do: for a moment after
/// it was asked, while the program holds no more than a quarter over its limit
/// and the computer has room.
fn make_room(now: Now, most: u64) -> bool {
    static ASKED: Mutex<Option<Instant>> = Mutex::new(None);
    if no_time(now) || now.own > most / 4 * 5 {
        return false;
    }
    let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    if asked.is_some_and(|at| at.elapsed() < Duration::from_millis(ROOM_TIME)) {
        return true;
    }
    let stops = ultrafast_gpu::stop_one();
    if stops {
        *asked = Some(Instant::now());
    }
    stops
}

/// Workers that wait for room (see [`room_for_a_frame`]).
static WAITING: AtomicUsize = AtomicUsize::new(0);
/// The most a worker's first frame took, once one was drawn (0: none yet).
static FIRST: AtomicU64 = AtomicU64::new(0);
/// Workers that draw their first frame now.
static FIRSTS: AtomicUsize = AtomicUsize::new(0);
/// Workers that draw a frame now: let begin it, and not back for the next.
static DRAWING: AtomicUsize = AtomicUsize::new(0);
/// (So that two don't begin one on the same room.)
static BEGIN: Mutex<()> = Mutex::new(());

thread_local! {
    /// This worker has drawn a frame.
    static DREW: Cell<bool> = const { Cell::new(false) };
    /// What the program held as this worker began its first frame, while it
    /// draws it.
    static FIRST_FROM: Cell<Option<u64>> = const { Cell::new(None) };
    /// This worker draws a frame now (one of [`DRAWING`]).
    static DRAWS: Cell<bool> = const { Cell::new(false) };
}

/// This worker begins to draw a frame, or no longer draws one.
fn draws(now: bool) {
    match (DRAWS.with(|d| d.replace(now)), now) {
        (false, true) => DRAWING.fetch_add(1, Ordering::SeqCst),
        (true, false) => DRAWING.fetch_sub(1, Ordering::SeqCst),
        _ => 0,
    };
}

/// What the program holds, and may hold, while it works with packs now.
fn limit() -> Option<(u64, u64)> {
    if WATCH.get().is_none() || pack::turn().is_none() || MOST.load(Ordering::SeqCst) == u64::MAX {
        return None;
    }
    let own = ultrafast_gpu::held_memory().unwrap_or(0);
    Some((own, most_now()))
}

/// A single frame can finish between two checks by the memory watcher.
/// Check what it still holds before the caller puts the film aside.
pub fn finish_frame() {
    if let Some(turn) = pack::turn()
        && ultrafast_gpu::halted().is_none()
        && let Some(now) = now(&mut Left::default())
    {
        look(turn, now);
    }
}

/// Whether work with packs holds so much that one more frame could take it
/// over its limit.
fn crowded() -> bool {
    limit().is_some_and(|(own, most)| own > most / 8 * CROWDED)
}

/// Whether one more worker may begin its first frame: when what one took is
/// known, if as much more (for each that draws its first now, too) still
/// leaves room; before that, if no other draws its first, or there is room for
/// every worker to take half of what packs may for a picture.
fn room_for_a_first() -> bool {
    let Some((own, most)) = limit() else { return true };
    let firsts = FIRSTS.load(Ordering::SeqCst) as u64;
    match FIRST.load(Ordering::SeqCst) {
        0 => {
            let each = for_picture(ultrafast_gpu::largest_drawn(false)) / 2;
            firsts == 0 || most.saturating_sub(own) >= each.saturating_mul(ultrafast_gpu::several() as u64)
        }
        took => own + took.saturating_mul(firsts + 1) <= most / 8 * CROWDED,
    }
}

/// How many more workers may begin while others draw a film with packs: as many
/// as find room for what a first frame took.
pub fn room_for_workers() -> usize {
    let Some((own, most)) = limit() else { return usize::MAX };
    match (FIRSTS.load(Ordering::SeqCst), FIRST.load(Ordering::SeqCst)) {
        // (Not yet: one draws its first now.)
        (1.., _) => 0,
        (0, 0) => 1,
        (0, took) => ((most / 8 * CROWDED).saturating_sub(own) / took) as usize,
    }
}

/// This worker's first frame is drawn, if it drew one: what it took is known.
fn first_drawn() {
    if let Some(from) = FIRST_FROM.with(|f| f.take()) {
        let own = ultrafast_gpu::held_memory().unwrap_or(from);
        FIRST.fetch_max(own.saturating_sub(from).max(1), Ordering::SeqCst);
        FIRSTS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The workers of an export begin: what a first frame of another film took
/// says nothing of this one's (unless another export's workers draw still).
pub fn workers_begin() {
    if ultrafast_gpu::several() == 0 {
        FIRST.store(0, Ordering::SeqCst);
    }
}

/// One of several workers ends (or begins anew).
pub fn worker_ends() {
    draws(false);
    first_drawn();
    DREW.with(|d| d.set(false));
}

/// Before one of several workers draws its next frame of a film with packs.
/// Its first waits while another draws its first, so what one takes is known,
/// and then, if that much more would not fit (see [`room_for_a_first`]) beside
/// workers that draw, it stops ([`ultrafast_gpu::LEFT_ROOM`]) and leaves its
/// frames to them. Its others wait while work with packs holds nearly all it
/// may and other workers draw: it lets go of what it keeps itself (`let_go`),
/// and as the others' frames end they let go of some. One always draws. It
/// waits no longer once `stop` says so. An error too if it is the worker asked
/// to stop meanwhile (see [`make_room`]): it holds memory and draws nothing.
pub fn room_for_a_frame(let_go: impl FnOnce(), stop: impl Fn() -> bool) -> Result<(), String> {
    draws(false);
    let room = wait_for_room(let_go, stop);
    if room.is_ok() {
        draws(true);
    }
    room
}

fn wait_for_room(let_go: impl FnOnce(), stop: impl Fn() -> bool) -> Result<(), String> {
    first_drawn();
    let first = !DREW.with(|d| d.replace(true));
    if ultrafast_gpu::several() < 2 || limit().is_none() {
        return Ok(());
    }
    let room = || match first {
        true => room_for_a_first(),
        false => !crowded(),
    };
    let begin = || {
        if first {
            FIRST_FROM.with(|f| f.set(ultrafast_gpu::held_memory()));
            FIRSTS.fetch_add(1, Ordering::SeqCst);
        }
    };
    let mut begun = BEGIN.lock().unwrap_or_else(|e| e.into_inner());
    if room() {
        begin();
        return Ok(());
    }
    if !first {
        // What it keeps may be the room it needs: it looks again once that is
        // let go of, before it counts as one that waits. (Counted first, it
        // waited for a moment while about to draw, and another that found
        // every worker waiting began beside it: two frames at once, where
        // there was room for one.)
        drop(begun);
        let_go();
        give_back();
        begun = BEGIN.lock().unwrap_or_else(|e| e.into_inner());
        if room() {
            begin();
            return Ok(());
        }
    }
    // (Counted while no other begins: it found no room.)
    WAITING.fetch_add(1, Ordering::SeqCst);
    drop(begun);
    let left = |answer| {
        WAITING.fetch_sub(1, Ordering::SeqCst);
        answer
    };
    for k in 1u64.. {
        if ultrafast_gpu::stop_asked()
            && let Err(e) = ultrafast_gpu::may_go_on()
        {
            return left(Err(e.to_string()));
        }
        if stop() {
            return left(Ok(()));
        }
        begun = BEGIN.lock().unwrap_or_else(|e| e.into_inner());
        if room() {
            begin();
            return left(Ok(()));
        }
        // Nobody else draws: one goes on, the first to say so.
        let waiting = WAITING.load(Ordering::SeqCst);
        if ultrafast_gpu::several() <= waiting
            && WAITING
                .compare_exchange(waiting, waiting - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            begin();
            return Ok(());
        }
        // Others draw, and a first frame beside them doesn't fit: it leaves
        // them its frames. (Waiting for its turn instead, it began the frames
        // anew on a thread of its own, after the one before it left: and the
        // allocator keeps some of what each thread let go of for that thread.
        // Each worker in turn held more, until the last, alone, went over.)
        if first && FIRST.load(Ordering::SeqCst) > 0 && DRAWING.load(Ordering::SeqCst) > 0 {
            drop(begun);
            return left(Err(ultrafast_gpu::LEFT_ROOM.to_string()));
        }
        drop(begun);
        std::thread::sleep(Duration::from_millis(20));
        // (What others let go of shows only once it is given back.)
        if k % 10 == 0 {
            give_back();
        }
    }
    unreachable!()
}

/// Whether a film that was told to stop is no longer waited for.
fn no_time(now: Now) -> bool {
    let full = now.host.free < now.host.total / GONE || now.runs_out_in(SOONER);
    full && now.own.saturating_sub(now.other) > now.host.total / PART
}

fn over(why: &str, now: Now) {
    let Some((ends, last)) = WATCH.get() else { return };
    let said = format!(
        "stopped before the computer runs out of memory: {why}. A pack's part can be larger than it looks: draw smaller (--size), with fewer \
         --workers, or leave parts out to find the one. Nothing half-written is left behind"
    );
    match ends {
        Ends::Film if ultrafast_gpu::halted().is_none() => halt(&said),
        Ends::Film if !no_time(now) => {}
        _ => stop(&said, *last),
    }
}

/// Whatever works on a film ends as soon as it can, because of `why`.
fn halt(why: &str) {
    ultrafast_gpu::halt(why);
    ultrafast_graph::stop(true);
}

/// What is worked on next is not stopped.
fn go_on() {
    ultrafast_graph::stop(false);
    ultrafast_gpu::go_on();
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

/// The programs this one started, as the kernel lists them (looking at every
/// program there is takes some ten milliseconds).
#[cfg(not(target_os = "macos"))]
fn children() -> Vec<i32> {
    listed().unwrap_or_else(looked_for)
}

/// None if this kernel keeps no list.
#[cfg(not(target_os = "macos"))]
fn listed() -> Option<Vec<i32>> {
    let mut ids = Vec::new();
    for thread in std::fs::read_dir("/proc/self/task").ok()?.flatten() {
        match std::fs::read_to_string(thread.path().join("children")) {
            Ok(list) => ids.extend(list.split_whitespace().filter_map(|id| id.parse::<i32>().ok())),
            // (A thread may end meanwhile.)
            Err(_) if thread.path().exists() => return None,
            Err(_) => {}
        }
    }
    Some(ids)
}

#[cfg(not(target_os = "macos"))]
fn looked_for() -> Vec<i32> {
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
        // (One of them started by a thread that is gone by then.)
        let begin = || std::process::Command::new("sleep").arg("60").spawn().unwrap();
        let mut all = [begin(), std::thread::spawn(begin).join().unwrap()];
        for child in &mut all {
            let id = child.id() as i32;
            for list in [listed().unwrap(), looked_for(), children()] {
                assert!(list.contains(&id), "{id} in {list:?}");
            }
            end(&[id]);
            for list in [listed().unwrap(), looked_for(), children()] {
                assert!(!list.contains(&id), "{id} in {list:?}");
            }
            let _ = child.wait();
        }
    }

    const GB: u64 = 1 << 30;

    fn at(free: u64, own: u64, other: u64) -> Now {
        let host = HostMemory {
            total: 48 * GB,
            free,
            swap: 0,
        };
        let fills = 0;
        Now {
            host,
            own,
            other,
            fills,
        }
    }

    #[test]
    fn memory_that_fills_fast_is_full_sooner() {
        const MB: u64 = 1 << 20;
        // (As fourteen programs fill a computer of 8 GB, and as one does.)
        let stops = |free: u64, own: u64, fills: u64| {
            let host = HostMemory {
                total: 8 * GB,
                free,
                swap: 0,
            };
            let other = 60 * MB;
            let now = Now {
                host,
                own,
                other,
                fills,
            };
            (too_much(now, 4 * GB).is_some(), no_time(now))
        };
        assert_eq!(stops(1000 * MB, 500 * MB, 18 * MB), (true, false));
        assert_eq!(stops(1200 * MB, 500 * MB, 18 * MB), (false, false));
        assert_eq!(
            stops(1000 * MB, 150 * MB, 18 * MB),
            (false, false),
            "it took next to nothing of it"
        );
        assert_eq!(stops(260 * MB, 500 * MB, 18 * MB), (true, true));
        assert_eq!(stops(300 * MB, 900 * MB, 4 * MB), (false, false));
        assert_eq!(stops(230 * MB, 900 * MB, 4 * MB), (true, false), "1/32 as before");
        // However fast: not with a quarter of it left.
        assert_eq!(stops(2100 * MB, 500 * MB, 4000 * MB), (false, false));
        // Over some looks, and not from what is given back.
        let (mut left, begin) = (Left::default(), Instant::now());
        let at = |ms: u64| begin + Duration::from_millis(ms);
        assert_eq!(left.fills(at(0), 3000), 0);
        assert_eq!(left.fills(at(50), 2000), 20);
        assert_eq!(left.fills(at(70), 1000), 28);
        assert_eq!(left.fills(at(74), 900), 28);
        assert_eq!(left.fills(at(81), 900), 35, "some 30 ms at most, if it looks so often");
        assert_eq!(left.fills(at(85), 2500), 0);
        assert_eq!(left.fills(at(200), 2500), 0);
        assert_eq!(left.fills(at(250), 2000), 10);
        let mut left = Left::default();
        assert_eq!(
            [left.fills(begin, 500), left.fills(begin, 100)],
            [0, 0],
            "no time has gone by"
        );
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
        assert!(
            for_picture(320 * 180) < 5 * GB / 2
                && for_picture(1920 * 1080) > 15 * GB / 2
                && for_picture(1920 * 1080) < 8 * GB
        );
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
        assert!(
            stops(19 * GB, 17 * GB, 16 * GB)
                .unwrap()
                .contains("it may hold 16.0 GiB")
        );
        // Others may have filled the rest since: it stops if it holds much.
        assert!(stops(2 * GB, 15 * GB, 16 * GB).unwrap().contains("only 2.0 GiB"));
        assert_eq!(stops(2 * GB, 3 * GB, 16 * GB), None, "another program filled it");
        assert_eq!(
            too_much(at(2 * GB, 15 * GB, 14 * GB + GB / 2), 16 * GB),
            None,
            "a film without packs filled it"
        );
        // Nearly all of it: whoever works with packs, if that took any of it.
        assert!(stops(GB, 3 * GB, 16 * GB).unwrap().contains("only 1.0 GiB"));
        assert_eq!(stops(GB, GB + GB / 2, 16 * GB), None, "it took next to nothing of it");
        assert_eq!(
            too_much(at(0, 15 * GB, 15 * GB), 16 * GB),
            None,
            "a film without packs took it"
        );
        assert!(!no_time(at(GB, 15 * GB, GB)) && no_time(at(GB / 2, 15 * GB, GB)) && !no_time(at(0, 15 * GB, 15 * GB)));
        // A small computer, or a container.
        let host = HostMemory {
            total: 4 * GB,
            free: 4 * GB / 20,
            swap: 0,
        };
        let (other, fills) = (0, 0);
        let small = |own: u64| {
            too_much(
                Now {
                    host,
                    own,
                    other,
                    fills,
                },
                8 * GB,
            )
        };
        assert!(small(3 * GB).is_some() && small(4 * GB / 10).is_none());
    }

    /// Runs the test `name` alone in a copy of the test program, as one that
    /// reads the whole process's memory and the module's own counts must:
    /// tests beside it take and give back memory meanwhile (149.5 MB seen of
    /// 192 MB taken, as ffmpeg's test ended). True there.
    #[cfg(target_os = "linux")]
    fn alone(name: &str) -> bool {
        if std::env::var_os("ULTRAFAST_TEST_ALONE").is_some() {
            return true;
        }
        let o = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--test-threads=1", "--nocapture"])
            .env("ULTRAFAST_TEST_ALONE", "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&o.stdout) + String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{said}");
        assert!(said.contains("1 passed"), "{said}");
        false
    }

    /// Workers whose frames each take nearly all a film with packs may hold
    /// draw one at a time, each letting go of what it kept before its next
    /// frame. One between two frames, letting go, isn't one that waits: if it
    /// were, another that found every worker waiting would begin beside it.
    /// And one whose first frame can't begin beside one that draws leaves its
    /// frames to it. (Here each looks whether it was told to stop for a while,
    /// as a busy computer may keep it from going on, and a frame takes its
    /// memory only some time after it begins.)
    #[cfg(target_os = "linux")]
    #[test]
    fn workers_short_of_room_draw_one_at_a_time() {
        if !alone("memory::tests::workers_short_of_room_draw_one_at_a_time") {
            return;
        }
        const MB: usize = 1 << 20;
        // (What a frame takes goes back to the computer as it is let go of,
        // not to the threads' own heaps.)
        #[cfg(target_env = "gnu")]
        // SAFETY: a setting of the allocator, before any thread of the test.
        unsafe {
            libc::mallopt(libc::M_MMAP_THRESHOLD, MB as i32)
        };
        let _ = WATCH.set((Ends::Film, |_| {}));
        let _packs = pack::InUse::begin();
        // Room for what the program holds and one frame (32 MB), kept or
        // drawn, and not for two.
        let base = ultrafast_gpu::held_memory().unwrap();
        MOST.store((base + 16 * MB as u64) / 7 * 8, Ordering::SeqCst);
        assert!(limit().is_some());
        let (drawing, most_at_once) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (drawn, left_room) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let frame = || {
            let at_once = drawing.fetch_add(1, Ordering::SeqCst) + 1;
            most_at_once.fetch_max(at_once, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(30));
            let mut taken = Vec::new();
            for _ in 0..4 {
                taken.push(std::hint::black_box(vec![1u8; 8 * MB]));
                std::thread::sleep(Duration::from_millis(2));
            }
            drawing.fetch_sub(1, Ordering::SeqCst);
            drawn.fetch_add(1, Ordering::SeqCst);
            taken
        };
        // (As in an export, where every worker is one before any draws: each
        // makes its renderer first.)
        let all = std::sync::Barrier::new(3);
        let worker = || {
            ultrafast_gpu::one_of_several(true);
            all.wait();
            let kept = std::cell::RefCell::new(Vec::new());
            for _ in 0..4 {
                let slow = || {
                    std::thread::sleep(Duration::from_millis(25));
                    false
                };
                if let Err(e) = room_for_a_frame(|| drop(kept.take()), slow) {
                    assert_eq!(e, ultrafast_gpu::LEFT_ROOM);
                    left_room.fetch_add(1, Ordering::SeqCst);
                    break;
                }
                *kept.borrow_mut() = frame();
            }
            drop(kept);
            give_back();
            ultrafast_gpu::one_of_several(false);
            worker_ends();
        };
        workers_begin();
        let begun = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(worker);
            }
        });
        assert_eq!(most_at_once.load(Ordering::SeqCst), 1, "frames drawn at once");
        // (The first to draw draws all of its own; whoever steps down draws none.)
        let (drawn, left_room) = (drawn.load(Ordering::SeqCst), left_room.load(Ordering::SeqCst));
        assert!(
            left_room >= 1 && drawn == 4 * (3 - left_room),
            "{drawn} drawn, {left_room} left"
        );
        assert!(begun.elapsed() < Duration::from_secs(20), "{:?}", begun.elapsed());
    }

    /// The program itself, which keeps what it took each time.
    #[cfg(target_os = "linux")]
    #[test]
    fn beginning_again_and_again_allows_no_more() {
        if !alone("memory::tests::beginning_again_and_again_allows_no_more") {
            return;
        }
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
        assert!(
            more > 150 * MB && now <= then + more + others(least, room),
            "{now} after {then}, {more} more"
        );
    }
}
