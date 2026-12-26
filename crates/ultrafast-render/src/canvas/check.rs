//! Whether canvases can be drawn on a GPU with its driver.
//!
//! Their kernels are large ones, and films are drawn on all kinds of GPUs: one
//! may have no room for them, or a driver compile them wrong, crash over them or
//! give up. So a small scene with a bit of everything is drawn both ways the
//! first time a GPU and its driver meet these kernels, and what came of it is
//! written down beside the other things kept for them. Where it isn't right,
//! films are drawn layer by layer, as they were before there were canvases, and
//! so they are from the first thing on that goes wrong with canvases later.

use super::*;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU8, AtomicUsize};
use std::time::Duration;
use ultrafast_gpu::Class;

/// What the largest of the kernels need: threads in a group, and bytes those
/// share.
pub(super) const THREADS: u32 = 256;
const SHARED: u32 = 32 << 10;

/// Whether canvases can be drawn, once that is known: 1 they can, 2 they can't.
static KNOWN: AtomicU8 = AtomicU8::new(0);
/// Somebody is finding it out.
static FINDING: Mutex<()> = Mutex::new(());
/// When something else was in the way: not to be tried again before.
static NOT_BEFORE: Mutex<Option<Instant>> = Mutex::new(None);
/// Some were drawn, and where it is written down that they can be.
static USED: AtomicBool = AtomicBool::new(false);
static NOTED: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Makes a process that runs [`try_canvases`] on the GPU with this name.
static APART: Mutex<Option<fn(&str) -> Option<Command>>> = Mutex::new(None);

thread_local! {
    /// This thread draws the scene a GPU is tried with: whether kernels for it
    /// can't be built, and why.
    static TRYING: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

/// What came of trying them.
#[derive(Debug, Clone, PartialEq)]
enum Found {
    Right,
    /// Not on this GPU with its driver (`kept`: nor the next time).
    Wrong {
        why: String,
        kept: bool,
    },
    /// It took too long. (Most of the time goes into compiling the kernels, and
    /// those that are done are there the next time.)
    Slow,
    /// Something else was in the way (no memory left, say).
    Later(String),
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether this thread is finding out: whatever can be is drawn on canvases,
/// and nothing that goes wrong is said yet.
pub(super) fn trying() -> bool {
    TRYING.with_borrow(Option::is_some)
}

fn known() -> Option<bool> {
    match KNOWN.load(Relaxed) {
        0 => None,
        n => Some(n == 1),
    }
}

/// Whether it is known that they can't be drawn.
pub(super) fn never() -> bool {
    known() == Some(false)
}

/// Whether documents can be drawn on canvases on this GPU. (The first to ask
/// finds out; the others wait for it.)
pub(crate) fn works(device: &Device, kernels: &Arc<crate::kernels::Kernels>) -> Result<bool, RenderError> {
    if trying() {
        return Ok(true);
    }
    let ok = match (which(), known()) {
        (Which::None, _) => return Ok(false),
        // (Whoever asks for them gets them.)
        (Which::All, _) => return Ok(true),
        (Which::Heavy, Some(ok)) => ok,
        (Which::Heavy, None) => {
            let _one = lock(&FINDING);
            match known() {
                Some(ok) => ok,
                None if lock(&NOT_BEFORE).is_some_and(|t| Instant::now() < t) => false,
                None => find_out(device, kernels)?,
            }
        }
    };
    USED.fetch_or(ok, Relaxed);
    if ok {
        stand_in()?;
    }
    Ok(ok)
}

/// From here on films are drawn layer by layer: `why` says what is wrong with
/// canvases on this GPU.
pub(crate) fn give_up(why: &str) -> RenderError {
    if trying() {
        TRYING.set(Some(Some(why.into())));
    } else if KNOWN.swap(2, Relaxed) != 2 {
        say(why);
    }
    RenderError::NoCanvases
}

fn say(why: &str) {
    ultrafast_gpu::note(&format!(
        "large scenes are drawn layer by layer, which takes longer: {why}"
    ));
}

/// Whether the GPU gave up on something after scenes were drawn in one go
/// (what is asked of such a device fails from then on). If so, films are drawn
/// layer by layer from here on, on a new device or by a new program, and
/// whoever asks draws this one again. Says so once.
pub fn gpu_gave_up_on_canvases() -> bool {
    let so = ultrafast_gpu::gave_up() && which() == Which::Heavy && USED.swap(false, Relaxed);
    if so {
        KNOWN.store(2, Relaxed);
        if let Some(mut n) = lock(&NOTED).as_deref().and_then(Note::at) {
            n.write("no: the GPU gave up on them");
        }
    }
    so
}

/// Tests have the GPU give up on the Nth frame that is drawn on canvases
/// (`ULTRAFAST_DEBUG_GIVE_UP=N`), or its driver crash when it is tried
/// (`ULTRAFAST_DEBUG_GIVE_UP=crash`).
fn stand_in() -> Result<(), RenderError> {
    static LEFT: LazyLock<Option<AtomicUsize>> = LazyLock::new(|| {
        Some(
            std::env::var("ULTRAFAST_DEBUG_GIVE_UP")
                .ok()?
                .parse::<usize>()
                .ok()?
                .into(),
        )
    });
    if let Some(left) = &*LEFT
        && (ultrafast_gpu::gave_up() || left.fetch_sub(1, Relaxed) == 1)
    {
        ultrafast_gpu::has_given_up();
        return Err(GpuError::Execution("the device was lost".into()).into());
    }
    Ok(())
}

/// Has the scene a GPU is tried with drawn by a process of its own, which
/// `run` makes for a GPU's name (it calls [`try_canvases`], and ends with what
/// that returns): should a driver crash over it, only that one ends.
pub fn try_canvases_with(run: fn(&str) -> Option<Command>) {
    *lock(&APART) = Some(run);
}

/// Draws a small scene both ways on the GPU called `name`, says on stdout what
/// is wrong with it, and returns how the process is to end.
pub fn try_canvases(name: &str) -> i32 {
    if std::env::var("ULTRAFAST_DEBUG_GIVE_UP").is_ok_and(|v| v == "crash") {
        std::process::abort();
    }
    let found = match Device::new() {
        Ok(d) if d.traits().id != name => return OTHER,
        Ok(d) => match crate::kernels::Kernels::on_demand(d.clone()) {
            Ok(k) => draws_the_same(&d, &Arc::new(k)),
            Err(e) => Found::Later(e),
        },
        Err(e) => Found::Later(e.to_string()),
    };
    match found {
        Found::Right => 0,
        Found::Wrong { why, kept } => {
            println!("{why}");
            if kept { WRONG } else { NOW }
        }
        Found::Slow => LATER,
        Found::Later(why) => {
            println!("{why}");
            LATER
        }
    }
}

/// How such a process ends: canvases came out wrong; they can't be drawn now;
/// something else was in the way; it sees another GPU.
const WRONG: i32 = 3;
const NOW: i32 = 4;
const LATER: i32 = 5;
const OTHER: i32 = 6;

fn find_out(device: &Device, kernels: &Arc<crate::kernels::Kernels>) -> Result<bool, RenderError> {
    /// How often it is begun, where it takes too long, or the program that
    /// waited for it or the computer went down before it was over.
    const TRIES: u32 = 3;
    const PAUSE: Duration = Duration::from_secs(60);
    let traits = device.traits();
    if traits.class == Class::Small || traits.group_threads < THREADS || traits.shared_bytes < SHARED {
        // (On a small GPU one kernel over a whole scene may take longer than
        // drivers let any.)
        KNOWN.store(2, Relaxed);
        return Ok(false);
    }
    let path = Note::path(&traits.id);
    *lock(&NOTED) = path.clone();
    let mut note = path.as_deref().and_then(Note::at);
    let said = note.as_mut().map(Note::read).unwrap_or_default();
    let tries: u32 = said.strip_prefix("trying ").and_then(|n| n.parse().ok()).unwrap_or(0);
    let mut write = |s: &str| note.iter_mut().for_each(|n| n.write(s));
    let no = |why: &str| {
        KNOWN.store(2, Relaxed);
        say(why);
        format!("no: {why}")
    };
    match said.as_str() {
        "yes" => {
            KNOWN.store(1, Relaxed);
            return Ok(true);
        }
        // The one that wrote that it tries has ended without another word.
        "trying" => {
            write(&no("the driver ended the program that tried"));
            return Ok(false);
        }
        _ if tries >= TRIES => {
            write(&no("a test scene was never drawn to its end"));
            return Ok(false);
        }
        _ => {}
    }
    if let Some(why) = said.strip_prefix("no: ") {
        no(why);
        return Ok(false);
    }
    // (Halted, it says nothing of the GPU.)
    ultrafast_gpu::may_go_on()?;
    let run = (*lock(&APART)).and_then(|r| r(&traits.id));
    write(&format!("trying {}", tries + 1));
    // (The first time, every kernel is compiled.)
    let longest = Duration::from_secs(if tries == 0 { 180 } else { 60 });
    let apart = run.map_or(Ok(None), |r| in_a_process(r, longest));
    let found = match apart {
        Ok(Some(found)) => found,
        Ok(None) => {
            write("trying");
            draws_the_same(device, kernels)
        }
        Err(_) => Found::Later(String::new()),
    };
    if let Err(e) = ultrafast_gpu::may_go_on() {
        write("");
        return Err(e.into());
    }
    match found {
        Found::Right => {
            KNOWN.store(1, Relaxed);
            write("yes");
            Ok(true)
        }
        Found::Wrong { why, kept } => {
            let said = no(&why);
            write(if kept { &said } else { "" });
            Ok(false)
        }
        // (That it was tried stays written down.)
        Found::Slow => {
            no("the GPU's driver took too long over a test scene");
            Ok(false)
        }
        Found::Later(_) => {
            write("");
            *lock(&NOT_BEFORE) = Some(Instant::now() + PAUSE);
            Ok(false)
        }
    }
}

/// What such a process finds. None: there is none, or it has another GPU.
fn in_a_process(mut run: Command, longest: Duration) -> Result<Option<Found>, GpuError> {
    use std::process::Stdio;
    let Ok(mut child) = run
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Ok(None);
    };
    let began = Instant::now();
    let ended = loop {
        let halted = ultrafast_gpu::may_go_on();
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) if halted.is_ok() && began.elapsed() < longest => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                halted?;
                break None;
            }
        }
    };
    let mut why = String::new();
    let _ = child.stdout.take().map(|mut o| o.read_to_string(&mut why));
    let wrong = |why: &str, kept| Found::Wrong {
        why: why.trim().into(),
        kept,
    };
    Ok(match ended {
        None => Some(Found::Slow),
        Some(s) if crashed(s) => Some(wrong("the GPU's driver crashed over a test scene", true)),
        Some(s) => match s.code() {
            Some(0) => Some(Found::Right),
            Some(WRONG) => Some(wrong(&why, true)),
            Some(NOW) => Some(wrong(&why, false)),
            Some(OTHER) => None,
            _ => Some(Found::Later(why)),
        },
    })
}

/// Whether a process went wrong, and wasn't ended by somebody.
#[cfg(unix)]
fn crashed(status: std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    // SIGILL, SIGABRT, SIGFPE and SIGSEGV everywhere; SIGBUS on Linux and Macs.
    status.signal().is_some_and(|s| [4, 6, 8, 11, 7, 10].contains(&s))
}

#[cfg(not(unix))]
fn crashed(status: std::process::ExitStatus) -> bool {
    // (Codes like 0xC0000005.)
    status.code().is_some_and(|c| c < 0 && c as u32 != 0xC000_013A)
}

/// What is known of a GPU with its driver and these kernels, on disk. Whoever
/// has it open is the only one to find it out.
struct Note(File);

impl Note {
    fn path(gpu: &str) -> Option<PathBuf> {
        let mut h = blake3::Hasher::new();
        h.update(gpu.as_bytes());
        for (name, code) in painter::kernels(MOST_SCOPES) {
            h.update(name.as_bytes());
            h.update(code.as_bytes());
        }
        let dir = ultrafast_shaderc::cache_root()?.join("canvases");
        Some(dir.join(&h.finalize().to_hex()[..32]))
    }

    fn at(path: &Path) -> Option<Note> {
        std::fs::create_dir_all(path.parent()?).ok()?;
        let f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .ok()?;
        f.lock().ok()?;
        Some(Note(f))
    }

    fn read(&mut self) -> String {
        let mut s = String::new();
        let _ = self
            .0
            .seek(SeekFrom::Start(0))
            .and_then(|_| self.0.read_to_string(&mut s));
        s.trim().to_string()
    }

    fn write(&mut self, s: &str) {
        let _ = self.0.set_len(0);
        let _ = self
            .0
            .seek(SeekFrom::Start(0))
            .and_then(|_| self.0.write_all(s.as_bytes()));
        let _ = self.0.sync_all();
    }
}

/// Whether the scene looks the same on canvases as layer by layer.
fn draws_the_same(device: &Device, kernels: &Arc<crate::kernels::Kernels>) -> Found {
    TRYING.set(Some(None));
    let found = both_ways(device, kernels);
    let unbuilt = TRYING.take().flatten();
    match found {
        Ok(true) => Found::Right,
        Ok(false) => Found::Wrong {
            why: "a test scene came out wrong on this GPU".into(),
            kept: true,
        },
        Err(_) if ultrafast_gpu::gave_up() => Found::Wrong {
            why: "the GPU gave up on a test scene".into(),
            kept: true,
        },
        // (Anything but its driver may do better the next time.)
        Err(e) => match unbuilt {
            Some(why) => Found::Wrong {
                kept: ["pipeline creation failed", "threads in a group"]
                    .iter()
                    .any(|w| why.contains(w)),
                why,
            },
            None => Found::Later(e),
        },
    }
}

fn both_ways(device: &Device, kernels: &Arc<crate::kernels::Kernels>) -> Result<bool, String> {
    let doc = Document::from_json(&scene().to_string()).map_err(|e| e.to_string())?;
    let draw = |whole: bool, steps: bool| -> Result<Vec<u8>, String> {
        let mut r = Renderer::with_kernels(device.clone(), kernels.clone()).map_err(|e| e.to_string())?;
        r.set_whole(whole);
        r.set_canvas_steps(steps);
        let (px, report) = r.render_rgba8(&doc, AT).map_err(|e| e.to_string())?;
        match report.by_layer {
            false => Ok(px),
            true => Err("not drawn on canvases".into()),
        }
    };
    let right = draw(true, true)?;
    // (By steps, and by the painter for what those have no room for.)
    for steps in [true, false] {
        if far_off(&draw(false, steps)?, &right) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether two pictures are not the same but for the rounding of edges.
fn far_off(a: &[u8], b: &[u8]) -> bool {
    let off = a.iter().zip(b).filter(|(x, y)| x.abs_diff(**y) > 24).count();
    a.len() != b.len() || off * 500 > a.len()
}

const AT: f64 = 0.5;

/// A bit of everything a canvas holds.
fn scene() -> Value {
    let mut n = serde_json::Map::new();
    let mut add = |id: &str, op: &str, params: Value, inputs: Value| {
        n.insert(id.into(), json!({"op": op, "params": params, "inputs": inputs}));
        id.to_string()
    };
    let slide =
        |x: f64, y: f64, by: f64| json!({"keys": [{"t": 0, "v": [x - by, y]}, {"t": 1, "v": [x + by, y + by / 3.0]}]});
    let mut below = add("paper", "solid", json!({"color": "#e8dcc0"}), json!({}));
    let mut lay = |add: &mut dyn FnMut(&str, &str, Value, Value) -> String, what: &str| {
        below = add(
            &format!("on_{what}"),
            "over",
            json!({}),
            json!({"fg": what, "bg": below}),
        );
        below.clone()
    };
    add(
        "sky",
        "gradient",
        json!({"kind": "linear", "start": [0, 0], "end": [160, 40], "stops": "0:#4060a0, 1:#4060a000"}),
        json!({}),
    );
    lay(&mut add, "sky");
    // Shapes that fly and turn, solid and see-through, one a stroke, one with
    // a hole.
    for i in 0..8 {
        let (x, y) = (14.0 + 18.0 * i as f64, 20.0 + 8.0 * (i % 4) as f64);
        let color = format!(
            "#{:02x}{:02x}60{}",
            40 + 25 * i,
            210 - 20 * i,
            if i % 3 == 0 { "90" } else { "ff" }
        );
        let mut p = match i % 3 {
            0 => json!({"kind": "circle", "radius": 11, "center": [0, 0]}),
            1 => json!({"kind": "star", "radius": 13, "inner_radius": 6, "points": 5, "center": [0, 0]}),
            _ => {
                json!({"kind": "path", "d": "M-12 -9 L12 -9 L12 9 L-12 9 Z M-5 -4 L5 -4 L5 4 L-5 4 Z", "fill_rule": "evenodd"})
            }
        };
        p["color"] = json!(color);
        if i == 4 {
            p["stroke"] = json!(3);
        }
        add(&format!("shape{i}"), "path", p, json!({}));
        let turn = json!({"keys": [{"t": 0, "v": 0}, {"t": 1, "v": 60 * i}]});
        let to =
            json!({"position": slide(x, y, if i % 2 == 0 { 60.0 } else { 0.4 }), "rotation": turn, "anchor": [0, 0]});
        add(
            &format!("fly{i}"),
            "transform",
            to,
            json!({"source": format!("shape{i}")}),
        );
        lay(&mut add, &format!("fly{i}"));
    }
    // A group that is faded, in it one cut out by another, and one multiplied
    // with what is below it.
    let dot = |x: f64, y: f64, r: f64, c: &str| json!({"kind": "circle", "radius": r, "center": [x, y], "color": c});
    add("a", "path", dot(40.0, 66.0, 18.0, "#c03040"), json!({}));
    add("b", "path", dot(54.0, 70.0, 16.0, "#30a050"), json!({}));
    add("c", "path", dot(48.0, 60.0, 12.0, "#ffffff"), json!({}));
    add(
        "c_moves",
        "transform",
        json!({"position": slide(48.0, 60.0, 30.0), "anchor": [48, 60]}),
        json!({"source": "c"}),
    );
    add(
        "cut",
        "mask",
        json!({"mode": "alpha"}),
        json!({"source": "b", "matte": "c_moves"}),
    );
    add(
        "ab",
        "blend",
        json!({"mode": "multiply"}),
        json!({"fg": "cut", "bg": "a"}),
    );
    add("group", "opacity", json!({"opacity": 0.7}), json!({"source": "ab"}));
    lay(&mut add, "group");
    // Two that are mixed by a function, in a pair of their own.
    add("d", "path", dot(100.0, 64.0, 20.0, "#8060c0"), json!({}));
    add("e", "path", dot(112.0, 70.0, 18.0, "#f0c040"), json!({}));
    add(
        "pair",
        "blend",
        json!({"mode": "overlay", "opacity": 0.8}),
        json!({"fg": "e", "bg": "d"}),
    );
    add(
        "brighter",
        "adjust",
        json!({"brightness": 0.1, "saturation": 1.2}),
        json!({"source": "pair"}),
    );
    add(
        "shown",
        "mask",
        json!({"mode": "alpha_inverted"}),
        json!({"source": "brighter", "matte": "c_moves"}),
    );
    lay(&mut add, "shown");
    // A soft one, and one that is lit up.
    add("f", "path", dot(136.0, 70.0, 12.0, "#202040"), json!({}));
    add("soft", "blur", json!({"radius": 5}), json!({"source": "f"}));
    lay(&mut add, "soft");
    add("g", "path", dot(20.0, 80.0, 10.0, "#604010"), json!({}));
    let lit = lay(&mut add, "g");
    // Groups in groups, faded, cut and changed in turns, each with one thing
    // more than the one in it: the tiles in the middle have to do with all of
    // them, those around with fewer, so every painter gets some.
    let mut nest = add("core", "path", dot(80.0, 48.0, 9.0, "#d05070"), json!({}));
    for (k, color) in [
        "f0d060", "50a0c0", "a060d0", "70b050", "e08040", "4060b0", "c0c0d0", "d04090", "30a0a0",
    ]
    .into_iter()
    .enumerate()
    {
        let i = k as f64;
        let x = 80.0 + if k % 2 == 0 { -6.0 - 5.0 * i } else { 6.0 + 5.0 * i };
        let ring = dot(x, 44.0 + 4.0 * (k % 3) as f64, 7.0 + i, &format!("#{color}"));
        let ring = add(&format!("ring{k}"), "path", ring, json!({}));
        let (fg, bg) = if k % 2 == 0 { (ring, nest) } else { (nest, ring) };
        let both = add(&format!("both{k}"), "over", json!({}), json!({"fg": fg, "bg": bg}));
        let id = format!("nest{k}");
        nest = match k % 3 {
            0 => add(&id, "adjust", json!({"exposure": 0.1}), json!({"source": both})),
            1 => {
                let hole = dot(80.0, 48.0, 40.0 - 2.0 * i, "#ffffff");
                let hole = add(&format!("hole{k}"), "path", hole, json!({}));
                add(&id, "mask", json!({}), json!({"source": both, "matte": hole}))
            }
            _ => add(&id, "opacity", json!({"opacity": 0.9}), json!({"source": both})),
        };
    }
    let to = json!({"position": slide(80.0, 40.0, 20.0), "anchor": [80, 48]});
    add("nested", "transform", to, json!({"source": nest}));
    let lit = add("on_nested", "over", json!({}), json!({"fg": "nested", "bg": lit}));
    let out = add(
        "out",
        "blend",
        json!({"mode": "screen", "opacity": 0.5}),
        json!({"fg": "f", "bg": lit}),
    );
    // Plain shapes over all that, for the painters that do the least: a corner
    // of one, and on half of it two that are faded together.
    let corner = json!({"kind": "path", "d": "M141 61 L170 61 L170 99 L141 99 Z", "color": "#e0b090"});
    add("corner", "path", corner, json!({}));
    add("high", "path", dot(150.0, 70.0, 4.0, "#306090"), json!({}));
    add("low", "path", dot(152.0, 74.0, 4.0, "#903060"), json!({}));
    add("two", "over", json!({}), json!({"fg": "high", "bg": "low"}));
    add("faded", "opacity", json!({"opacity": 0.6}), json!({"source": "two"}));
    add("plain", "over", json!({}), json!({"fg": "faded", "bg": "corner"}));
    let out = add("all", "over", json!({}), json!({"fg": "plain", "bg": out}));
    json!({
        "version": 1,
        "format": {"width": 160, "height": 96, "fps": 10, "duration": 1,
            "motion_blur": {"samples": 2, "max_samples": 16, "shutter": 0.5}},
        "nodes": n,
        "output": out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scene_comes_out_right_and_what_is_wrong_is_seen() {
        let device = Device::new().unwrap();
        let kernels = Arc::new(crate::kernels::Kernels::on_demand(device.clone()).unwrap());
        assert_eq!(draws_the_same(&device, &kernels), Found::Right);
        let doc = Document::from_json(&scene().to_string()).unwrap();
        let mut r = Renderer::new_on_demand(device).unwrap();
        // Every painter that goes by steps has a part in it.
        r.count_canvas_tiles().unwrap();
        TRYING.set(Some(None));
        r.render_rgba8(&doc, AT).unwrap();
        TRYING.take();
        let tiles = r.canvases.painter.tiles(&r.device);
        let (_, stepped) = tiles.split_last().unwrap();
        assert!(!stepped.contains(&0), "{stepped:?}");
        r.set_whole(true);
        let right = r.render_rgba8(&doc, AT).unwrap().0;
        // One of two shapes gone is far off, an edge a level off is not.
        let mut less = scene();
        less["nodes"]["g"]["params"]["radius"] = json!(1);
        let less = Document::from_json(&less.to_string()).unwrap();
        assert!(far_off(&r.render_rgba8(&less, AT).unwrap().0, &right));
        let near: Vec<u8> = right.iter().map(|v| v.saturating_add(3)).collect();
        assert!(!far_off(&near, &right));
    }
}
