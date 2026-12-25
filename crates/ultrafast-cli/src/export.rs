//! `ultrafast export`: runs the export, says how it goes (on stderr, stdout
//! and in `--log`'s file) without ever waiting for anyone to read it, and
//! stops it cleanly when it is interrupted or nobody is left to read.

use anyhow::{Context, Result};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, Instant};
use ultrafast_gpu::{Device, human_bytes};
use ultrafast_live::export::{
    CANCELLED, ExportOptions, ExportReport, Keep, Workers, export_parallel, export_target, forget, prewarm,
};
use ultrafast_render::Renderer;

/// Set when the export is to stop.
static STOP: AtomicBool = AtomicBool::new(false);
/// Why: the signal, or [`UNREAD`].
static WHY: AtomicI32 = AtomicI32::new(0);
/// What was said had nowhere to go: the exit code of a closed pipe, less 128.
const UNREAD: i32 = 13;

fn stop(why: i32) {
    let _ = WHY.compare_exchange(0, why, Ordering::SeqCst, Ordering::SeqCst);
    STOP.store(true, Ordering::SeqCst);
}

/// The first Ctrl-C (or TERM, or HUP where it isn't ignored) stops the
/// export cleanly; the second, at once.
#[cfg(unix)]
fn stop_on_signals() {
    extern "C" fn caught(signal: libc::c_int) {
        if STOP.load(Ordering::SeqCst) {
            // SAFETY: async-signal-safe.
            unsafe { libc::_exit(128 + signal) };
        }
        stop(signal);
    }
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: the handler only touches atomics.
        unsafe {
            if libc::signal(signal, caught as *const () as libc::sighandler_t) == libc::SIG_IGN {
                // Started to outlive its terminal (nohup), or a background job.
                libc::signal(signal, libc::SIG_IGN);
            }
        }
    }
}

#[cfg(not(unix))]
fn stop_on_signals() {}

/// Where the export's notes go: its [`Voice`], which nothing waits for.
static NOTES: std::sync::Mutex<Option<SyncSender<Line>>> = std::sync::Mutex::new(None);

fn tell(text: &str) {
    if let Ok(tx) = NOTES.lock()
        && let Some(tx) = &*tx
    {
        let _ = tx.try_send(Line::Err(format!("ultrafast: {text}")));
    }
}

enum Line {
    Out(String),
    Err(String),
    /// Progress: to stderr, and now and then to the log.
    Progress(String),
}

/// Says lines from a thread of its own, so a reader that has stopped
/// reading holds up nothing. Progress nobody reads is dropped; a closed
/// pipe stops the export, unless there is a log.
struct Voice {
    tx: Option<SyncSender<Line>>,
    over: Receiver<()>,
}

impl Voice {
    fn new(log: Option<&Path>) -> Result<Voice> {
        let log = match log {
            Some(p) => Some(
                std::fs::File::options()
                    .create(true)
                    .append(true)
                    .open(p)
                    .with_context(|| format!("the log {}", p.display()))?,
            ),
            None => None,
        };
        let (tx, rx) = sync_channel::<Line>(64);
        let (ended, over) = sync_channel(1);
        // The log is written by a thread that never waits for a reader.
        let (log_tx, log_thread) = match log {
            Some(mut file) => {
                let (log_tx, log_rx) = std::sync::mpsc::channel::<String>();
                let t = std::thread::spawn(move || {
                    for text in log_rx {
                        let _ = writeln!(file, "{} {text}", clock());
                    }
                });
                (Some(log_tx), Some(t))
            }
            None => (None, None),
        };
        std::thread::spawn(move || {
            let (mut closed, mut logged) = (false, None::<Instant>);
            for line in rx {
                let (text, progress) = match &line {
                    Line::Progress(t) => (t, true),
                    Line::Out(t) | Line::Err(t) => (t, false),
                };
                if let Some(log) = &log_tx
                    && (!progress || logged.is_none_or(|t| t.elapsed() > Duration::from_secs(10)))
                {
                    let _ = log.send(text.clone());
                    if progress {
                        logged = Some(Instant::now());
                    }
                }
                if closed {
                    continue;
                }
                let said = match line {
                    Line::Out(t) => writeln!(std::io::stdout(), "{t}"),
                    Line::Err(t) | Line::Progress(t) => writeln!(std::io::stderr(), "{t}"),
                };
                if said.is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) {
                    closed = true;
                    if log_tx.is_none() {
                        stop(UNREAD);
                    }
                }
            }
            drop(log_tx);
            if let Some(t) = log_thread {
                let _ = t.join();
            }
            let _ = ended.send(());
        });
        if let Ok(mut notes) = NOTES.lock() {
            *notes = Some(tx.clone());
        }
        // (The GPU's notes too: one on a driver that runs on the CPU.)
        ultrafast_gpu::notes_to(Some(tell));
        Ok(Voice { tx: Some(tx), over })
    }

    fn progress(&self, text: String) {
        let _ = self.tx.as_ref().map(|tx| tx.try_send(Line::Progress(text)));
    }

    /// Says what matters: waits a moment for room, not for a reader.
    fn line(&self, line: Line) {
        let Some(tx) = &self.tx else { return };
        let mut line = line;
        for _ in 0..40 {
            match tx.try_send(line) {
                Err(std::sync::mpsc::TrySendError::Full(l)) => line = l,
                _ => return,
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn out(&self, text: impl Into<String>) {
        self.line(Line::Out(text.into()));
    }

    fn err(&self, text: impl Into<String>) {
        self.line(Line::Err(text.into()));
    }

    /// Lets what was said reach its reader, if it reads.
    fn finish(mut self) {
        drop(self.tx.take());
        ultrafast_gpu::notes_to(None);
        if let Ok(mut notes) = NOTES.lock() {
            *notes = None;
        }
        match self.over.recv_timeout(Duration::from_secs(2)) {
            Ok(()) | Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {}
        }
    }
}

/// The time of day (UTC), for the log.
fn clock() -> String {
    let s = std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Days to a date (Howard Hinnant's civil_from_days).
    let z = (s / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        s / 3600 % 24,
        s / 60 % 60,
        s % 60
    )
}

/// Exports `path` to `out`; `args` is the command (an export's, or a
/// preview's).
pub fn run(
    path: &Path,
    out: &Path,
    args: &[String],
    flag: &dyn Fn(&str) -> Option<String>,
    has: &dyn Fn(&str) -> bool,
) -> Result<()> {
    let voice = Voice::new(flag("--log").as_deref().map(Path::new))?;
    ultrafast_render::kernels::leave_threads();
    stop_on_signals();
    let done = export(path, out, args, flag, has, &voice);
    match done {
        Err(e) if e.to_string() == CANCELLED => {
            let why = WHY.load(Ordering::SeqCst);
            voice.err(match why {
                UNREAD => "export stopped: nobody reads its output any more".to_string(),
                _ => "export stopped".to_string(),
            });
            voice.finish();
            crate::jobs::end(128 + why);
            crate::leave(128 + why);
        }
        Err(_) if ultrafast_render::gpu_gave_up_on_canvases() => {
            // (Started again, it goes on from the frames it had.)
            voice.finish();
            crate::jobs::end(1);
            return Err(crate::GaveUp.into());
        }
        Err(e) => {
            // The log has it too; the process says it as it exits.
            voice.err(format!("Error: {e:#}"));
            voice.finish();
            crate::jobs::end(1);
            crate::leave(1);
        }
        Ok(()) => {
            voice.finish();
            crate::jobs::end(0);
        }
    }
    Ok(())
}

/// What a preview is, where it isn't asked for otherwise: small and quick,
/// but the whole film, with its sound.
fn small(name: &str, f: &ultrafast_graph::Format, sized: bool) -> Option<String> {
    match name {
        "--quality" => Some("draft".into()),
        "--size" if !sized && f.width.min(f.height) > 540 => Some("540p".into()),
        // (Every other frame: cuts stay where they are.)
        "--fps" if f.fps >= 48.0 => Some((f.fps / 2.0).to_string()),
        "--workers" => Some("auto".into()),
        _ => None,
    }
}

/// Work on a thread of its own, which is waited for however the function that
/// started it ends.
struct Beside(Option<std::thread::JoinHandle<()>>);

impl Beside {
    fn new(work: impl FnOnce() + Send + 'static) -> Beside {
        Beside(Some(std::thread::spawn(work)))
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            let _ = t.join();
        }
    }
}

fn export(
    path: &Path,
    out: &Path,
    args: &[String],
    flag: &dyn Fn(&str) -> Option<String>,
    has: &dyn Fn(&str) -> bool,
    voice: &Voice,
) -> Result<()> {
    let doc = std::sync::Arc::new(crate::load(path)?);
    // What is odd about it is said while the first frames are drawn.
    let _checked = Beside::new({
        let doc = doc.clone();
        move || crate::warn_params(&doc)
    });
    let format = doc.format;
    let preview = args.first().is_some_and(|a| a == "preview");
    let sized = flag("--size").or_else(|| flag("--scale")).is_some();
    let flag = &|name: &str| {
        let unless = || preview.then(|| small(name, &format, sized)).flatten();
        flag(name).or_else(unless)
    };
    // With a shot, times count from its start, and it ends where it ends.
    let shot = crate::named_shot(flag, path, &doc)?;
    let (from, to) = shot.map_or((0.0, None), |(a, b)| (a, Some(b)));
    let start: f64 = flag("--from").map(|s| s.parse()).transpose()?.unwrap_or(0.0);
    let end: Option<f64> = flag("--to").map(|s| s.parse()).transpose()?;
    let opts = ExportOptions {
        settings: crate::export_settings(flag, has)?,
        start: from + start,
        end: end.map(|t| from + t).or(to),
        deadline: None,
        cancel: Some(&STOP),
        memory_wait: crate::memory_wait(),
        // (--resume once asked for what is now always so.)
        keep: match has("--keep-parts") {
            true => Keep::Always,
            false => Keep::Unfinished,
        },
        tell: Some(tell),
    };
    // Every combination is checked before anything renders.
    let target = opts
        .settings
        .resolve(Some(out), &doc.format)
        .map_err(anyhow::Error::msg)?;
    let mut watched = crate::jobs::Watched::new(args, path, out)?;
    // The encoder's driver starts while the GPU does.
    prewarm(&target);
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    if has("--fresh") {
        forget(out).map_err(anyhow::Error::msg)?;
    }
    let workers: Workers = flag("--workers")
        .map(|s| s.parse())
        .transpose()
        .map_err(anyhow::Error::msg)?
        .unwrap_or_default();
    let mut last = Instant::now();
    let mut tick = |done: u64, total: u64| {
        if last.elapsed().as_secs_f64() > 1.0 || done == total {
            last = Instant::now();
            voice.progress(format!("  {}", watched.progress(done, total).text()));
        }
    };
    let lanes = workers.lanes(&doc, &target, &opts);
    if lanes > 1 || opts.keep == Keep::Always {
        let device = Device::with_lanes(lanes)?;
        let rep = export_parallel(&device, path, &doc, out, opts, workers, tick).map_err(anyhow::Error::msg)?;
        voice.out(format!(
            "exported {} with {} worker{}, {} readbacks -> {}",
            summary(&rep),
            rep.workers,
            if rep.workers == 1 { "" } else { "s" },
            rep.readbacks,
            out.display()
        ));
        details(voice, &rep, " (summed over workers)");
        warnings(voice, &rep);
        crate::pipelines(&device).into_iter().for_each(|l| voice.out(l));
        return Ok(());
    }
    let mut r: Renderer = crate::renderer(path)?;
    let rep = export_target(&mut r, &doc, out, target, opts, &mut tick).map_err(anyhow::Error::msg)?;
    voice.out(format!(
        "exported {}, {} readbacks -> {}",
        summary(&rep),
        rep.readbacks,
        out.display()
    ));
    details(voice, &rep, "");
    warnings(voice, &rep);
    crate::pipelines(r.device()).into_iter().for_each(|l| voice.out(l));
    Ok(())
}

/// What was found wrong with the film while it was drawn.
fn warnings(voice: &Voice, rep: &ExportReport) {
    for d in &rep.found {
        voice.err(format!("warning: node `{}`: {}", d.node, d.message));
    }
}

/// Loudness, size, memory and time, a line each.
fn details(voice: &Voice, rep: &ExportReport, note: &str) {
    if let Some(l) = &rep.loudness {
        let limited = match l.limited {
            x if x > 0.05 => format!(", peaks turned down by up to {x:.1} dB"),
            _ => String::new(),
        };
        voice.out(match l.integrated {
            Some(i) => format!("  sound {i:.1} LUFS, peaks at {:.1} dBTP{limited}", l.true_peak),
            None => "  sound: silence".to_string(),
        });
    }
    if rep.frames == 0 {
        return;
    }
    if rep.reused > 0 {
        voice.out(format!("  {} of them kept from earlier", rep.reused));
    }
    if rep.bytes > 0 {
        voice.out(format!("  {}", size(rep)));
    }
    voice.out(format!("  peak GPU memory {}", human_bytes(rep.peak_memory)));
    voice.out(format!("  {}{note}", rep.timing.summary(rep.frames)));
}

/// The file's size and bitrate, next to the one asked for.
fn size(rep: &ExportReport) -> String {
    let seconds = rep.frames as f64 / rep.target.fps.max(1e-9);
    let mbps = |bits: f64| format!("{:.1} Mbps", bits / 1e6);
    let asked = match rep.target.video {
        Some(v) => match (v.rate, v.max_bitrate) {
            (Some(ultrafast_live::output::Rate::Bitrate(b)), None) => {
                format!(" ({} asked for, on average)", mbps(b as f64))
            }
            (Some(ultrafast_live::output::Rate::Bitrate(b)), Some(m)) if m > b => {
                format!(" ({} asked for, at most {})", mbps(b as f64), mbps(m as f64))
            }
            (_, Some(m)) => format!(" (at most {} asked for)", mbps(m as f64)),
            _ => String::new(),
        },
        None => String::new(),
    };
    format!(
        "{}, {}{asked}",
        human_bytes(rep.bytes),
        mbps(rep.bytes as f64 * 8.0 / seconds)
    )
}

/// What an export wrote, in one phrase: `348 frames (1080x1920 @ 30 fps,
/// mp4 h264, standard) in 2.10 s = 166 fps`.
fn summary(rep: &ExportReport) -> String {
    let t = &rep.target;
    if t.video.is_none() {
        return format!("{} sound in {:.2} s", t.label(), rep.seconds);
    }
    format!(
        "{} frames ({}x{} @ {} fps, {}) in {:.2} s = {:.0} fps",
        rep.frames,
        t.width,
        t.height,
        (t.fps * 1000.0).round() / 1000.0,
        t.label(),
        rep.seconds,
        rep.fps
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_are_small_unless_asked_otherwise() {
        let f = |w, h, fps| ultrafast_graph::Format {
            width: w,
            height: h,
            fps,
            duration: 1.0,
            motion_blur: None,
        };
        let of = |name, f: &ultrafast_graph::Format| small(name, f, false);
        let uhd = f(3840, 2160, 60.0);
        assert_eq!(of("--size", &uhd).as_deref(), Some("540p"));
        assert_eq!(of("--fps", &uhd).as_deref(), Some("30"));
        assert_eq!(of("--quality", &uhd).as_deref(), Some("draft"));
        assert_eq!(small("--size", &uhd, true), None);
        assert_eq!(of("--fps", &f(1080, 1920, 59.94)).as_deref(), Some("29.97"));
        // One that is small is as it is.
        let sd = f(640, 360, 24.0);
        assert_eq!((of("--size", &sd), of("--fps", &sd)), (None, None));
        assert_eq!(of("--codec", &uhd), None);
    }
}
