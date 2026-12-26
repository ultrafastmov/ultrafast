//! Export: a document to a video, an animated GIF, an image sequence or
//! sound alone, in the container, codecs, quality level, size and frame
//! rate its [`Settings`] ask for (see [`crate::output`]).
//!
//! - H.264 and HEVC without alpha go through the hardware encoder with no
//!   readback. On macOS / Metal every frame is rendered on the GPU straight
//!   into the encoder's pixel buffers, a few frames in flight. On Linux and
//!   Windows with NVIDIA every frame is rendered straight into NV12 buffers
//!   shared with CUDA that NVENC encodes; `ffmpeg` only muxes the
//!   compressed stream and the sound.
//! - Everything else (ProRes, AV1, VP9, transparency, GIF, PNG and EXR
//!   sequences), and H.264 / HEVC without those encoders, is read back and
//!   piped to `ffmpeg`, which uses NVENC where it opens. Every readback is
//!   counted in the transfer stats.
//! - Sound alone is mixed and encoded without rendering a frame.

use std::collections::HashMap;
#[cfg(any(all(target_os = "macos", not(feature = "vulkan")), target_os = "linux", windows))]
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;
use ultrafast_graph::Document;
#[cfg(all(target_os = "macos", not(feature = "vulkan")))]
use ultrafast_media::Writer;
use ultrafast_render::geom::DocFonts;
use ultrafast_render::kernels::Kernels;
use ultrafast_render::{Diagnostic, Mode, Readback, RenderError, Renderer};

use crate::ffmpeg::{self, Pixels};
use crate::master::Loudness;
#[cfg(any(all(target_os = "macos", not(feature = "vulkan")), target_os = "linux", windows))]
use crate::output::Rate;
use crate::output::{Container, Settings, Target, VideoCodec};
use crate::parts::{self, Board, Short, Splits};
use crate::pieces::{self, Pieces, stem};
use crate::resume::{self, Shelf};
use crate::store;

#[derive(Debug, Clone, Copy, Default)]
pub struct ExportOptions {
    /// What to write: format, codecs, quality, size, frame rate, sound.
    pub settings: Settings,
    /// Range to export in seconds (default: the whole document).
    pub start: f64,
    pub end: Option<f64>,
    /// Give up with [`DEADLINE_PASSED`] once this passes (a caller that
    /// stops waiting); checked before every frame.
    pub deadline: Option<Instant>,
    /// Give up with [`CANCELLED`] once this is set (Ctrl-C); checked before
    /// every frame.
    pub cancel: Option<&'static AtomicBool>,
    /// How long a frame that doesn't fit in what other programs leave of
    /// the GPU waits for them to free some (default: not at all).
    pub memory_wait: std::time::Duration,
    /// Which finished parts outlive the export, for [`export_parallel`] to
    /// use again (video files).
    pub keep: Keep,
    /// Who to tell what happens on the way (going on with fewer workers);
    /// default: stderr.
    pub tell: Option<fn(&str)>,
}

/// What an export keeps beside its file (in `film.parts` by `film.mp4`) for
/// the next export of it, which uses it as far as it shows the same picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Keep {
    /// Nothing.
    #[default]
    Nothing,
    /// The frames of an export that stopped before it was done, however it
    /// did (once it has run a while).
    Unfinished,
    /// The parts of a finished one too: exporting it again renders only what
    /// changed.
    Always,
}

/// How long an export runs before what it has done is kept if it stops
/// (ULTRAFAST_KEEP_AFTER, in seconds).
fn keep_after() -> std::time::Duration {
    let s = std::env::var("ULTRAFAST_KEEP_AFTER")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|s| (0.0..1e9).contains(s));
    std::time::Duration::from_secs_f64(s.unwrap_or(10.0))
}

/// Where an export to `path` keeps what the next one may use.
pub fn parts_folder(path: &Path) -> PathBuf {
    path.with_extension("parts")
}

/// Forgets what earlier exports to `path` kept, so the next one renders
/// every frame.
pub fn forget(path: &Path) -> Result<(), String> {
    store::forget(path);
    let dir = parts_folder(path);
    if !dir.is_dir() {
        return Ok(());
    }
    let _lock = parts_lock(&dir)?;
    Scratch {
        dir: Some(dir),
        keep: true,
        _unfinished: None,
        _lock: None,
    }
    .clear();
    Ok(())
}

/// Whether an export of `t` can be in parts that are kept (a video file).
fn keeps(t: &Target) -> bool {
    t.video.is_some() && t.container != Container::Gif && !t.container.is_sequence()
}

impl ExportOptions {
    /// Default options with these settings.
    pub fn with(settings: Settings) -> Self {
        ExportOptions {
            settings,
            ..Default::default()
        }
    }
}

/// The error of an export stopped by [`ExportOptions::deadline`].
pub const DEADLINE_PASSED: &str = "deadline passed";

/// The error of an export stopped by [`ExportOptions::cancel`].
pub const CANCELLED: &str = "export cancelled";

/// Whether an export's error is the GPU running out of memory (the
/// renderer's, CUDA's or the encoder's).
pub fn is_out_of_memory(e: &str) -> bool {
    e.contains("out of GPU memory") || e.contains(ultrafast_gpu::LEFT_ROOM)
}

#[derive(Debug, Clone)]
pub struct ExportReport {
    /// Frames written (none for sound alone).
    pub frames: u64,
    pub seconds: f64,
    /// Frames rendered per second of wall time.
    pub fps: f64,
    pub readbacks: u64,
    pub timing: ExportTiming,
    /// The most GPU memory it held at once (bytes; textures and buffers).
    pub peak_memory: u64,
    /// The most workers that rendered at once.
    pub workers: usize,
    /// What the renderers found wrong with the film.
    pub found: Vec<Diagnostic>,
    /// The size of the file written (0 for a sequence).
    pub bytes: u64,
    /// Frames taken from parts kept from earlier (of `frames`).
    pub reused: u64,
    /// How loud its sound is (of a document with a `mix`; of the whole film,
    /// whatever part was exported).
    pub loudness: Option<Loudness>,
    /// What was written: container, codecs, size and frame rate.
    pub target: Target,
}

/// Where an export's wall time went, in seconds (summed over frames).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExportTiming {
    /// CPU encoding frames: planning, params, geometry, recording commands.
    pub render_cpu: f64,
    /// Of `render_cpu`, handing the GPU pieces of long frames while it was
    /// far behind: waiting for the GPU, not work.
    pub handing: f64,
    /// GPU execution of the frames (timestamp queries).
    pub gpu: f64,
    /// Waiting for frames the GPU had not finished.
    pub gpu_wait: f64,
    /// Handing frames to the encoder and taking its bitstream (on the
    /// encoder's own thread where it has one, overlapping rendering).
    pub encode: f64,
    /// Rendering blocked on an encoder thread that had fallen behind.
    pub encode_wait: f64,
    /// Waiting for decoded media and uploading decoded images (part of
    /// `render_cpu`).
    pub media_wait: f64,
    /// The images' part of `media_wait`.
    pub image_wait: f64,
    /// Bytes copied to the GPU: decoded video frames and images, data.
    pub upload_bytes: u64,
}

/// What one frame cost (`ULTRAFAST_DEBUG_FRAMES=1` prints each): the moment it
/// shows and what the renderer says of it.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
struct Costs(f64, ultrafast_render::FrameReport);

#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
impl Costs {
    fn print(&self, gpu_ms: f64) {
        if std::env::var_os("ULTRAFAST_DEBUG_FRAMES").is_none() {
            return;
        }
        let Costs(t, r) = self;
        eprintln!(
            "frame: t={t:.4} cpu {:.2} ms (plan {:.2}, handing {:.2}), submit {:.2} ms, gpu {gpu_ms:.2} ms, samples {}, kernels {}, once {}",
            r.cpu_encode_ms, r.plan_ms, r.handing_ms, r.submit_ms, r.mb_samples, r.kernels_run, r.mb_once
        );
    }
}

impl ExportTiming {
    /// One line: per-frame milliseconds of each part.
    pub fn summary(&self, frames: u64) -> String {
        let ms = |s: f64| s * 1000.0 / frames.max(1) as f64;
        format!(
            "per frame: cpu {:.1} ms (handing the gpu more {:.1} ms; media {:.1} ms, of it images {:.1} ms), gpu {:.1} ms, \
             waiting on gpu {:.1} ms, encoder {:.1} ms (waiting on it {:.1} ms), uploads {:.2} MB",
            ms(self.render_cpu),
            ms(self.handing),
            ms(self.media_wait),
            ms(self.image_wait),
            ms(self.gpu),
            ms(self.gpu_wait),
            ms(self.encode),
            ms(self.encode_wait),
            self.upload_bytes as f64 / 1e6 / frames.max(1) as f64
        )
    }

    fn add(&mut self, o: &ExportTiming) {
        self.render_cpu += o.render_cpu;
        self.handing += o.handing;
        self.gpu += o.gpu;
        self.gpu_wait += o.gpu_wait;
        self.encode += o.encode;
        self.encode_wait += o.encode_wait;
        self.media_wait += o.media_wait;
        self.image_wait += o.image_wait;
        self.upload_bytes += o.upload_bytes;
    }
}

/// The output's frames: `total` of them at `fps`, the first at frame
/// `first` of the output's own clock. Times are seconds of the document,
/// so another frame rate plays the film at the same speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clock {
    pub fps: f64,
    pub first: u64,
    pub total: u64,
}

impl Clock {
    pub fn new(fps: f64, start: f64, end: f64) -> Clock {
        let first = (start.max(0.0) * fps).round() as u64;
        let last = (end * fps).round() as u64;
        Clock {
            fps,
            first,
            total: last.saturating_sub(first),
        }
    }

    /// The frames of exporting a document of format `fmt` as `target`.
    fn of(target: &Target, fmt: &ultrafast_graph::Format, opts: &ExportOptions) -> Clock {
        let end = opts.end.unwrap_or(fmt.duration).min(fmt.duration);
        Clock::new(target.fps, opts.start, end)
    }

    /// The document time of output frame `i`.
    pub fn time(&self, i: u64) -> f64 {
        (self.first + i) as f64 / self.fps
    }

    /// Where the frames start and end, in seconds.
    pub fn span(&self) -> (f64, f64) {
        (self.time(0), self.time(self.total))
    }
}

/// The mp4 video clock for a frame rate: (timescale, ticks per frame).
/// 30 fps is 1/30000 with 1000 ticks a frame, 29.97 is 1/30000 with 1001.
#[cfg_attr(all(target_os = "macos", not(feature = "vulkan")), allow(dead_code))]
pub(crate) fn mp4_clock(fps: f64) -> (u32, u32) {
    let ntsc = fps * 1.001;
    if (ntsc - ntsc.round()).abs() < 1e-3 && (fps - fps.round()).abs() > 1e-3 {
        ((ntsc.round() * 1000.0) as u32, 1001)
    } else {
        ((fps * 1000.0).round() as u32, 1000)
    }
}

/// A frame rate as ffmpeg takes it: `30000/1001` for NTSC rates.
fn rate_arg(fps: f64) -> String {
    let (scale, ticks) = mp4_clock(fps);
    if ticks == 1001 {
        format!("{scale}/1001")
    } else {
        format!("{fps}")
    }
}

/// Exports `doc` to `path` as `opts.settings` ask (the format from the
/// extension unless they name one).
pub fn export_video(
    renderer: &mut Renderer,
    doc: &Document,
    path: &Path,
    opts: ExportOptions,
    progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    let target = opts.settings.resolve(Some(path), &doc.format)?;
    export_target(renderer, doc, path, target, opts, progress)
}

/// Starts what exporting `target` will need on a thread of its own (on
/// NVIDIA: the CUDA driver, NVENC and the CUDA context, about 130 ms), so
/// it is ready by the time the renderer is. Call before making the
/// renderer; does nothing for exports that don't use NVENC.
pub fn prewarm(target: &Target) {
    #[cfg(any(target_os = "linux", windows))]
    if may_use_nvenc(target) {
        ultrafast_media::nvenc::prewarm();
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = target;
}

/// Exports `doc` to `path` as an already resolved `target`.
pub fn export_target(
    renderer: &mut Renderer,
    doc: &Document,
    path: &Path,
    target: Target,
    opts: ExportOptions,
    progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    if opts.keep != Keep::Nothing && keeps(&target) {
        let dir = parts_folder(path);
        if opts.keep == Keep::Always || resume::left(&dir) || is_store(path, &target) {
            let (device, base) = (renderer.device().clone(), renderer.base_dir().to_path_buf());
            let set = (base.as_path(), renderer.doc_fonts());
            return export_parts(&device, set, doc, path, target, opts, Workers::Exactly(1), progress);
        }
        let own = tuned(doc, &target);
        let film = own.as_ref().unwrap_or(doc);
        let (base, gpu) = (renderer.base_dir().to_path_buf(), renderer.device().name());
        let starts = piece_starts(film, &base, &target);
        let make_keys = || resume::Keys::new(by_shot(film, &base), &base, &target, &gpu);
        let clock = Clock::of(&target, &film.format, &opts);
        let aside = Aside {
            pieces: Pieces::new(dir, clock, starts, &make_keys),
            after: keep_after(),
        };
        let run = Run {
            starts: &aside.pieces.starts,
            aside: Some(&aside),
            tuned: true,
            ..Run::file(&opts)
        };
        let out = Partial::new(path, &target);
        let done = export_target_as(renderer, film, &out.file, target, opts, progress, run)
            .map_err(final_error)
            .and_then(|r| Ok((r, out.finish()?)));
        return match done {
            Ok((mut report, bytes)) => {
                if aside.started() && holds_pieces(&target) {
                    let frames = clock.first..clock.first + clock.total;
                    let all = pieces::within(&aside.pieces.starts, &frames);
                    write_down(path, frames, all, &aside.pieces);
                }
                aside.clear();
                report.bytes = bytes;
                Ok(report)
            }
            Err(e) => {
                if aside.started() {
                    note(
                        &opts,
                        &format!(
                            "what it has done is kept in {}: the same command goes on from there",
                            aside.pieces.dir.display()
                        ),
                    );
                }
                Err(e)
            }
        };
    }
    let out = Partial::new(path, &target);
    let starts = piece_starts(doc, renderer.base_dir(), &target);
    let run = Run {
        starts: &starts,
        ..Run::file(&opts)
    };
    let mut report = export_target_as(renderer, doc, &out.file, target, opts, progress, run).map_err(final_error)?;
    report.bytes = out.finish()?;
    Ok(report)
}

/// Whether a film that is written as `target` can be a store of its pieces.
fn holds_pieces(target: &Target) -> bool {
    pieces::apply(target) && matches!(target.container, Container::Mp4 | Container::Mov)
}

/// Whether the film at `path` is one whose pieces are known.
fn is_store(path: &Path, target: &Target) -> bool {
    holds_pieces(target) && store::read(path).is_some()
}

/// Writes down what the film at `path` is made of.
fn write_down(path: &Path, frames: std::ops::Range<u64>, all: Vec<std::ops::Range<u64>>, pieces: &Pieces) {
    let keyed = all
        .into_iter()
        .map(|p| {
            let key = pieces.key(&p);
            (p, key)
        })
        .collect();
    store::write(path, frames, keyed);
}

/// Where the film's pieces start (see [`pieces::starts`]).
fn piece_starts(film: &Document, base: &Path, target: &Target) -> Vec<u64> {
    if !pieces::apply(target) {
        return Vec::new();
    }
    match film.uses_shots() {
        // (The words its shots start on.)
        true => {
            let mut d = film.clone();
            let _ = d.load_cues(base);
            pieces::starts(&d, target)
        }
        false => pieces::starts(film, target),
    }
}

/// The film as the keys of its parts see it: shot by shot where it has
/// shots, so that one that changes is rendered again alone.
pub(crate) fn by_shot<'a>(film: &'a Document, base: &Path) -> std::borrow::Cow<'a, Document> {
    if !film.uses_shots() {
        return std::borrow::Cow::Borrowed(film);
    }
    let mut d = film.clone();
    // (Words that can't be read are reported where it renders.)
    let _ = d.load_cues(base);
    std::borrow::Cow::Owned(d.with_shots().doc)
}

/// A file being written: under a name of its own (`film.partial.mp4`) until
/// it is whole, then renamed, so a file by the name asked for is always a
/// finished one, and one that was there stays until then. Taken away if it
/// is never finished. Sequences are written in place, and so are outputs
/// that aren't files (a pipe, /dev/null).
struct Partial {
    /// Where to write.
    file: PathBuf,
    /// Where it goes when it is whole (None: written in place).
    to: Option<PathBuf>,
    finished: bool,
    _unfinished: Option<crate::unfinished::Unfinished>,
}

impl Partial {
    fn new(path: &Path, target: &Target) -> Partial {
        let odd = path.metadata().is_ok_and(|m| !m.is_file());
        if target.container.is_sequence() || odd {
            return Partial {
                file: path.to_path_buf(),
                to: None,
                finished: false,
                _unfinished: None,
            };
        }
        let ext = path
            .extension()
            .map_or(target.container.name().into(), |e| e.to_string_lossy().into_owned());
        let file = path.with_extension(format!("partial.{ext}"));
        Partial {
            _unfinished: Some(crate::unfinished::Unfinished::film(&file)),
            file,
            to: Some(path.to_path_buf()),
            finished: false,
        }
    }

    /// What was written is on the disk, also if the machine stops.
    fn sync(&self) -> Result<(), String> {
        let file = std::fs::File::options().write(true).open(&self.file);
        file.and_then(|f| f.sync_data())
            .map_err(|e| format!("{}: {e}", self.file.display()))
    }

    /// The file is whole: gives it its name. Returns its size (0 where it
    /// isn't one file).
    fn finish(mut self) -> Result<u64, String> {
        self.finished = true;
        let Some(to) = &self.to else { return Ok(0) };
        std::fs::rename(&self.file, to).map_err(|e| format!("{}: {e}", to.display()))?;
        Ok(to.metadata().map_or(0, |m| m.len()))
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.finished && self.to.is_some() {
            let _ = std::fs::remove_file(&self.file);
        }
    }
}

/// What an export writes: a whole file, or one run of a parallel export
/// that is joined to the others afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Whole {
    File,
    /// A part, joined to the others as it is.
    Run,
}

/// Which encoder makes an export's parts: the first to open does, so that
/// they join.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// NVENC, into transport streams that join frame by frame.
    Nvenc,
    /// Another, into files that ffmpeg joins.
    Other,
}

/// One run of frames to write: what of the export it is, and when to stop.
#[derive(Clone, Copy)]
struct Run<'a> {
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    whole: Whole,
    /// The encoder its parts are made with, once known (None: it has none).
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    way: Option<&'a std::sync::Mutex<Option<Way>>>,
    /// Where pieces start, on the output's own clock.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    starts: &'a [u64],
    /// Where a part's pieces go.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    pieces: Option<&'a Pieces<'a>>,
    /// Where a whole file's frames are kept too, in case it stops.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    aside: Option<&'a Aside<'a>>,
    deadline: Option<Instant>,
    cancel: Option<&'static AtomicBool>,
    /// How long it waits for other programs to free an encoder.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    patience: std::time::Duration,
    /// Who to tell that it waits (see [`ExportOptions::tell`]).
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    tell: Option<fn(&str)>,
    /// The board it is a part on, and the frame it starts at there.
    board: Option<(&'a Board, u64)>,
    /// Where others find it, to help with it (None: it is its own).
    #[cfg(any(target_os = "linux", windows))]
    runs: Option<&'a nvenc::Runs>,
    /// How many more than usual may help with it, and the seconds of the
    /// processor a frame of it is thought to take because of its figures.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    more: usize,
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    posing: f64,
    /// What the workers of the export share of the GPU's memory for what they
    /// keep.
    keeps: u64,
    /// The document already has the quality level's motion blur.
    tuned: bool,
    /// Where to count the GPU time of finished frames (microseconds).
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    gpu_us: Option<&'a AtomicU64>,
}

impl<'a> Run<'a> {
    fn file(opts: &ExportOptions) -> Run<'a> {
        Run {
            whole: Whole::File,
            way: None,
            starts: &[],
            pieces: None,
            aside: None,
            deadline: opts.deadline,
            cancel: opts.cancel,
            patience: opts.memory_wait,
            tell: opts.tell,
            board: None,
            #[cfg(any(target_os = "linux", windows))]
            runs: None,
            more: 0,
            posing: 0.0,
            keeps: 0,
            tuned: false,
            gpu_us: None,
        }
    }

    /// Whether it was told to stop.
    fn stopped(&self) -> bool {
        let set = |f: Option<&AtomicBool>| f.is_some_and(|f| f.load(Ordering::Relaxed));
        set(self.cancel) || set(self.board.map(|(b, _)| &b.stop))
    }

    /// Why it has to end now, if it does.
    #[cfg(any(target_os = "linux", windows))]
    fn over(&self) -> Option<&'static str> {
        match self.deadline {
            _ if self.stopped() => Some(CANCELLED),
            Some(d) if Instant::now() >= d => Some(DEADLINE_PASSED),
            _ => None,
        }
    }

    /// Whether to go on asking for an encoder after `waited`, for `patience`
    /// at most; `said` is whether it has told so.
    #[cfg(any(target_os = "linux", windows))]
    fn waits(&self, waited: std::time::Duration, patience: std::time::Duration, said: &mut bool) -> bool {
        if waited >= patience || self.over().is_some() {
            return false;
        }
        if waited >= SAID_AFTER && !*said {
            *said = true;
            let most = patience.as_secs_f64().round();
            say(
                self.tell,
                &format!("every video encoder the GPU allows is in use: waiting for one, up to {most} s"),
            );
        }
        true
    }

    /// Whether to render the run's frame `i`, or it ends there. Asked before
    /// every frame.
    fn go_on(&self, i: u64, renderer: &mut Renderer) -> Result<bool, String> {
        self.may_draw(renderer)?;
        Ok(self.board.is_none_or(|(b, start)| b.reach(start, start + i)))
    }

    /// Whether `renderer` is to draw another frame. A look that is being
    /// drawn goes first.
    fn may_draw(&self, renderer: &mut Renderer) -> Result<(), String> {
        crate::turns::give_way();
        if let Some((board, _)) = self.board {
            // (Others come and go while it draws.)
            let active = board.active().max(1);
            renderer.set_slot_budget(self.keeps / active as u64);
            // Alone, it waits for other programs; with others of this export
            // running, it leaves the film to them.
            renderer.set_memory_wait(match active {
                1 => self.patience,
                _ => std::time::Duration::ZERO,
            });
            renderer.set_alone(active == 1);
            // One of several workers: near what a film with packs may hold, it
            // waits for the others to let go of some, keeping nothing itself.
            crate::memory::room_for_a_frame(|| renderer.drop_kept(), || self.stopped())?;
        }
        if self.stopped() {
            return Err(CANCELLED.into());
        }
        if let Some(why) = ultrafast_gpu::halted() {
            return Err(why);
        }
        match self.deadline {
            Some(d) if Instant::now() >= d => Err(DEADLINE_PASSED.into()),
            _ => Ok(()),
        }
    }
}

/// What a film written in one go keeps on the side once it has run a while:
/// its pieces, which an export goes on from.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
struct Aside<'a> {
    pieces: Pieces<'a>,
    after: std::time::Duration,
}

impl Aside<'_> {
    /// Starts keeping frames (false: another export keeps its own there, or
    /// nothing can be written).
    #[cfg(any(target_os = "linux", windows))]
    fn start(&self) -> bool {
        let p = &self.pieces;
        let begin = || {
            std::fs::create_dir_all(&p.dir).ok()?;
            let lock = parts_lock(&p.dir).ok()?;
            // (Nothing there that could be used: this is not that export.)
            resume::remove_parts(&p.dir, |_| true);
            let mut shelf = Shelf::open(&p.dir);
            shelf.begin(false, |_| String::new()).ok()?;
            p.keys.get_or_init(p.make_keys);
            Some((shelf, Some(lock)))
        };
        let held = begin();
        let mut shelf = p.shelf();
        *shelf = held;
        shelf.is_some()
    }

    fn started(&self) -> bool {
        self.pieces.shelf().is_some()
    }

    /// Takes away what was kept.
    fn clear(&self) {
        if self.started() {
            Scratch {
                dir: Some(self.pieces.dir.clone()),
                keep: true,
                _unfinished: None,
                _lock: None,
            }
            .clear();
        }
    }
}

/// `doc` with the motion blur and the raymarch samples `target`'s quality
/// level renders it with (None: as it is).
pub(crate) fn tuned(doc: &Document, target: &Target) -> Option<Document> {
    let fmt = doc.format;
    let mb = target.quality.motion_blur(fmt.motion_blur);
    let samples = Some(target.quality.raymarch_samples());
    // (A raymarch inside a component, a pack's part included, counts too.)
    let inner = doc.components.values().flat_map(|c| c.nodes.values());
    let marches = doc.nodes.values().chain(inner).any(|n| n.op == "raymarch");
    let samples = if marches && samples != Some(crate::output::Quality::Standard.raymarch_samples()) {
        samples
    } else {
        doc.raymarch_samples
    };
    if mb == fmt.motion_blur.filter(|m| m.samples > 1) && samples == doc.raymarch_samples {
        return None;
    }
    let mut d = doc.with_blur(mb);
    d.raymarch_samples = samples;
    Some(d)
}

fn export_target_as(
    renderer: &mut Renderer,
    doc: &Document,
    path: &Path,
    target: Target,
    opts: ExportOptions,
    mut progress: impl FnMut(u64, u64),
    run: Run,
) -> Result<ExportReport, String> {
    let fmt = doc.format;
    let clock = Clock::of(&target, &fmt, &opts);
    // The quality level's motion blur, on a copy of the document.
    let own = if run.tuned { None } else { tuned(doc, &target) };
    let doc = own.as_ref().unwrap_or(doc);
    if target.video.is_none() {
        return export_audio(renderer.base_dir(), doc, path, target, clock);
    }
    // Another size draws the document at that density (text, paths, blurs
    // and 3D rendered for it, not a scaled image); the renderer goes back to
    // its own size afterwards.
    let own_size = renderer.output_size();
    let size = (!target.native_size(&fmt)).then_some((target.width, target.height));
    renderer.set_output_size(size);
    if run.whole == Whole::File {
        renderer.device().reset_peak();
        renderer.set_memory_wait(opts.memory_wait);
    }
    let result = export_frames(renderer, doc, path, target, clock, opts, &mut progress, run);
    renderer.set_output_size(own_size);
    result
}

/// The picture of an export, routed to the encoder that takes it.
#[allow(clippy::too_many_arguments)]
fn export_frames(
    renderer: &mut Renderer,
    doc: &Document,
    path: &Path,
    target: Target,
    clock: Clock,
    opts: ExportOptions,
    progress: &mut dyn FnMut(u64, u64),
    run: Run,
) -> Result<ExportReport, String> {
    #[cfg(all(target_os = "macos", not(feature = "vulkan")))]
    if metal::takes(&target, &opts.settings) {
        return metal::export(renderer, doc, path, target, clock, progress, run);
    }
    #[cfg(any(target_os = "linux", windows))]
    if may_use_nvenc(&target) {
        // The others wait for the first to know which encoder it is.
        let mut way = run.way.map(|w| w.lock().unwrap_or_else(|e| e.into_inner()));
        let known = way.as_deref().copied().flatten();
        if known.is_some() {
            way = None;
        }
        if known != Some(Way::Other) {
            // (Where others of this export have one, the film is left to
            // them.)
            let others = run.board.is_some_and(|(b, _)| b.active() > 1);
            let patience = match known.is_some() && others {
                true => std::time::Duration::ZERO,
                false => run.patience,
            };
            let (since, mut said) = (Instant::now(), false);
            let opened = loop {
                match nvenc::open(renderer, &target, run.more) {
                    Err(nvenc::Error::NoneFree(_)) if run.waits(since.elapsed(), patience, &mut said) => {
                        std::thread::sleep(nvenc::ASK_AGAIN)
                    }
                    opened => break opened,
                }
            };
            if let Some(why) = run.over() {
                return Err(why.into());
            }
            match opened {
                Ok(enc) => {
                    if let Some(way) = &mut way {
                        **way = Some(Way::Nvenc);
                    }
                    drop(way);
                    return nvenc::export(renderer, enc, doc, path, target, clock, progress, run);
                }
                Err(nvenc::Error::NoneFree(e)) if known.is_some() => {
                    return Err(no_encoder(since.elapsed(), &e));
                }
                Err(nvenc::Error::Unavailable(e)) if known.is_some() => {
                    return Err(format!("{NO_ENCODER}: {e}"));
                }
                Err(nvenc::Error::NoneFree(e) | nvenc::Error::Unavailable(e)) => {
                    if let Some(way) = &mut way {
                        **way = Some(Way::Other);
                    }
                    note(
                        &opts,
                        &format!("NVENC unavailable ({e}); exporting through ffmpeg with readbacks"),
                    );
                }
                Err(nvenc::Error::Failed(e)) => return Err(e),
            }
        }
    }
    #[cfg(not(all(target_os = "macos", not(feature = "vulkan"))))]
    if let Some(way) = run.way {
        way.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(Way::Other);
    }
    export_ffmpeg(renderer, doc, path, target, clock, opts, progress, run)
}

/// Whether NVENC is there. (Where it was asked for before, as [`prewarm`] does,
/// the answer waits for its driver.)
fn has_nvenc() -> bool {
    #[cfg(any(target_os = "linux", windows))]
    return ultrafast_media::nvenc::available();
    #[cfg(not(any(target_os = "linux", windows)))]
    false
}

/// Whether NVENC may encode `target` (`ULTRAFAST_NVENC=0`: it may not).
fn may_use_nvenc(target: &Target) -> bool {
    #[cfg(any(target_os = "linux", windows))]
    return nvenc::takes(target) && std::env::var_os("ULTRAFAST_NVENC").is_none_or(|v| v != "0");
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = target;
        false
    }
}

/// The error of a part that can't be encoded as the others were.
#[cfg(any(target_os = "linux", windows))]
const NO_ENCODER: &str = "NVENC, which encodes the film's other parts, has no encoder for this one";

/// That error where every encoder is in use, and still was after `waited`.
#[cfg(any(target_os = "linux", windows))]
fn no_encoder(waited: std::time::Duration, e: &str) -> String {
    let waited = match waited.as_secs_f64().round() {
        0.0 => String::new(),
        s => format!(", and none came free in {s} s"),
    };
    format!("{NO_ENCODER}{waited}: {e}")
}

/// The error an export ends with: where every encoder is in use, what to do.
#[cfg(any(target_os = "linux", windows))]
fn final_error(e: String) -> String {
    match e.starts_with(NO_ENCODER) {
        true => format!("{e}. Run the same command again when other programs are done with some"),
        false => e,
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn final_error(e: String) -> String {
    e
}

/// A wait for an encoder that takes this long is told.
#[cfg(any(target_os = "linux", windows))]
const SAID_AFTER: std::time::Duration = std::time::Duration::from_secs(1);
/// The least an export waits for the encoder it has just let go of.
#[cfg(any(target_os = "linux", windows))]
const PATIENCE_LEAST: std::time::Duration = std::time::Duration::from_secs(2);

/// Whether a worker can't go on for now, and others or a later try may (the
/// GPU's memory or its encoder is taken).
fn is_short(e: &str) -> bool {
    #[cfg(any(target_os = "linux", windows))]
    if e.starts_with(NO_ENCODER) {
        return true;
    }
    is_out_of_memory(e)
}

/// A temporary file, taken away when nothing needs it any more, however the
/// export ends.
pub(crate) struct Temp(PathBuf);

/// A film's sound in a file of its own, and how loud it is.
struct Sound {
    wav: Temp,
    loudness: Option<Loudness>,
}

impl std::ops::Deref for Temp {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The document's sound over `from..to` seconds as a temporary 32-bit
/// float WAV beside `beside`, the file being written (None when it has no
/// sound). Beside it rather than in `$TMPDIR`, which many systems keep in
/// memory: ten minutes of sound is 230 MB.
fn audio_wav(base: &Path, doc: &Document, (from, to): (f64, f64), beside: &Path) -> Result<Option<Sound>, String> {
    let rate = ultrafast_media::audio::RATE as f64;
    let a = (from * rate).round() as usize;
    let b = (to * rate).round() as usize;
    // Only what these frames play of each source gets decoded.
    let Some(mix) = crate::audio_mix::AudioMix::from_doc_range(doc, base, Some((a, b)))? else {
        return Ok(None);
    };
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = beside_dir(beside);
    remove_dead_sound(&dir);
    let wav = Temp(dir.join(format!(
        "{SOUND}{}-{}.wav",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    )));
    write_wav_f32(&wav, &mix.render(a, b.saturating_sub(a))).map_err(|e| e.to_string())?;
    Ok(Some(Sound {
        wav,
        loudness: mix.loudness,
    }))
}

/// What the names of temporary sound files start with; the process that
/// made one follows.
const SOUND: &str = ".ultrafast-export-";

/// Takes away the sound that exports which were killed left in `dir`.
fn remove_dead_sound(dir: &Path) {
    // (Only where a process can be seen to be gone, and not at once: it may
    // be another machine's.)
    if !Path::new("/proc/self").exists() {
        return;
    }
    for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = f.file_name();
        let process = name
            .to_str()
            .and_then(|n| n.strip_prefix(SOUND)?.strip_suffix(".wav")?.split('-').next())
            .and_then(|n| n.parse::<u32>().ok());
        let old = || {
            let time = f.metadata().and_then(|m| m.modified()).ok();
            time.and_then(|t| t.elapsed().ok())
                .is_some_and(|t| t > std::time::Duration::from_secs(600))
        };
        if process.is_some_and(|p| !Path::new(&format!("/proc/{p}")).exists()) && old() {
            let _ = std::fs::remove_file(f.path());
        }
    }
}

/// The folder of `beside`, for a temporary file that goes with it: the
/// current one for a bare file name, `$TMPDIR` when the folder isn't
/// there yet.
fn beside_dir(beside: &Path) -> PathBuf {
    match beside.parent() {
        Some(d) if d.as_os_str().is_empty() => PathBuf::from("."),
        Some(d) if d.is_dir() => d.to_path_buf(),
        _ => std::env::temp_dir(),
    }
}

/// Interleaved float samples as a WAV (IEEE float, the mix's rate and
/// channels): what every encoder reads without losing bits.
fn write_wav_f32(path: &Path, samples: &[f32]) -> std::io::Result<()> {
    let ch = ultrafast_media::audio::CHANNELS as u16;
    let rate = ultrafast_media::audio::RATE;
    let data = (samples.len() * 4) as u32;
    let mut f = Vec::with_capacity(44 + data as usize);
    f.extend(b"RIFF");
    f.extend((36 + data).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(16u32.to_le_bytes());
    f.extend(3u16.to_le_bytes());
    f.extend(ch.to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * ch as u32 * 4).to_le_bytes());
    f.extend((ch * 4).to_le_bytes());
    f.extend(32u16.to_le_bytes());
    f.extend(b"data");
    f.extend(data.to_le_bytes());
    for s in samples {
        f.extend(s.to_le_bytes());
    }
    std::fs::write(path, f)
}

/// ffmpeg, in a process group of its own: Ctrl-C is for the export, which
/// then stops it (on its own it would finish a file cut short).
pub(crate) fn ffmpeg_command() -> std::process::Command {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut c = std::process::Command::new("ffmpeg");
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut c, 0);
    c
}

/// Runs ffmpeg with `args`, naming it in the error.
fn run_ffmpeg(args: &[String], what: &str) -> Result<(), String> {
    let status = ffmpeg_command()
        .args(args)
        .stdin(std::process::Stdio::null())
        .status()
        .map_err(|e| format!("ffmpeg is required to {what}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("ffmpeg ({what}) failed ({status})"))
    }
}

/// Where a sequence's sound goes: `audio.wav` in its folder.
fn sidecar_path(path: &Path, t: &Target) -> PathBuf {
    let pattern = crate::output::sequence_pattern(path, t.container);
    Path::new(&pattern).parent().unwrap_or(Path::new(".")).join("audio.wav")
}

/// Writes the document's sound beside an image sequence (as editors take
/// it), when it has some and sound wasn't turned off.
fn write_sidecar(
    base: &Path,
    doc: &Document,
    path: &Path,
    t: &Target,
    clock: Clock,
    s: &Settings,
) -> Result<(), String> {
    if s.audio == Some(false) {
        return Ok(());
    }
    let out = sidecar_path(path, t);
    let Some(Sound { wav, .. }) = audio_wav(base, doc, clock.span(), &out)? else {
        return Ok(());
    };
    let args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-y", "-i"]
        .map(String::from)
        .into_iter()
        .chain([wav.to_string_lossy().into_owned()])
        .chain(["-c:a", "pcm_s24le"].map(String::from))
        .chain([out.to_string_lossy().into_owned()])
        .collect();
    let r = run_ffmpeg(&args, "write the sequence's sound");
    drop(wav);
    r
}

/// Sound alone: the mix, encoded; nothing rendered.
fn export_audio(base: &Path, doc: &Document, path: &Path, t: Target, clock: Clock) -> Result<ExportReport, String> {
    let start = Instant::now();
    let Sound { wav, loudness } =
        audio_wav(base, doc, clock.span(), path)?.ok_or("the document has no sound to export")?;
    let mut args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-y", "-i"]
        .map(String::from)
        .to_vec();
    args.push(wav.to_string_lossy().into_owned());
    args.extend(ffmpeg::audio_args(&t));
    args.extend(ffmpeg::mux_args(&t, 0));
    args.push(path.to_string_lossy().into_owned());
    let r = run_ffmpeg(&args, "encode the sound");
    drop(wav);
    r?;
    Ok(ExportReport {
        frames: 0,
        seconds: start.elapsed().as_secs_f64(),
        fps: 0.0,
        readbacks: 0,
        timing: ExportTiming::default(),
        peak_memory: 0,
        workers: 0,
        found: Vec::new(),
        bytes: 0,
        reused: 0,
        loudness,
        target: t,
    })
}

/// Frames read back and piped to ffmpeg: every codec, any platform.
#[allow(clippy::too_many_arguments)]
fn export_ffmpeg(
    renderer: &mut Renderer,
    doc: &Document,
    path: &Path,
    t: Target,
    clock: Clock,
    opts: ExportOptions,
    progress: &mut dyn FnMut(u64, u64),
    run: Run,
) -> Result<ExportReport, String> {
    use std::io::Write;
    let v = t.video.expect("a picture");
    let pixels = Pixels::for_target(&t);
    let readback = match pixels {
        Pixels::Rgba8 => Readback::Srgb8,
        Pixels::Rgba16fSrgb => Readback::SrgbHalf,
        Pixels::Rgba16fLinear => Readback::LinearHalf,
    };
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map_err(|e| format!("ffmpeg is required to export {}: {e}", t.codec_name()))?;
    let encoder = ffmpeg::video_encoder(v.codec, &|e| ffmpeg::encoder_opens_at(e, t.width, t.height));
    let out = if t.container.is_sequence() {
        let pattern = crate::output::sequence_pattern(path, t.container);
        if let Some(dir) = Path::new(&pattern).parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        pattern
    } else {
        path.to_string_lossy().into_owned()
    };
    let sound = match t.audio {
        Some(_) => audio_wav(renderer.base_dir(), doc, clock.span(), Path::new(&out))?,
        None => None,
    };
    let loudness = sound.as_ref().and_then(|s| s.loudness);
    let wav = sound.map(|s| s.wav);
    let mut args: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixels.ffmpeg_name(),
        "-s",
        &format!("{}x{}", t.width, t.height),
        "-r",
        &rate_arg(t.fps),
        "-i",
        "-",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if let Some(wav) = &wav {
        args.extend(["-i".to_string(), wav.to_string_lossy().into_owned()]);
        args.extend(["-map", "0:v", "-map", "1:a"].map(String::from));
    }
    args.extend(ffmpeg::video_args(&t, encoder));
    if wav.is_some() {
        args.extend(ffmpeg::audio_args(&t));
    }
    args.extend(ffmpeg::mux_args(&t, clock.first));
    args.push(out);
    let mut child = ffmpeg_command()
        .args(&args)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start ffmpeg: {e}"))?;
    let prev_mode = renderer.mode();
    renderer.set_mode(Mode::Exact);
    renderer.set_sequential(true);
    let before = renderer.device().stats();
    let media0 = renderer.media_wait();
    let image0 = renderer.image_wait();
    let start = Instant::now();
    let mut stdin = child.stdin.take().unwrap();
    let mut timing = ExportTiming::default();
    // Why the frames stopped: ours (a frame that didn't render, the
    // deadline), or ffmpeg's (it stopped reading them).
    enum Stop {
        Ours(String),
        Pipe(String),
    }
    let result = (|| -> Result<(), Stop> {
        for i in 0..clock.total {
            if !run.go_on(i, renderer).map_err(Stop::Ours)? {
                break;
            }
            let c0 = Instant::now();
            let (px, report) = renderer
                .render_readback(doc, clock.time(i), readback, !v.alpha)
                .map_err(|e| Stop::Ours(e.to_string()))?;
            timing.render_cpu += c0.elapsed().as_secs_f64();
            timing.handing += report.handing_ms / 1000.0;
            Costs(clock.time(i), report).print(0.0);
            let e0 = Instant::now();
            stdin.write_all(&px).map_err(|e| Stop::Pipe(e.to_string()))?;
            timing.encode += e0.elapsed().as_secs_f64();
            progress(i + 1, clock.total);
        }
        Ok(())
    })();
    if matches!(result, Err(Stop::Ours(_))) {
        // Not a film to finish.
        let _ = child.kill();
    }
    drop(stdin);
    renderer.set_mode(prev_mode);
    renderer.set_sequential(false);
    let status = child.wait().map_err(|e| e.to_string())?;
    drop(wav);
    match (result, status.success()) {
        // ffmpeg then fails too, on the frames it never got: not its fault.
        (Err(Stop::Ours(e)), _) => return Err(e),
        (Err(Stop::Pipe(e)), true) => return Err(e),
        // A dead ffmpeg shows up first as a broken pipe: name ffmpeg instead.
        (Err(Stop::Pipe(e)), false) => return Err(format!("ffmpeg ({encoder}) failed ({status}): {e}")),
        (Ok(()), false) => return Err(format!("ffmpeg ({encoder}) failed ({status})")),
        (Ok(()), true) => {}
    }
    if t.container.is_sequence() {
        write_sidecar(renderer.base_dir(), doc, path, &t, clock, &opts.settings)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    let stats = renderer.device().stats() - before;
    timing.media_wait = renderer.media_wait() - media0;
    timing.image_wait = renderer.image_wait() - image0;
    timing.upload_bytes = stats.upload_bytes;
    Ok(ExportReport {
        frames: clock.total,
        seconds,
        fps: clock.total as f64 / seconds.max(1e-9),
        readbacks: stats.readbacks,
        timing,
        peak_memory: renderer.device().memory_peak(),
        workers: 1,
        found: renderer.diagnostics().to_vec(),
        bytes: 0,
        reused: 0,
        loudness,
        target: t,
    })
}

/// Zero-readback export through AVFoundation (macOS, Metal).
#[cfg(all(target_os = "macos", not(feature = "vulkan")))]
mod metal {
    use super::*;

    /// Frames encoded on the GPU before the CPU waits for the oldest.
    const IN_FLIGHT: usize = 3;

    /// Video frames of audio the writer is fed ahead of the video.
    const AUDIO_LEAD: u64 = 12;

    /// What the hardware writer makes: H.264 or HEVC without alpha in MP4
    /// or MOV, with AAC sound. An explicit CRF goes to ffmpeg (the writer
    /// takes a bitrate).
    pub fn takes(t: &Target, s: &Settings) -> bool {
        let Some(v) = t.video else { return false };
        matches!(v.codec, VideoCodec::H264 | VideoCodec::Hevc)
            && !v.alpha
            && matches!(t.container, Container::Mp4 | Container::Mov)
            && s.crf.is_none()
            && t.audio.is_none_or(|a| a.codec == crate::output::AudioCodec::Aac)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export(
        renderer: &mut Renderer,
        doc: &Document,
        path: &Path,
        t: Target,
        clock: Clock,
        mut progress: impl FnMut(u64, u64),
        run: Run,
    ) -> Result<ExportReport, String> {
        let v = t.video.expect("a picture");
        let codec = match v.codec {
            VideoCodec::Hevc => ultrafast_media::Codec::Hevc,
            _ => ultrafast_media::Codec::H264,
        };
        let bitrate = match v.rate {
            Some(Rate::Bitrate(b)) => b,
            _ => ffmpeg::hardware_bitrate(&t),
        };
        // Apple's encoder takes an average and no cap: it stays under it.
        let bitrate = v.max_bitrate.map_or(bitrate, |m| bitrate.min(m));
        let total = clock.total;
        let prev_mode = renderer.mode();
        renderer.set_mode(Mode::Exact);
        renderer.set_sequential(true);
        let before = renderer.device().stats();
        let media0 = renderer.media_wait();
        let image0 = renderer.image_wait();
        let start = Instant::now();
        let mix = if t.audio.is_some() {
            // Only what these frames play of each source gets decoded.
            let r = ultrafast_media::audio::RATE as f64;
            let (a, b) = clock.span();
            let span = ((a * r).round() as usize, (b * r).round() as usize);
            crate::audio_mix::AudioMix::from_doc_range(doc, renderer.base_dir(), Some(span))?
        } else {
            None
        };
        let audio_bits = t.audio.and_then(|a| a.bitrate).unwrap_or(192_000) as u32;
        let mut writer = Writer::create(
            renderer.device(),
            path,
            t.width,
            t.height,
            t.fps,
            codec,
            Some(bitrate),
            mix.is_some().then_some(audio_bits),
        )
        .map_err(|e| e.to_string())?;
        // Audio for video frame `i`, appended right after it so the writer
        // can interleave.
        let rate = ultrafast_media::audio::RATE as f64;
        let audio_for = |i: u64| -> Option<Vec<f32>> {
            let mix = mix.as_ref()?;
            let a = (clock.time(i) * rate).round() as usize;
            let b = (clock.time(i + 1) * rate).round() as usize;
            Some(mix.render(a, b - a))
        };
        let mut inflight = VecDeque::new();
        let mut timing = ExportTiming::default();
        // The writer interleaves audio and video and stops taking one while
        // the other lags, so audio is kept a little ahead of the video.
        let mut audio_next = 0u64;
        let push = |writer: &mut Writer,
                    frame: &ultrafast_media::macos::MappedFrame,
                    idx: u64,
                    audio_next: &mut u64|
         -> Result<(), String> {
            let waited = Instant::now();
            loop {
                // If video has been refused a while, let audio run further
                // ahead.
                let lead = if waited.elapsed().as_millis() > 100 {
                    total
                } else {
                    AUDIO_LEAD
                };
                while mix.is_some() && *audio_next < total && *audio_next <= idx + lead && writer.audio_ready() {
                    if let Some(pcm) = audio_for(*audio_next) {
                        writer.append_audio(&pcm).map_err(|e| e.to_string())?;
                    }
                    *audio_next += 1;
                    if *audio_next == total {
                        writer.finish_audio();
                    }
                }
                if writer.video_ready() || mix.is_none() {
                    return writer.append(frame, idx).map_err(|e| e.to_string());
                }
                if waited.elapsed().as_secs() > 20 {
                    return Err(format!(
                        "the encoder stopped taking frames (video frame {idx}, audio frame {audio_next}, audio ready {}): {}",
                        writer.audio_ready(),
                        writer.failure().unwrap_or_default()
                    ));
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        };
        let result = (|| -> Result<(), String> {
            for i in 0..total {
                if !run.go_on(i, renderer)? {
                    break;
                }
                let frame = writer.frame().map_err(|e| e.to_string())?;
                let c0 = Instant::now();
                let (sub, report) = renderer
                    .submit_frame_with(doc, clock.time(i), |o| {
                        let mut p = o.header.to_vec();
                        p.extend(o.origin);
                        // Opaque output: flatten over black.
                        p.push(1.0);
                        o.list
                            .dispatch(&o.kernels.utility("k_encode_srgb8"), &frame.texture, &[o.texture], &p);
                    })
                    .map_err(|e| e.to_string())?;
                timing.render_cpu += c0.elapsed().as_secs_f64();
                timing.handing += report.handing_ms / 1000.0;
                inflight.push_back((sub, frame, i));
                while inflight.len() >= IN_FLIGHT {
                    let (sub, frame, idx) = inflight.pop_front().unwrap();
                    let w0 = Instant::now();
                    timing.gpu += sub.wait().map_err(|e| e.to_string())?.gpu_ms / 1000.0;
                    timing.gpu_wait += w0.elapsed().as_secs_f64();
                    let e0 = Instant::now();
                    push(&mut writer, &frame, idx, &mut audio_next)?;
                    timing.encode += e0.elapsed().as_secs_f64();
                    progress(idx + 1, total);
                }
            }
            while let Some((sub, frame, idx)) = inflight.pop_front() {
                let w0 = Instant::now();
                timing.gpu += sub.wait().map_err(|e| e.to_string())?.gpu_ms / 1000.0;
                timing.gpu_wait += w0.elapsed().as_secs_f64();
                let e0 = Instant::now();
                push(&mut writer, &frame, idx, &mut audio_next)?;
                timing.encode += e0.elapsed().as_secs_f64();
                progress(idx + 1, total);
            }
            // The rest of the audio.
            while mix.is_some() && audio_next < total {
                if let Some(pcm) = audio_for(audio_next) {
                    writer.append_audio(&pcm).map_err(|e| e.to_string())?;
                }
                audio_next += 1;
            }
            Ok(())
        })();
        renderer.set_mode(prev_mode);
        renderer.set_sequential(false);
        result?;
        writer.finish().map_err(|e| e.to_string())?;
        let seconds = start.elapsed().as_secs_f64();
        let stats = renderer.device().stats() - before;
        timing.media_wait = renderer.media_wait() - media0;
        timing.image_wait = renderer.image_wait() - image0;
        timing.upload_bytes = stats.upload_bytes;
        Ok(ExportReport {
            frames: total,
            seconds,
            fps: total as f64 / seconds.max(1e-9),
            readbacks: stats.readbacks,
            timing,
            peak_memory: renderer.device().memory_peak(),
            workers: 1,
            found: renderer.diagnostics().to_vec(),
            bytes: 0,
            reused: 0,
            loudness: mix.as_ref().and_then(|m| m.loudness),
            target: t,
        })
    }
}

/// Zero-readback export through NVENC (Linux and Windows, NVIDIA).
#[cfg(any(target_os = "linux", windows))]
mod nvenc {
    use super::*;
    use crate::ahead::{self, Ahead};
    use crate::mux::{Mux, stream_of, time_of};
    use crate::pieces::Writer;
    use crate::together::{Begun, Ends, Frames, Next, Pace};
    use ultrafast_gpu::{Bindings, Buffer, BufferBinding, Submitted};
    use ultrafast_media::EncodeRate;
    use ultrafast_media::nvenc::Encoder;

    pub enum Error {
        /// No encoder could be opened (no NVIDIA driver, no NVENC, no
        /// external memory): the caller falls back.
        Unavailable(String),
        /// Programs have every encoder the GPU allows.
        NoneFree(String),
        Failed(String),
    }

    pub use ultrafast_media::nvenc::ASK_AGAIN;

    /// What NVENC makes here: H.264 or HEVC without alpha, in MP4, MOV or
    /// Matroska.
    pub fn takes(t: &Target) -> bool {
        let Some(v) = t.video else { return false };
        matches!(v.codec, VideoCodec::H264 | VideoCodec::Hevc)
            && !v.alpha
            && matches!(t.container, Container::Mp4 | Container::Mov | Container::Mkv)
    }

    /// Frames rendered ahead of the encoder (one NV12 buffer each);
    /// ULTRAFAST_IN_FLIGHT overrides.
    fn in_flight() -> usize {
        std::env::var("ULTRAFAST_IN_FLIGHT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 16)
    }
    /// Finished frames queued for the encoder thread.
    const QUEUED: usize = 2;

    /// The fewest seconds a worker saves who begins to help with a run: where it
    /// was asked for, and where nobody said how many.
    pub const COMES_ASKED: f64 = 0.25;
    pub const COMES: f64 = 1.0;

    /// The most who help with a run where there are no more places than usual.
    const HELPERS: usize = 3;

    /// How many frames apart to ask whether the GPU has room for one more
    /// encoder.
    const ROOM_EVERY: u64 = 32;

    /// How much finer H.264 key frames are coded than the rate control
    /// would. Without B-frames NVENC codes a key frame hardly finer than
    /// the frames after it, so a film opened soft and filled in over half a
    /// second (its first frame 3.8 KB at 1080p, against 16 KB with
    /// B-frames and 33 KB from libx264, and faint lines on a pale ground
    /// gone): 3 QP is about libx264's weighting (its ipratio of 1.4).
    const KEY_QP_DELTA: i8 = -3;

    /// The quality level as NVENC's rate control: constant quality on
    /// libx264's CRF scale (see [`ffmpeg::nvenc_cq`]), capped at the
    /// level's bits per pixel, or the asked bitrate; P1, P4, P5 or P7; a
    /// key frame every 250 frames, as libx264 makes them; a full-resolution
    /// first pass for masters. B-frames for HEVC only (see
    /// [`ffmpeg::nvenc_b_frames`]).
    fn rate(t: &Target) -> EncodeRate {
        let codec = t.codec().unwrap_or(VideoCodec::H264);
        let (bitrate, quality) = match t.video.and_then(|v| v.rate) {
            Some(Rate::Bitrate(b)) => (b, None),
            Some(Rate::Crf(c)) => (ffmpeg::hardware_bitrate(t), Some(ffmpeg::nvenc_cq(codec, c))),
            None => (ffmpeg::hardware_bitrate(t), None),
        };
        EncodeRate {
            bitrate,
            quality,
            cap: t.video.and_then(|v| v.max_bitrate),
            preset: [1, 4, 5, 7][t.quality as usize],
            multipass: t.quality == crate::output::Quality::Master,
            b_frames: ffmpeg::nvenc_b_frames(codec),
            gop: ffmpeg::GOP,
            key_qp_delta: if codec == VideoCodec::H264 { KEY_QP_DELTA } else { 0 },
        }
    }

    /// Frames of a run that are under way at a time, where `more` than usual may
    /// draw it.
    fn places(more: usize) -> usize {
        in_flight() + QUEUED + 1 + more
    }

    /// Opens the encoder for `t`, with its input buffers. `more`: see [`places`].
    pub fn open(renderer: &Renderer, t: &Target, more: usize) -> Result<Encoder, Error> {
        let codec = match t.codec() {
            Some(VideoCodec::Hevc) => ultrafast_media::Codec::Hevc,
            _ => ultrafast_media::Codec::H264,
        };
        let rate = rate(t);
        // Input buffers: frames on the GPU, queued, being handed over, and
        // held by the encoder until their bitstream is read.
        let slots = places(more) + ultrafast_media::nvenc::frames_held(&rate);
        Encoder::new(renderer.device(), t.width, t.height, t.fps, codec, rate, slots).map_err(|e| {
            // A full GPU is no reason to encode another way.
            if is_out_of_memory(&e) {
                Error::Failed(e)
            } else if ultrafast_media::nvenc::none_free(&e) {
                Error::NoneFree(e)
            } else {
                Error::Unavailable(e)
            }
        })
    }

    /// A frame's access unit, and when it is shown.
    struct Unit {
        data: Vec<u8>,
        shown: u64,
        key: bool,
    }

    /// A whole film's frames on the side (see [`Aside`]): held in memory
    /// until the export has run a while, then in files.
    enum Held<'a> {
        Waiting(Vec<Unit>, usize),
        /// The files are being started, with the frames until then.
        Starting(Vec<Unit>, std::sync::mpsc::Receiver<Held<'a>>),
        Kept(Box<Writer<'a, 'a>>),
        Off,
    }

    impl<'a> Held<'a> {
        /// Frames held for longer than this don't wait for the time.
        const MOST: usize = 256 << 20;

        fn write<'s>(
            &mut self,
            unit: Unit,
            since: Instant,
            aside: &'a Aside<'a>,
            stream: crate::ts::Stream,
            scope: &'s std::thread::Scope<'s, '_>,
        ) where
            'a: 's,
        {
            *self = match std::mem::replace(self, Held::Off) {
                Held::Waiting(mut units, bytes) => {
                    let bytes = bytes + unit.data.len();
                    units.push(unit);
                    if since.elapsed() < aside.after && bytes < Self::MOST {
                        Held::Waiting(units, bytes)
                    } else {
                        // The film's keys take a moment, and so do files on
                        // the disk: not on this thread.
                        let (tx, rx) = std::sync::mpsc::sync_channel(1);
                        scope.spawn(move || {
                            let files = aside.start().then(|| Held::files(aside, stream)).flatten();
                            let _ = tx.send(Held::put(files, units));
                        });
                        Held::Starting(Vec::new(), rx)
                    }
                }
                Held::Starting(mut units, rx) => {
                    units.push(unit);
                    match rx.try_recv() {
                        Err(std::sync::mpsc::TryRecvError::Empty) => Held::Starting(units, rx),
                        Ok(Held::Kept(files)) => Held::put(Some(files), units),
                        _ => Held::Off,
                    }
                }
                Held::Kept(files) => Held::put(Some(files), vec![unit]),
                Held::Off => Held::Off,
            };
        }

        fn files(aside: &'a Aside<'a>, stream: crate::ts::Stream) -> Option<Box<Writer<'a, 'a>>> {
            let c = aside.pieces.clock;
            let film = c.first..c.first + c.total;
            Writer::start(&aside.pieces, film, stream).ok().map(Box::new)
        }

        /// (A disk that can't keep them doesn't stop the film.)
        fn put(files: Option<Box<Writer<'a, 'a>>>, units: Vec<Unit>) -> Held<'a> {
            let Some(mut files) = files else { return Held::Off };
            for u in units {
                if files.write(&u.data, u.shown, u.key).is_err() {
                    return Held::Off;
                }
            }
            Held::Kept(files)
        }

        /// The frames have stopped coming: all are in files. They were the
        /// film's last, or it `stopped` before.
        fn finish(self, stopped: bool) {
            let held = match self {
                Held::Starting(units, rx) => match rx.recv() {
                    Ok(Held::Kept(files)) => Held::put(Some(files), units),
                    _ => Held::Off,
                },
                held => held,
            };
            if let Held::Kept(mut files) = held {
                let _ = match stopped {
                    true => files.stop(),
                    false => files.flush(),
                };
            }
        }
    }

    /// Where the encoder's frames go.
    enum Sink<'a> {
        /// The film's file.
        File(Mux),
        /// The files of a part's pieces.
        Part(Box<Writer<'a, 'a>>),
    }

    impl Sink<'_> {
        /// Takes the next unit, shown as frame `shown`, and decoded as frame
        /// `decoded`.
        fn write(&mut self, data: &[u8], shown: u64, decoded: u64, fps: f64, key: bool) -> Result<(), String> {
            match self {
                Sink::File(mux) => mux.write(data, time_of(shown, fps), time_of(decoded, fps), key),
                Sink::Part(files) => files.write(data, shown, key).map_err(|e| format!("the part: {e}")),
            }
        }
    }

    /// A run that is being drawn, for others to help with: when each of its
    /// frames is, how large it is drawn, and where it goes.
    pub struct Open {
        frames: Frames,
        /// The frame it starts at on the board.
        start: u64,
        clock: Clock,
        since: Instant,
        pace: std::sync::Mutex<Pace>,
        size: Option<(u32, u32)>,
        /// The encoder's input buffers, which frames take in turn, and the
        /// size of a picture in them.
        bufs: Vec<Buffer>,
        pitch: u32,
        rows: u32,
    }

    impl Open {
        fn pace(&self) -> std::sync::MutexGuard<'_, Pace> {
            self.pace.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// How many seconds sooner it is done if one more draws who has drawn none
        /// of the film.
        fn sooner(&self) -> f64 {
            self.frames
                .room()
                .map_or(0.0, |(left, draw)| self.pace().sooner(left, draw))
        }
    }

    /// The runs of an export that are being drawn.
    #[derive(Default)]
    pub struct Runs(std::sync::Mutex<Vec<std::sync::Arc<Open>>>);

    impl Runs {
        fn lock(&self) -> std::sync::MutexGuard<'_, Vec<std::sync::Arc<Open>>> {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// The one that `each` says most of, if that is `least` or more.
        fn first_by(&self, least: f64, each: impl Fn(&Open) -> f64) -> Option<std::sync::Arc<Open>> {
            let all = self.lock().iter().map(|r| (each(r), r.clone())).collect::<Vec<_>>();
            let most = all.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
            (most.0 >= least).then_some(most.1)
        }

        /// The one that is done soonest for one more who draws, of those that
        /// take a while.
        fn longest(&self) -> Option<std::sync::Arc<Open>> {
            self.first_by(0.1, |r| {
                let each = r.since.elapsed().as_secs_f64() / r.frames.begun().max(1) as f64;
                r.frames.share().map_or(0.0, |frames| frames * each)
            })
        }

        /// The one that a worker who has drawn none of the film helps most, if
        /// that is `least` seconds or more.
        fn worth(&self, least: f64) -> Option<std::sync::Arc<Open>> {
            self.first_by(least, Open::sooner)
        }

        /// Whether there is one.
        pub fn are_long(&self, least: f64) -> bool {
            self.worth(least).is_some()
        }
    }

    /// Draws `doc` at the time `t` into `to`, for the encoder.
    fn draw(
        renderer: &mut Renderer,
        doc: &Document,
        t: f64,
        to: &Buffer,
        (pitch, rows): (u32, u32),
    ) -> Result<(Submitted, Costs), String> {
        let kernel = renderer.kernels().utility("k_encode_nv12");
        let (sub, report) = renderer
            .submit_frame_with(doc, t, |o| {
                let mut p = o.header.to_vec();
                p.extend(o.origin);
                p.extend([1.0, pitch as f32, rows as f32]);
                let buffers = [BufferBinding::Buffer(to)];
                o.list.dispatch_ex(
                    &kernel,
                    o.texture,
                    &[o.texture],
                    &p,
                    Bindings {
                        buffers: &buffers,
                        grid: Some((pitch / 4, rows / 2)),
                        threadgroup: None,
                        ..Default::default()
                    },
                );
            })
            .map_err(|e| e.to_string())?;
        Ok((sub, Costs(t, report)))
    }

    /// A worker with nothing left to take draws frames of the run on `board`
    /// that takes longest yet, as long as it has any, one at a time: `may` says
    /// before each whether to go on. One that has no `renderer` yet `comes`, and
    /// gets one, where that saves `least` seconds. (False: there was nothing to
    /// help with.)
    #[allow(clippy::too_many_arguments)]
    pub fn help(
        renderer: &mut Option<Renderer>,
        (least, comes): (f64, impl FnOnce() -> Result<Renderer, String>),
        doc: &Document,
        (runs, board): (&Runs, &Board),
        timing: &mut ExportTiming,
        may: impl Fn(&mut Renderer) -> Result<(), String>,
    ) -> Result<bool, String> {
        let run = match renderer {
            Some(_) => runs.longest(),
            None => runs.worth(least),
        };
        let Some(run) = run else { return Ok(false) };
        let Some(helper) = run.frames.join() else {
            return Ok(false);
        };
        let renderer = match renderer {
            Some(r) => r,
            None => renderer.insert(comes()?),
        };
        let (mode, size) = (renderer.mode(), renderer.output_size());
        renderer.set_mode(Mode::Exact);
        renderer.set_sequential(true);
        renderer.set_output_size(run.size);
        let mut first = true;
        let mut drawn = || {
            while let Some(begun) = helper.next() {
                may(renderer)?;
                // (Another may have taken the end of it.)
                let count = board.end_of(run.start) - run.start;
                run.frames.ends_at(count);
                if begun.frame >= count {
                    break;
                }
                let c0 = Instant::now();
                let to = &run.bufs[begun.frame as usize % run.bufs.len()];
                let (sub, costs) = draw(renderer, doc, run.clock.time(begun.frame), to, (run.pitch, run.rows))?;
                let w0 = Instant::now();
                let gpu_ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
                begun.drawn();
                costs.print(gpu_ms);
                timing.handing += costs.1.handing_ms / 1000.0;
                timing.gpu += gpu_ms / 1000.0;
                timing.render_cpu += (w0 - c0).as_secs_f64();
                timing.gpu_wait += w0.elapsed().as_secs_f64();
                // (Its first has the run's shots to draw first.)
                if !std::mem::take(&mut first) {
                    run.pace().cpu((w0 - c0).as_secs_f64());
                }
            }
            Ok(true)
        };
        let made = drawn();
        renderer.set_mode(mode);
        renderer.set_sequential(false);
        renderer.set_output_size(size);
        made
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export(
        renderer: &mut Renderer,
        mut enc: Encoder,
        doc: &Document,
        path: &Path,
        t: Target,
        clock: Clock,
        progress: &mut dyn FnMut(u64, u64),
        run: Run,
    ) -> Result<ExportReport, String> {
        let total = clock.total;
        let in_flight = in_flight();
        let slots = enc.slots();
        let stream = stream_of(&t);
        let frames = clock.first..clock.first + total;
        let mut loudness = None;
        let mut sink = match run.pieces {
            None => {
                let sound = match t.audio {
                    Some(_) => audio_wav(renderer.base_dir(), doc, clock.span(), path)?,
                    None => None,
                };
                loudness = sound.as_ref().and_then(|s| s.loudness);
                Sink::File(Mux::start(path, &t, (clock.first, total), sound.map(|s| s.wav))?)
            }
            Some(pieces) => {
                let files = Writer::start(pieces, frames.clone(), stream);
                let files = files.map_err(|e| format!("{}: {e}", pieces.dir.display()))?;
                Sink::Part(Box::new(files))
            }
        };
        // Each piece is encoded on its own: where they start, in this run.
        let anew: Vec<u64> = pieces::within(run.starts, &frames)
            .iter()
            .skip(1)
            .map(|p| p.start - clock.first)
            .collect();
        // Frame i is shown at i and decoded in turn, shifted by the frames
        // the encoder may reorder so decoding never comes after showing;
        // ffmpeg starts the file at the first frame's time.
        let reorder = enc.b_frames() as u64;
        let aside = run.aside;

        let prev_mode = renderer.mode();
        renderer.set_mode(Mode::Exact);
        renderer.set_sequential(true);
        let before = renderer.device().stats();
        let media0 = renderer.media_wait();
        let image0 = renderer.image_wait();
        let start = Instant::now();
        let open = std::sync::Arc::new(Open {
            frames: Frames::new(total, places(run.more), HELPERS + run.more),
            start: run.board.map_or(0, |(_, start)| start),
            clock,
            since: start,
            pace: std::sync::Mutex::new(Pace::guess(run.posing)),
            size: renderer.output_size(),
            bufs: (0..slots).map(|i| enc.buffer(i).clone()).collect(),
            pitch: enc.pitch(),
            rows: enc.height(),
        });
        let frames = &open.frames;
        if let Some(runs) = run.runs {
            runs.lock().push(open.clone());
        }
        let mut timing = ExportTiming::default();
        let encoded = AtomicU64::new(0);
        // Whether the GPU has room for one more encoder than is needed.
        let room = AtomicBool::new(false);
        // NVENC runs on its own thread: handing it frames and taking their
        // bitstreams overlaps rendering the next ones. This thread waits for
        // each frame's GPU work before the encoder has it.
        let result = std::thread::scope(|scope| -> Result<(), String> {
            let _ends = Ends(frames);
            let (enc, sink, encoded, anew, spare) = (&mut enc, &mut sink, &encoded, &anew, &room);
            let worker = scope.spawn(move || -> Result<f64, String> {
                let _ends = Ends(frames);
                let mut busy = 0.0;
                let mut held = match aside {
                    Some(_) => Held::Waiting(Vec::new(), 0),
                    None => Held::Off,
                };
                let mut decoded = 0u64;
                let mut write = |p: ultrafast_media::nvenc::Packet| {
                    sink.write(p.data, p.frame + reorder, decoded, t.fps, p.key)?;
                    decoded += 1;
                    if let Some(aside) = aside {
                        let unit = Unit {
                            data: p.data.to_vec(),
                            shown: p.frame + reorder,
                            key: p.key,
                        };
                        held.write(unit, start, aside, stream, scope);
                    }
                    Ok(())
                };
                let done = (|| {
                    let mut ahead = Ahead::new(anew);
                    for frame in (0..total).take_while(|f| frames.take(*f)) {
                        let slot = frame as usize % slots;
                        let e0 = Instant::now();
                        if frame == 0 {
                            ahead.begin(0, e0);
                        }
                        if anew.binary_search(&frame).is_ok() {
                            let patience = run.patience.max(PATIENCE_LEAST);
                            let (mut waited, mut said) = (std::time::Duration::ZERO, false);
                            let open = enc.restart(
                                &mut |w| {
                                    waited = w;
                                    run.waits(w, patience, &mut said)
                                },
                                &mut write,
                            );
                            open.map_err(|e| match (run.over(), ultrafast_media::nvenc::none_free(&e)) {
                                (Some(why), _) => why.into(),
                                (None, true) => no_encoder(waited, &e),
                                (None, false) => e,
                            })?;
                            ahead.begin(frame, Instant::now());
                        }
                        if ahead.soon(frame, e0) && spare.load(Ordering::Relaxed) && ahead.may() {
                            enc.prepare();
                        }
                        enc.encode(slot, &mut write)?;
                        frames.encoded(frame);
                        busy += e0.elapsed().as_secs_f64();
                        encoded.fetch_add(1, Ordering::Relaxed);
                    }
                    enc.finish(&mut write)
                })();
                held.finish(done.is_err() || decoded < total);
                done.map(|()| busy)
            });
            type Drawn<'a> = VecDeque<(Submitted, Begun<'a>, Costs)>;
            let mut inflight = Drawn::new();
            let hand_over = |inflight: &mut Drawn, timing: &mut ExportTiming| -> Result<(), String> {
                let Some((sub, begun, costs)) = inflight.pop_front() else {
                    return Ok(());
                };
                let w0 = Instant::now();
                let gpu_ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
                begun.drawn();
                costs.print(gpu_ms);
                timing.gpu += gpu_ms / 1000.0;
                open.pace().gpu(gpu_ms / 1000.0);
                if let Some(total) = run.gpu_us {
                    total.fetch_add((gpu_ms * 1000.0) as u64, Ordering::Relaxed);
                }
                timing.gpu_wait += w0.elapsed().as_secs_f64();
                Ok(())
            };
            let rendered = (|| -> Result<(), String> {
                let mut room_at = 0;
                loop {
                    // (Those who draw a run together have a frame each.)
                    let most = if frames.helped() { 1 } else { in_flight };
                    while inflight.len() >= most {
                        hand_over(&mut inflight, &mut timing)?;
                    }
                    let q0 = Instant::now();
                    let next = frames.next(inflight.is_empty());
                    timing.encode_wait += q0.elapsed().as_secs_f64();
                    let begun = match next {
                        Next::Draw(begun) => begun,
                        Next::Wait => {
                            hand_over(&mut inflight, &mut timing)?;
                            continue;
                        }
                        // (The encoder's own error, if it has stopped, is
                        // what its join reports.)
                        Next::Done => break,
                    };
                    let i = begun.frame;
                    let goes_on = run.go_on(i, renderer)?;
                    if let Some((board, start)) = run.board {
                        frames.ends_at(board.end_of(start) - start);
                    }
                    if !goes_on {
                        break;
                    }
                    if i >= room_at && !anew.is_empty() {
                        let m = renderer.device().memory_state();
                        room.store(ahead::room(&m, t.width, t.height), Ordering::Relaxed);
                        room_at = i + ROOM_EVERY;
                    }
                    let c0 = Instant::now();
                    let to = &open.bufs[i as usize % slots];
                    let (sub, costs) = draw(renderer, doc, clock.time(i), to, (open.pitch, open.rows))?;
                    let took = c0.elapsed().as_secs_f64();
                    timing.render_cpu += took;
                    timing.handing += costs.1.handing_ms / 1000.0;
                    if i > 0 {
                        open.pace().cpu(took);
                    }
                    inflight.push_back((sub, begun, costs));
                    progress(encoded.load(Ordering::Relaxed), total);
                }
                while !inflight.is_empty() {
                    hand_over(&mut inflight, &mut timing)?;
                }
                Ok(())
            })();
            // What the GPU has already is drawn, however the run ends: others
            // go on after it.
            while !inflight.is_empty() && hand_over(&mut inflight, &mut timing).is_ok() {}
            inflight.clear();
            frames.over();
            let encoder = worker.join().map_err(|_| "encoder thread panicked".to_string())?;
            rendered?;
            timing.encode = encoder?;
            progress(total, total);
            Ok(())
        });
        if let Some(runs) = run.runs {
            runs.lock().retain(|r| !std::sync::Arc::ptr_eq(r, &open));
        }
        renderer.set_mode(prev_mode);
        renderer.set_sequential(false);
        match (sink, result) {
            (Sink::File(mux), Ok(())) => mux.finish()?,
            (Sink::File(mux), Err(e)) if e.starts_with("muxer:") => return Err(mux.finish().err().unwrap_or(e)),
            (Sink::File(mux), Err(e)) => {
                mux.stop();
                return Err(e);
            }
            (Sink::Part(files), Ok(())) => files.finish().map_err(|e| format!("the part: {e}"))?,
            (Sink::Part(files), Err(e)) => {
                // What it has is kept.
                let _ = files.stop();
                return Err(e);
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        let stats = renderer.device().stats() - before;
        timing.media_wait = renderer.media_wait() - media0;
        timing.image_wait = renderer.image_wait() - image0;
        timing.upload_bytes = stats.upload_bytes;
        Ok(ExportReport {
            frames: total,
            seconds,
            fps: total as f64 / seconds.max(1e-9),
            readbacks: stats.readbacks,
            timing,
            peak_memory: renderer.device().memory_peak(),
            workers: 1,
            found: renderer.diagnostics().to_vec(),
            bytes: 0,
            reused: 0,
            loudness,
            target: t,
        })
    }
}

/// How many workers an export runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Workers {
    Exactly(usize),
    /// As many as there is room for (see [`Crew`]).
    Auto,
    /// The same, where the film is the same whoever draws its frames (the
    /// GPU's encoder takes them, a piece at a time); one worker otherwise.
    #[default]
    Unsaid,
}

impl Workers {
    /// The most that export `doc` to `target`, and the queues to make the
    /// device with: one for each, and its own (see
    /// [`ultrafast_gpu::Device::with_lanes`]).
    pub fn lanes(self, doc: &Document, target: &Target, opts: &ExportOptions) -> usize {
        match self.most(doc, target, Clock::of(target, &doc.format, opts).total) {
            1 => 1,
            n => n as usize + 1,
        }
    }

    /// The most that export so many frames of `doc`.
    fn most(self, doc: &Document, target: &Target, frames: u64) -> u64 {
        let fit = || {
            let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
            let most = (cpus / 2).clamp(1, crate::estimate::MAX_WORKERS) as u64;
            most.min(worth(frames, posing(doc)))
        };
        let most = match self {
            Workers::Exactly(n) => n as u64,
            Workers::Auto => fit(),
            // (One has done a short film of a few layers before others would
            // have begun.)
            Workers::Unsaid if may_use_nvenc(target) && pieces::apply(target) && !quick(doc, target, frames) => fit(),
            Workers::Unsaid => 1,
        };
        most.clamp(1, frames.max(1))
    }
}

impl std::str::FromStr for Workers {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Workers::Auto),
            n => match n.parse() {
                Ok(n) if n >= 1 => Ok(Workers::Exactly(n)),
                _ => Err(format!("--workers takes a number or `auto`, not `{n}`")),
            },
        }
    }
}

/// The fewest frames a part has where nobody says how many workers, unless
/// its frames take long.
const AUTO_PART: u64 = 120;

/// How many workers so many frames of a film are worth where nobody says how
/// many, if each takes the processor so many seconds because of its figures. (A
/// short film is done before more would have warmed up.)
fn worth(frames: u64, posing: f64) -> u64 {
    /// The fewest seconds of a film that several draw for that reason, and for
    /// each of them.
    const LONG: f64 = 8.0;
    const EACH: f64 = 2.0;
    let seconds = frames as f64 * posing;
    let long = if seconds < LONG { 0 } else { (seconds / EACH) as u64 };
    long.max(frames / AUTO_PART)
}

/// The seconds a frame takes the processor for each node of a figure: 5 ms for a
/// thousand of them.
const POSED: f64 = 5e-6;

/// The seconds a frame of `doc` takes the processor at most because of its
/// figures: they stand otherwise in each, so what hangs from their bones is
/// placed and outlined anew.
fn posing(doc: &Document) -> f64 {
    type Nodes = std::collections::BTreeMap<ultrafast_graph::NodeId, ultrafast_graph::Node>;
    // How many these are with all that is in them, and those of figures.
    fn count<'a>(doc: &'a Document, nodes: &'a Nodes, known: &mut HashMap<&'a str, (u64, u64)>) -> (u64, u64) {
        let (mut all, mut posed, mut figure) = (0u64, 0u64, false);
        for n in nodes.values() {
            figure |= n.op == "rig";
            let (a, p) = match (known.get(n.op.as_str()), doc.components.get(&n.op)) {
                (Some(is), _) => *is,
                (None, None) => (1 + n.items.len() as u64, 0),
                (None, Some(c)) => {
                    // (One that is in itself draws nothing.)
                    known.insert(&n.op, (0, 0));
                    let is = count(doc, &c.nodes, known);
                    known.insert(&n.op, is);
                    is
                }
            };
            all = all.saturating_add(a);
            posed = posed.saturating_add(p);
        }
        (all, if figure { all } else { posed })
    }
    count(doc, &doc.nodes, &mut HashMap::new()).1 as f64 * POSED
}

/// How many more than usual draw one run together, at most.
const MOST_MORE: usize = 4;

/// Whether `frames` of `doc` are a few seconds' work for one worker: it draws
/// few shapes, and its encoder keeps up.
fn quick(doc: &Document, target: &Target, frames: u64) -> bool {
    /// Pixels the fastest encoder takes in a second (an RTX 5090's three), and
    /// for how many seconds.
    const ENCODED: f64 = 4e9;
    const SHORT: f64 = 4.0;
    /// Paths and texts.
    const FEW: usize = 128;
    let pixels = target.width as f64 * target.height as f64 * frames as f64;
    let nodes = || {
        doc.components
            .values()
            .map(|c| &c.nodes)
            .chain([&doc.nodes])
            .flat_map(|n| n.values())
    };
    let drawn = nodes().filter(|n| matches!(n.op.as_str(), "path" | "text"));
    let few = drawn.take(FEW).count() < FEW;
    pixels < ENCODED * SHORT && !doc.holds_packs() && few && frames as f64 * posing(doc) < SHORT
}

/// How many draw a film at a time, and did at the most.
#[derive(Default)]
struct Count {
    now: AtomicUsize,
    most: AtomicUsize,
}

/// One of them, until this is dropped.
struct One<'a>(&'a Count);

impl Count {
    fn one(&self) -> One<'_> {
        let now = self.now.fetch_add(1, Ordering::Relaxed) + 1;
        self.most.fetch_max(now, Ordering::Relaxed);
        One(self)
    }
}

impl Drop for One<'_> {
    fn drop(&mut self) {
        self.0.now.fetch_sub(1, Ordering::Relaxed);
    }
}

/// How many seconds the frames of an unfinished piece took, for them to stay
/// when their worker stops for lack of memory and others go on. (The film has
/// a key frame more there. What took less is made again, so that a film is the
/// same each time: that is all but those of which a frame takes seconds.)
const WORTH_A_PIECE: f64 = 60.0;

/// What there is of memory, the GPU's and the computer's.
#[derive(Debug, Clone, Copy)]
struct Room {
    gpu_free: u64,
    gpu: u64,
    /// (None: not known on this system.)
    host: Option<ultrafast_gpu::HostMemory>,
}

impl Room {
    fn now(device: &ultrafast_gpu::Device) -> Room {
        let m = device.memory_state();
        Room {
            gpu_free: m.free(),
            gpu: m.total,
            host: ultrafast_gpu::host_memory(),
        }
    }

    /// How many more workers fit that take `each`, and then some: heavier
    /// frames may come. A sixteenth of the GPU's memory and an eighth of the
    /// computer's stay free for other programs.
    fn for_workers(&self, each: Takes) -> usize {
        let fit = |free: u64, each: u64| (free / (each + each / 4).max(1)) as usize;
        let gpu = fit(self.gpu_free.saturating_sub(self.gpu / 16), each.gpu);
        match self.host {
            Some(h) => gpu.min(fit(h.free.saturating_sub(h.total / 8), each.host)),
            None => gpu,
        }
    }
}

/// What a worker takes of it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Takes {
    gpu: u64,
    host: u64,
}

impl Takes {
    /// Before any has drawn: what most films take at `target`'s size.
    fn guess(target: &Target) -> Takes {
        Takes {
            gpu: (400 << 20) + target.width as u64 * target.height as u64 * 256,
            host: 512 << 20,
        }
    }
}

/// How many workers draw a film. Those asked for begin at once; where nobody
/// says how many, as many as fit by a guess, and more once it is known what
/// each takes. Those that stopped because there was no room for all are
/// followed by others when there is again.
struct Crew {
    most: usize,
    /// When the workers were last others: seconds into the export, and the
    /// frames done.
    since: (f64, u64),
    /// The most each has taken since then.
    takes: Takes,
    /// How many had stopped for lack of room when it last looked, and until
    /// when none follows them, and how long that was.
    stopped: usize,
    until: f64,
    pause: f64,
}

impl Crew {
    /// How long workers get to show what they take: seconds, and frames each.
    const SETTLE: f64 = 3.0;
    const FRAMES: u64 = 10;
    /// How long none follows one that stopped for lack of room, and at most
    /// when that happens again and again, in seconds.
    const PAUSE: f64 = 4.0;
    const LONGEST: f64 = 60.0;

    fn new(most: usize) -> Crew {
        Crew {
            most,
            since: (0.0, 0),
            takes: Takes::default(),
            stopped: 0,
            until: 0.0,
            pause: Self::PAUSE,
        }
    }

    /// Those that begin.
    fn at_first(&self, workers: Workers, room: Room, guess: Takes) -> usize {
        match workers {
            Workers::Exactly(_) => self.most,
            _ => room.for_workers(guess).clamp(1, self.most),
        }
    }

    /// How many more begin at `now` seconds, with `frames` done, `active`
    /// workers there that take so much of the memory together, and `stopped`
    /// of them until now for lack of it; `room` for how many that take as
    /// much each.
    fn more(
        &mut self,
        (now, frames): (f64, u64),
        active: usize,
        stopped: usize,
        together: Takes,
        room: impl Fn(Takes) -> usize,
    ) -> usize {
        if stopped > self.stopped {
            // Longer each time, unless the last is long ago.
            if now > self.until + 2.0 * self.pause {
                self.pause = Self::PAUSE;
            }
            self.until = now + self.pause;
            self.pause = (self.pause * 2.0).min(Self::LONGEST);
            self.stopped = stopped;
            self.takes = Takes::default();
            self.since = (now, frames);
        }
        if active == 0 || active >= self.most {
            return 0;
        }
        let each = |all: u64| all / active as u64;
        self.takes = Takes {
            gpu: self.takes.gpu.max(each(together.gpu)),
            host: self.takes.host.max(each(together.host)),
        };
        let settled = now >= self.since.0 + Self::SETTLE && frames >= self.since.1 + Self::FRAMES * active as u64;
        if !settled || now < self.until {
            return 0;
        }
        let more = room(self.takes).min(self.most - active);
        if more > 0 {
            self.since = (now, frames);
            self.takes = Takes::default();
        }
        more
    }
}

/// Exports with `workers` renderers on as many threads, each with its own
/// GPU queue on the same device, taking turns at the film's parts (a
/// video's as streams of their own, starting on a key frame, then joined
/// without re-encoding and given the soundtrack; a sequence's straight into
/// its folder). Workers that run out of GPU memory stop and leave the rest
/// to the others. Encoding a frame on the CPU is
/// single-threaded, so one renderer leaves the GPU idle between frames;
/// several fill it, without the context switches separate processes cost.
/// Simulations replay up to each run's first frame. A GIF (one palette
/// for the whole film) and sound alone use one renderer. Make `device`
/// with [`ultrafast_gpu::Device::with_lanes`] ([`Workers::lanes`]) so each
/// worker gets a queue of its own.
pub fn export_parallel(
    device: &ultrafast_gpu::Device,
    doc_path: &Path,
    doc: &Document,
    path: &Path,
    opts: ExportOptions,
    workers: Workers,
    progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    let target = opts.settings.resolve(Some(path), &doc.format)?;
    let base = doc_path.parent().unwrap_or(Path::new("."));
    let json = std::fs::read_to_string(doc_path).unwrap_or_default();
    let fonts = DocFonts::of(&json)?;
    export_parts(device, (base, &fonts), doc, path, target, opts, workers, progress)
}

#[allow(clippy::too_many_arguments)]
fn export_parts(
    device: &ultrafast_gpu::Device,
    (base, fonts): (&Path, &DocFonts),
    doc: &Document,
    path: &Path,
    target: Target,
    opts: ExportOptions,
    workers: Workers,
    mut progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    let clock = Clock::of(&target, &doc.format, &opts);
    let most = match workers.most(doc, &target, clock.total) {
        // (Without the GPU's encoder a film is encoded otherwise in parts.)
        2.. if workers == Workers::Unsaid && !has_nvenc() => 1,
        n => n,
    };
    if opts.keep == Keep::Always && !keeps(&target) {
        return Err(format!(
            "only video files are exported in parts to keep, not {}",
            target.label()
        ));
    }
    let parts_kept = opts.keep != Keep::Nothing && keeps(&target);
    // One worker goes in one go, unless an earlier export left parts, or a
    // film.
    let left = parts_kept && (resume::left(&parts_folder(path)) || is_store(path, &target));
    let one = most == 1 && opts.keep != Keep::Always && !left;
    // (Its workers have the same kernels: each is compiled once.)
    let kernels = std::sync::OnceLock::new();
    let new_renderer = || -> Result<Renderer, String> {
        let kernels = kernels.get_or_init(|| Kernels::on_demand(device.clone()).map(std::sync::Arc::new));
        let kernels = kernels.clone().map_err(|e| RenderError::Setup(e).to_string())?;
        let lane = device.fork().map_err(|e| e.to_string())?;
        let mut r = Renderer::with_kernels(lane, kernels).map_err(|e| e.to_string())?;
        r.set_base_dir(base);
        if !fonts.is_empty() {
            r.set_doc_fonts(fonts)?;
        }
        Ok(r)
    };
    if target.video.is_none() || target.container == Container::Gif || one {
        return export_target(&mut new_renderer()?, doc, path, target, opts, progress);
    }
    let sequence = target.container.is_sequence();
    // Parts that aren't to be kept stay apart from those that were.
    let parts_dir = match parts_kept {
        true => parts_folder(path),
        false => path.with_extension("partial.parts"),
    };
    if !sequence {
        std::fs::create_dir_all(&parts_dir).map_err(|e| format!("{}: {e}", parts_dir.display()))?;
    }
    // Two exports to one file would write each other's parts.
    let lock = match sequence {
        true => None,
        false => Some(parts_lock(&parts_dir)?),
    };
    let scratch = Scratch {
        dir: (!sequence).then(|| parts_dir.clone()),
        keep: parts_kept,
        _unfinished: (!sequence && !parts_kept).then(|| Scratch::unfinished(&parts_dir)),
        _lock: lock,
    };
    if !sequence && !parts_kept {
        // What an export that was killed left.
        scratch.clear_parts();
    }
    let out = Partial::new(path, &target);
    let own = tuned(doc, &target);
    let film = own.as_ref().unwrap_or(doc);
    let gpu = device.name();
    let make_keys = || resume::Keys::new(by_shot(film, base), base, &target, &gpu);
    let in_pieces = !sequence && pieces::apply(&target);
    let pieces = Pieces::new(
        parts_dir.clone(),
        clock,
        match in_pieces {
            true => piece_starts(film, base, &target),
            false => Vec::new(),
        },
        &make_keys,
    );
    // Parts go by their first frame on the output's own clock, whatever
    // range of it is exported, and by the encoder they are made with.
    let name_of = |first: u64, way: Way| match way {
        Way::Nvenc => format!("{}.ts", stem(first)),
        Way::Other => format!("{}.{}", stem(first), target.container.name()),
    };
    // What a run is written as by any encoder but NVENC.
    let file_of = |start: u64| match sequence {
        true => path.to_path_buf(),
        false => parts_dir.join(name_of(clock.first + start, Way::Other)),
    };
    // What earlier exports left that still holds.
    let whole = clock.first..clock.first + clock.total;
    let all = pieces::within(&pieces.starts, &whole);
    let mut kept: Vec<std::ops::Range<u64>> = Vec::new();
    let mut made = None;
    let mut stays = false;
    if parts_kept {
        let mut shelf = Shelf::open(&parts_dir);
        shelf.begin(opts.keep == Keep::Always, |f| pieces.key(f))?;
        // Parts of one encoder: NVENC's where there are any, and it may
        // encode the others.
        for way in [Way::Nvenc, Way::Other] {
            if way == Way::Nvenc && !may_use_nvenc(&target) {
                continue;
            }
            let of = |f: &std::ops::Range<u64>, name: &str| name == name_of(f.start, way);
            let mut usable = shelf.usable(&whole, of, |f| pieces.key(f));
            if way == Way::Nvenc && in_pieces {
                usable = pieces::own(usable, &all);
            }
            if !usable.is_empty() {
                (kept, made) = (usable, Some(way));
                break;
            }
        }
        stays = shelf.stays();
        *pieces.shelf() = Some((shelf, None));
    }
    // And what the film that is there has, by the piece's first frame: where
    // in the film it is.
    let mut in_film: std::collections::BTreeMap<u64, u64> = Default::default();
    let mut film_there = None;
    if parts_kept
        && made != Some(Way::Other)
        && may_use_nvenc(&target)
        && holds_pieces(&target)
        && let Some(record) = store::read(path)
        && let Ok(old) = crate::mp4::Film::open(path)
        && old.frames() == record.frames.end - record.frames.start
    {
        kept.sort_by_key(|f| f.start);
        // (Whole pieces, and of this film: one that is mended is the film
        // rendered whole.)
        for gap in resume::gaps(&whole, &kept) {
            for (p, key) in &record.pieces {
                let at = p.start.wrapping_sub(record.frames.start);
                let fits = p.start >= gap.start && p.end <= gap.end && old.starts_at(at);
                if fits && all.contains(p) && pieces.key(p) == *key {
                    in_film.insert(p.start, at);
                    kept.push(p.clone());
                }
            }
        }
        if !in_film.is_empty() {
            made = Some(Way::Nvenc);
            film_there = Some(old);
        }
    }
    let way = std::sync::Mutex::new(made);
    let way_now = || *way.lock().unwrap_or_else(|e| e.into_inner());
    let on_clock = |f: &std::ops::Range<u64>| clock.first + f.start..clock.first + f.end;
    let off_clock = |f: &std::ops::Range<u64>| f.start - clock.first..f.end - clock.first;
    kept.sort_by_key(|f| f.start);
    let there: Vec<std::ops::Range<u64>> = kept.iter().map(off_clock).collect();
    let reused: u64 = kept.iter().map(|f| f.end - f.start).sum();
    let cuts = crate::estimate::cuts(film, clock.fps, whole.start, whole.end);
    let cuts: Vec<u64> = cuts.iter().map(|c| c - clock.first).collect();
    let starts: Vec<u64> = all.iter().skip(1).map(|p| p.start - clock.first).collect();
    // As many parts as the workers make of the whole film, or what is left.
    let posing = posing(film);
    let workers_for = |frames: u64| match workers {
        Workers::Exactly(_) => most,
        _ => most.min(worth(frames, posing).max(1)),
    };
    let ranges: Vec<std::ops::Range<u64>> = resume::gaps(&(0..clock.total), &there)
        .iter()
        .flat_map(|gap| {
            let workers = workers_for(gap.end - gap.start);
            match in_pieces {
                true => pieces::shared_out(gap, workers, &starts),
                false => parts::split_at(gap, workers, &cuts),
            }
        })
        .collect();
    if reused > 0 {
        let rest = match ranges.is_empty() {
            true => "there is nothing to render".to_string(),
            false => format!("rendering {}", named(film, &clock, &ranges)),
        };
        note(
            &opts,
            &format!(
                "{reused} of {} frames are there already, from earlier: {rest}",
                clock.total
            ),
        );
    }
    let to_do: u64 = ranges.iter().map(|r| r.end - r.start).sum();
    // Forks share the device's counters: one delta counts every worker.
    let before = device.stats();
    let start = Instant::now();
    // Starting a part in the middle of a simulation replays it from its
    // start: those films keep to the parts they were cut into.
    let splits = match resume::simulated(film) {
        true => Splits::Never,
        false if in_pieces => Splits::At(starts),
        false => Splits::Anywhere,
    };
    // One with nothing left to take helps to draw a run that others are on.
    #[cfg(any(target_os = "linux", windows))]
    let (runs, helps) = (nvenc::Runs::default(), matches!(splits, Splits::At(_)));
    let board = Board::new(&ranges, &there, splits);
    let gpu_us = AtomicU64::new(0);
    // Frames in finished parts, and in the part each worker is on.
    let finished = AtomicU64::new(reused);
    let current: Vec<AtomicU64> = (0..most).map(|_| AtomicU64::new(0)).collect();
    device.reset_peak();
    let empty = Takes {
        gpu: device.memory_live(),
        host: ultrafast_gpu::held_memory().unwrap_or(0),
    };
    let part_options = |range: &std::ops::Range<u64>| ExportOptions {
        start: (clock.first + range.start) as f64 / clock.fps,
        end: Some((clock.first + range.end) as f64 / clock.fps),
        settings: Settings {
            audio: Some(false),
            ..opts.settings
        },
        ..opts
    };
    let mut part_target = target;
    part_target.audio = None;
    let run = Run {
        whole: Whole::Run,
        way: (!sequence).then_some(&way),
        starts: &pieces.starts,
        pieces: Some(&pieces),
        aside: None,
        deadline: opts.deadline,
        cancel: opts.cancel,
        patience: opts.memory_wait,
        tell: opts.tell,
        board: None,
        #[cfg(any(target_os = "linux", windows))]
        runs: helps.then_some(&runs),
        tuned: true,
        gpu_us: Some(&gpu_us),
        // (A film of fewer runs than workers: the others help with these.)
        more: (most as usize).saturating_sub(ranges.len()).min(MOST_MORE),
        posing,
        // A third of the GPU's memory.
        keeps: device.memory_bytes() / 3,
    };
    // A worker's own queue and renderer. (They draw parts of the same shots,
    // which are laid out once.)
    let layouts = std::sync::Arc::new(ultrafast_render::Layouts::new());
    let renderer_for = || -> Result<Renderer, String> {
        let mut r = new_renderer()?;
        r.share_layouts(layouts.clone());
        Ok(r)
    };
    // What they found wrong with the film, once each.
    let found: std::sync::Mutex<Vec<Diagnostic>> = Default::default();
    let tell_found = |r: &Renderer| {
        let mut found = found.lock().unwrap_or_else(|e| e.into_inner());
        for d in r.diagnostics() {
            if !found.contains(d) {
                found.push(d.clone());
            }
        }
    };
    let told = AtomicBool::new(false);
    // What a worker held that ran out of memory goes back to the computer, for
    // the others, who may wait for it meanwhile.
    let gave_way = |e: &str| {
        if e.contains(ultrafast_gpu::LEFT_ROOM) {
            crate::memory::give_back();
            ultrafast_gpu::let_go_of();
        }
    };
    let draw = Count::default();
    // One worker: parts one after another until none are left.
    let work = |current: &AtomicU64| -> ExportTiming {
        // One of several: while a film with packs holds too much, one of them
        // may stop alone, and the others go on (see `memory`).
        struct Several;
        impl Drop for Several {
            fn drop(&mut self) {
                ultrafast_gpu::one_of_several(false);
                crate::memory::worker_ends();
            }
        }
        ultrafast_gpu::one_of_several(true);
        let _several = Several;
        // (Those who find nothing to do don't count.)
        let mut one_draws = None;
        let mut timing = ExportTiming::default();
        let (mut renderer, mut last) = (None, None);
        loop {
            // (None: it has left the board.)
            while let Some(taken) = board.take(last) {
                one_draws.get_or_insert_with(|| draw.one());
                let start = taken.frames.start;
                // (What it comes to is laid out by the time it gets there.)
                let then = board.keep_next(start).map(|f| clock.time(f));
                layouts.on_the_way(clock.time(start), clock.time(taken.frames.end), then);
                let began = Instant::now();
                let made = match renderer.take() {
                    Some(r) => Ok(r),
                    None => renderer_for(),
                };
                let result = made.and_then(|mut r| {
                    // Whole parts by their names only.
                    let file = file_of(start);
                    let part = Partial::new(&file, &part_target);
                    let report = export_target_as(
                        &mut r,
                        film,
                        &part.file,
                        part_target,
                        part_options(&taken.frames),
                        |d, _| current.store(d, Ordering::Relaxed),
                        Run {
                            board: Some((&board, start)),
                            ..run
                        },
                    )?;
                    renderer = Some(r);
                    let frames = board.done(start);
                    if let Some(r) = &renderer {
                        tell_found(r);
                    }
                    // (NVENC's pieces are in their files.)
                    if way_now() != Some(Way::Nvenc) {
                        if parts_kept {
                            // On the list before it has its name: it isn't lost
                            // if this stops in between.
                            let run = on_clock(&frames);
                            let (name, key) = (name_of(run.start, Way::Other), pieces.key(&run));
                            let listed = part.sync().and_then(|()| match &mut *pieces.shelf() {
                                Some((s, _)) => s.put(&name, run, key),
                                None => Ok(()),
                            });
                            if let Err(e) = listed {
                                note(&opts, &format!("{e}: this part will not be kept"));
                            }
                        }
                        part.finish()?;
                    }
                    Ok((report, frames))
                });
                let drawn = current.swap(0, Ordering::Relaxed);
                match result {
                    Ok((report, frames)) => {
                        timing.add(&report.timing);
                        finished.fetch_add(frames.end - frames.start, Ordering::Relaxed);
                        last = Some(frames.end);
                    }
                    // The renderer and what it held are gone by now.
                    Err(e) if is_short(&e) => {
                        gave_way(&e);
                        // The rest goes on where it stopped.
                        let each = began.elapsed().as_secs_f64() / drawn.max(1) as f64;
                        let until = match way_now() {
                            Some(Way::Nvenc) => {
                                pieces.reached(clock.first + start, |n| n as f64 * each > WORTH_A_PIECE) - clock.first
                            }
                            _ => start,
                        };
                        finished.fetch_add(until - start, Ordering::Relaxed);
                        match board.short_of_memory(&taken, until) {
                            Short::Stop(left) => {
                                // (Others may follow it, and stop as well: that
                                // is told once.)
                                if !told.swap(true, Ordering::Relaxed) || left == 1 {
                                    let s = if left == 1 { "" } else { "s" };
                                    let on = format!("going on with {left} worker{s}");
                                    note(
                                        &opts,
                                        &match workers {
                                            Workers::Exactly(_) => format!("{e}\n  {on}"),
                                            _ => format!("no room for one more worker: {on}"),
                                        },
                                    );
                                }
                                return timing;
                            }
                            Short::Again => last = None,
                            Short::Fail => {
                                board.fail(final_error(e));
                                return timing;
                            }
                        }
                    }
                    Err(e) => {
                        board.fail(e);
                        board.leave();
                        return timing;
                    }
                }
            }
            // Nothing is left to take: until all is drawn it helps those who
            // are at the last runs. One that has drawn none of the film is not
            // there until it does (and what comes free is for those who are).
            #[cfg(any(target_os = "linux", windows))]
            if helps {
                let mut there = renderer.is_some();
                if there {
                    board.join();
                }
                let one = Run {
                    board: Some((&board, 0)),
                    ..run
                };
                let least = match workers {
                    Workers::Exactly(_) => nvenc::COMES_ASKED,
                    _ => nvenc::COMES,
                };
                let again = loop {
                    if there && board.has_work() {
                        break true;
                    }
                    if board.is_done() || one.stopped() || way_now() == Some(Way::Other) {
                        break false;
                    }
                    let comes = || {
                        board.join();
                        there = true;
                        one_draws.get_or_insert_with(|| draw.one());
                        renderer_for()
                    };
                    let may = |r: &mut Renderer| one.may_draw(r);
                    match nvenc::help(&mut renderer, (least, comes), film, (&runs, &board), &mut timing, may) {
                        Ok(true) => {}
                        Ok(false) => std::thread::sleep(std::time::Duration::from_millis(10)),
                        // (Who is at the run draws the frame.)
                        Err(e) => {
                            if is_short(&e) {
                                drop(renderer.take());
                                gave_way(&e);
                                board.leave_short();
                                return timing;
                            }
                            break false;
                        }
                    }
                };
                if let Some(r) = &renderer {
                    tell_found(r);
                }
                if again {
                    last = None;
                    continue;
                }
                if there {
                    board.leave();
                }
            }
            break;
        }
        // (What it held goes back to the computer, for the others.)
        drop(renderer);
        crate::memory::give_back();
        timing
    };
    let mut timing = ExportTiming::default();
    let mut sound = Ok(None);
    std::thread::scope(|scope| {
        // Leaving early (a panic in `progress`) stops the workers.
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let _stop = StopOnDrop(&board.stop);
        let start_worker = |current| {
            board.join();
            let (work, board, waiting) = (&work, &board, std::thread::current());
            scope.spawn(move || {
                let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(current)));
                let done = done.unwrap_or_else(|p| {
                    board.fail(format!("a worker stopped: {}", panic_text(&p)));
                    ExportTiming::default()
                });
                waiting.unpark();
                done
            })
        };
        // The sound is mixed while the frames are drawn. (What is wrong with
        // it ends the export: nobody waits for a film without its sound.)
        let mixed = (!sequence && target.audio.is_some()).then(|| {
            scope.spawn(|| {
                let mix = || audio_wav(base, doc, clock.span(), path);
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(mix));
                let made = made.unwrap_or_else(|p| Err(format!("the sound: {}", panic_text(&p))));
                if let Err(e) = &made {
                    board.fail(e.clone());
                }
                made
            })
        });
        crate::memory::workers_begin();
        // What each draws next is laid out while it draws: a window of the
        // film takes one thread up to a few seconds, of which a worker draws
        // many times as long.
        let (layouts, ending) = (&layouts, &board);
        for _ in 0..most.div_ceil(3) {
            scope.spawn(move || {
                let goes_on = || !ending.stop.load(Ordering::Relaxed) && ending.has_work();
                let ahead = || layouts.ahead(film, base, fonts, goes_on);
                // (A worker that comes to what this fell over says why.)
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ahead));
            });
        }
        // A place for each worker: one that has ended leaves its own to
        // another.
        let mut threads: Vec<_> = current.iter().map(|_| None).collect();
        let mut crew = Crew::new(workers_for(to_do) as usize);
        let mut more = crew.at_first(workers, Room::now(device), Takes::guess(&target));
        loop {
            for (place, current) in threads.iter_mut().zip(&current) {
                if more > 0 && place.is_none() {
                    *place = Some(start_worker(current));
                    more -= 1;
                }
            }
            std::thread::park_timeout(std::time::Duration::from_millis(250));
            let on: u64 = current.iter().map(|d| d.load(Ordering::Relaxed)).sum();
            let frames = finished.load(Ordering::Relaxed) + on;
            progress(frames, clock.total);
            for place in &mut threads {
                if let Some(t) = place.take_if(|t| t.is_finished()) {
                    timing.add(&t.join().unwrap_or_default());
                }
            }
            let there = threads.iter().flatten().count();
            if there == 0 {
                break;
            }
            let together = Takes {
                gpu: device.memory_live().saturating_sub(empty.gpu),
                host: ultrafast_gpu::held_memory().unwrap_or(0).saturating_sub(empty.host),
            };
            let at = (start.elapsed().as_secs_f64(), frames);
            #[cfg(any(target_os = "linux", windows))]
            let helped = runs.are_long(nvenc::COMES);
            #[cfg(not(any(target_os = "linux", windows)))]
            let helped = false;
            more = match board.has_work() || helped {
                true => crew.more(at, board.active(), board.stopped(), together, |each| {
                    Room::now(device)
                        .for_workers(each)
                        .min(crate::memory::room_for_workers())
                }),
                false => 0,
            };
        }
        if let Some(t) = mixed {
            sound = t.join().unwrap_or_else(|p| Err(panic_text(&p)));
        }
    });
    // What the film is put together from, and the frames each has.
    let way = way_now().unwrap_or(Way::Other);
    let parts: Vec<std::ops::Range<u64>> = match way {
        Way::Nvenc => {
            let made = pieces.finished().into_iter().chain(kept);
            // (One that was made twice counts once.)
            let all: std::collections::BTreeMap<u64, u64> = made.map(|p| (p.start, p.end)).collect();
            all.into_iter().map(|(a, b)| off_clock(&(a..b))).collect()
        }
        Way::Other => board.finished(),
    };
    if let Some(e) = board.failed() {
        if let Some((s, _)) = &*pieces.shelf() {
            // (The shelf may have others, of what the film showed before.)
            let there: u64 = parts.iter().map(|p| p.end - p.start).sum();
            let frames = there + resume::unfinished_frames(&parts_dir);
            if frames > 0 && (s.frames() > 0 || start.elapsed() >= keep_after()) {
                note(
                    &opts,
                    &format!(
                        "{} of {} frames are kept in {}: the same command goes on from there",
                        frames.min(clock.total),
                        clock.total,
                        parts_dir.display()
                    ),
                );
            } else {
                scratch.clear();
            }
        }
        return Err(e);
    }
    let stats = device.stats() - before;
    let readbacks = stats.readbacks;
    timing.upload_bytes = stats.upload_bytes;
    progress(clock.total, clock.total);
    let mut loudness = None;
    let name = |part: &std::ops::Range<u64>| name_of(clock.first + part.start, way);
    if let Some(hole) = resume::gaps(&(0..clock.total), &parts).first() {
        return Err(format!(
            "frames {} to {} are missing from what was rendered: this is a bug (--fresh renders everything)",
            hole.start, hole.end
        ));
    }
    if sequence {
        write_sidecar(base, doc, path, &target, clock, &opts.settings)?;
    } else {
        // Join the parts as they are and add the soundtrack.
        let sound = sound?;
        loudness = sound.as_ref().and_then(|s| s.loudness);
        let files: Vec<(From, std::ops::Range<u64>)> = parts
            .iter()
            .map(|p| match in_film.get(&(clock.first + p.start)) {
                Some(at) => (From::Film(*at), p.clone()),
                None => (From::File(parts_dir.join(name(p))), p.clone()),
            })
            .collect();
        let sound = sound.map(|s| s.wav);
        join_parts(&files, film_there, way, &out.file, &target, clock, sound).map_err(|e| match e {
            Unjoined::Damaged(n, e) => {
                match &files[n].0 {
                    From::File(_) => {
                        if let Some((s, _)) = &mut *pieces.shelf() {
                            s.forget(&name(&parts[n]));
                        }
                    }
                    From::Film(_) => store::forget(path),
                }
                format!("{e}: this part is damaged; the same command renders it again")
            }
            Unjoined::Other(e) => e,
        })?;
    }
    let bytes = out.finish()?;
    if parts_kept
        && way == Way::Nvenc
        && holds_pieces(&target)
        && (reused > 0 || stays || start.elapsed() >= keep_after())
    {
        let all = parts.iter().map(on_clock).collect();
        write_down(path, whole, all, &pieces);
    }
    if stays {
        // Those the film has now, and no others.
        let names = parts.iter().map(name).collect();
        if let Some((s, _)) = &mut *pieces.shelf() {
            s.keep_only(&names)?;
        }
    } else {
        scratch.clear();
    }
    let seconds = start.elapsed().as_secs_f64();
    Ok(ExportReport {
        frames: clock.total,
        seconds,
        fps: clock.total as f64 / seconds.max(1e-9),
        readbacks,
        timing,
        peak_memory: device.memory_peak(),
        workers: draw.most.load(Ordering::Relaxed).max(1),
        found: found.into_inner().unwrap_or_else(|e| e.into_inner()),
        bytes,
        reused,
        loudness,
        target,
    })
}

/// The shots these runs of an export's frames are of, and when they are.
fn named(film: &Document, clock: &Clock, runs: &[std::ops::Range<u64>]) -> String {
    const SHOWN: usize = 8;
    // Runs that follow each other are one stretch of the film.
    let mut spans: Vec<std::ops::Range<u64>> = Vec::new();
    for r in runs {
        match spans.last_mut() {
            Some(last) if last.end == r.start => last.end = r.end,
            _ => spans.push(r.clone()),
        }
    }
    let shots = crate::scenes::scenes(film);
    let time = |s: f64| format!("{}:{:05.2}", s as u64 / 60, s % 60.0);
    let said: Vec<String> = spans
        .iter()
        .take(SHOWN)
        .map(|r| {
            let (a, b) = (clock.time(r.start), clock.time(r.end));
            let frame = |s: f64| (s * film.format.fps).round() as u64;
            let inside: Vec<&str> = shots
                .iter()
                .filter(|s| s.first < frame(b) && s.end > frame(a))
                .map(|s| s.name.as_str())
                .collect();
            let names = match inside.as_slice() {
                [] => String::new(),
                [one] => format!("{one} "),
                [first, .., last] => format!("{first} to {last} "),
            };
            format!("{names}({} to {})", time(a), time(b))
        })
        .collect();
    match spans.len() - said.len() {
        0 => said.join(", "),
        n => format!("{} and {n} more", said.join(", ")),
    }
}

/// Why parts don't make a film.
pub(crate) enum Unjoined {
    /// This part (of those given) doesn't hold its frames.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    Damaged(usize, String),
    Other(String),
}

/// Where a part's frames are.
#[cfg(any(target_os = "linux", windows))]
use crate::mux::Source as From;

/// Where a part's frames are.
#[cfg(not(any(target_os = "linux", windows)))]
enum From {
    File(PathBuf),
    #[allow(dead_code)]
    Film(u64),
}

/// Puts an export's parts (where each is, and the frames it holds) into the
/// film `path`, as they are, with the sound. `film` is the one that was
/// there before.
fn join_parts(
    parts: &[(From, std::ops::Range<u64>)],
    film: Option<crate::mp4::Film>,
    way: Way,
    path: &Path,
    target: &Target,
    clock: Clock,
    wav: Option<Temp>,
) -> Result<(), Unjoined> {
    #[cfg(any(target_os = "linux", windows))]
    if way == Way::Nvenc {
        return crate::mux::join(parts, film, path, target, (clock.first, clock.total), wav);
    }
    let _ = film;
    let files: Vec<&Path> = parts
        .iter()
        .filter_map(|(from, _)| match from {
            From::File(path) => Some(path.as_path()),
            From::Film(_) => None,
        })
        .collect();
    let _ = way;
    let Some(dir) = files.first().and_then(|f| f.parent()) else {
        return Err(Unjoined::Other("no frames to join".into()));
    };
    let list = dir.join("parts.txt");
    let entries: String = files
        .iter()
        .map(|f| format!("file '{}'\n", f.file_name().unwrap_or_default().to_string_lossy()))
        .collect();
    std::fs::write(&list, entries).map_err(|e| Unjoined::Other(e.to_string()))?;
    let mut args: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
    ]
    .map(String::from)
    .to_vec();
    args.push(list.to_string_lossy().into_owned());
    if let Some(wav) = &wav {
        args.extend(["-i".to_string(), wav.to_string_lossy().into_owned()]);
        args.extend(["-map", "0:v", "-map", "1:a"].map(String::from));
        args.extend(ffmpeg::audio_args(target));
    }
    args.extend(["-c:v", "copy"].map(String::from));
    if matches!(target.container, Container::Mp4 | Container::Mov) {
        args.extend(["-video_track_timescale".to_string(), mp4_clock(clock.fps).0.to_string()]);
    }
    args.extend(ffmpeg::mux_args(target, clock.first));
    args.push(path.to_string_lossy().into_owned());
    let r = run_ffmpeg(&args, "join the parts").map_err(Unjoined::Other);
    drop(wav);
    r
}

/// The folder of an export's parts: they are taken away when it ends,
/// however it does, unless they are to be kept, and the folder with them
/// when nothing else is in it.
struct Scratch {
    dir: Option<PathBuf>,
    keep: bool,
    _unfinished: Option<crate::unfinished::Unfinished>,
    _lock: Option<std::fs::File>,
}

impl Scratch {
    /// A folder that is taken away even if the program has to stop at once.
    fn unfinished(dir: &Path) -> crate::unfinished::Unfinished {
        crate::unfinished::Unfinished::of(dir, |dir| {
            let dir = Some(dir.to_path_buf());
            drop(Scratch {
                dir,
                keep: false,
                _unfinished: None,
                _lock: None,
            });
        })
    }

    /// Takes the parts away.
    fn clear_parts(&self) {
        let Some(dir) = &self.dir else { return };
        resume::remove_parts(dir, |_| true);
        for name in ["parts.txt", "parts.json", "parts.json.new"] {
            let _ = std::fs::remove_file(dir.join(name));
        }
    }

    /// And the folder.
    fn clear(&self) {
        self.clear_parts();
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_file(dir.join("parts.lock"));
            let _ = std::fs::remove_dir(dir);
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.keep {
            self.clear();
        }
    }
}

/// Holds `dir` for one export at a time.
fn parts_lock(dir: &Path) -> Result<std::fs::File, String> {
    let path = dir.join("parts.lock");
    let f = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    match f.try_lock() {
        Ok(()) => Ok(f),
        Err(std::fs::TryLockError::WouldBlock) => Err(format!("another export is writing {}", dir.display())),
        // A file system without locks: as before.
        Err(std::fs::TryLockError::Error(_)) => Ok(f),
    }
}

/// A line for whoever runs the export (stderr may be closed).
fn note(opts: &ExportOptions, text: &str) {
    say(opts.tell, text);
}

/// Tells `tell` (stderr without one).
fn say(tell: Option<fn(&str)>, text: &str) {
    use std::io::Write;
    match tell {
        Some(tell) => tell(text),
        None => {
            let _ = writeln!(std::io::stderr(), "ultrafast: {text}");
        }
    }
}

/// What a panic said.
fn panic_text(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "it panicked".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn hd() -> ultrafast_graph::Format {
        ultrafast_graph::Format {
            width: 1920,
            height: 1080,
            fps: 60.0,
            duration: 10.0,
            motion_blur: None,
        }
    }

    /// A GPU of so many GB and a computer of 64, with so much of each free.
    fn room(gpu: u64, gpu_free: u64, host_free: u64) -> Room {
        Room {
            gpu_free: gpu_free * GB,
            gpu: gpu * GB,
            host: Some(ultrafast_gpu::HostMemory {
                total: 64 * GB,
                free: host_free * GB,
                swap: 0,
            }),
        }
    }

    #[test]
    fn as_many_workers_begin_as_fit() {
        let crew = Crew::new(8);
        let at = |width: u32, room: Room| {
            let mut t = Target::of(&hd());
            (t.width, t.height) = (width, width / 16 * 9);
            crew.at_first(Workers::Auto, room, Takes::guess(&t))
        };
        let of = |width, gpu| at(width, room(gpu, gpu, 60));
        assert_eq!([of(3840, 32), of(3840, 16), of(3840, 8), of(3840, 4)], [8, 5, 2, 1]);
        assert_eq!([of(1920, 32), of(1920, 8), of(1920, 4), of(1920, 1)], [8, 6, 3, 1]);
        // What other programs hold is theirs: the GPU's memory, and the computer's.
        assert_eq!(at(1920, room(32, 5, 60)), 2);
        assert_eq!(at(1920, room(32, 32, 10)), 3);
        let unknown = Room {
            host: None,
            ..room(32, 32, 0)
        };
        assert_eq!(at(1920, unknown), 8);
        // Those asked for all begin.
        assert_eq!(crew.at_first(Workers::Exactly(8), room(8, 0, 0), Takes::default()), 8);
    }

    #[test]
    fn workers_follow_while_there_is_room() {
        let takes = |gpu| Takes {
            gpu: gpu * GB,
            host: GB,
        };
        let mut crew = Crew::new(8);
        let some = |n: usize| move |_: Takes| n;
        // Not before those there have settled: a while, and some frames of each.
        assert_eq!(crew.more((1.0, 300), 2, 0, takes(4), some(9)), 0);
        assert_eq!(crew.more((9.0, 19), 2, 0, takes(6), some(9)), 0);
        // As many as fit by the most that each took.
        let asked = std::cell::Cell::new(Takes::default());
        let fit = |each: Takes| {
            asked.set(each);
            3
        };
        assert_eq!(crew.more((9.5, 20), 2, 0, takes(4), fit), 3);
        assert_eq!(
            asked.get(),
            Takes {
                gpu: 3 * GB,
                host: GB / 2
            }
        );
        // The new ones settle too; then no more than the most.
        assert_eq!(crew.more((10.0, 900), 5, 0, takes(9), some(9)), 0);
        assert_eq!(crew.more((13.0, 901), 5, 0, takes(9), some(0)), 0);
        assert_eq!(crew.more((13.2, 902), 5, 0, takes(9), some(9)), 3);
        assert_eq!(crew.more((90.0, 9000), 8, 0, takes(9), some(9)), 0);
        // One stops for lack of room: none follows for a while, and for longer
        // the next time.
        assert_eq!(crew.more((100.0, 9999), 7, 1, takes(9), some(9)), 0);
        assert_eq!(crew.more((103.9, 11000), 7, 1, takes(9), some(9)), 0);
        assert_eq!(crew.more((104.1, 12000), 7, 1, takes(9), some(9)), 1);
        assert_eq!(crew.more((106.0, 13000), 7, 2, takes(9), some(9)), 0);
        assert_eq!(crew.more((113.0, 14000), 7, 2, takes(9), some(9)), 0);
        assert_eq!(crew.more((114.1, 15000), 7, 2, takes(9), some(9)), 1);
        // (Long after, it is as the first time.)
        assert_eq!(crew.more((900.0, 50000), 6, 4, takes(9), some(9)), 0);
        assert_eq!(crew.more((904.1, 60000), 6, 4, takes(9), some(9)), 2);
    }

    #[test]
    fn a_film_has_as_many_workers_as_nobody_minds() {
        // (A film of so many paths.)
        let film = |paths: usize| {
            let nodes: serde_json::Map<_, _> = (0..paths)
                .map(|i| {
                    let dot =
                        serde_json::json!({"op": "path", "params": {"kind": "circle", "radius": 9, "center": [i, 9]}});
                    (format!("dot{i}"), dot)
                })
                .collect();
            let doc = serde_json::json!({"version": 1, "output": "dot0", "nodes": nodes,
                "format": {"width": 1920, "height": 1080, "fps": 60, "duration": 10}});
            Document::from_json(&doc.to_string()).unwrap()
        };
        let (light, heavy) = (film(5), film(500));
        let by = |doc: &Document, out: &str, json: &str, frames: u64| {
            let settings: Settings = serde_json::from_str(json).unwrap();
            let target = settings.resolve(Some(Path::new(out)), &hd()).unwrap();
            (
                Workers::Unsaid.most(doc, &target, frames),
                Workers::Exactly(3).most(doc, &target, frames),
            )
        };
        let of = |out: &str, json: &str, frames: u64| by(&light, out, json, frames);
        let nvenc = may_use_nvenc(&Target::of(&hd()));
        let (many, _) = of("film.mp4", "{}", 100_000);
        assert_eq!(
            many > 1,
            nvenc && std::thread::available_parallelism().is_ok_and(|n| n.get() > 3)
        );
        // What one has done before others would have begun, unless its frames
        // take long.
        assert_eq!(of("film.mp4", "{}", 1200), (1, 3));
        assert_eq!(by(&heavy, "film.mp4", "{}", 1200), (many, 3));
        // A short film, and one whose data would not be the same: one.
        assert_eq!(of("film.mp4", "{}", 100), (1, 3));
        assert_eq!(of("film.mp4", r#"{"bitrate": "6M"}"#, 100_000), (1, 3));
        assert_eq!(of("film.mp4", r#"{"max_bitrate": "6M"}"#, 100_000), (1, 3));
        assert_eq!(of("film.webm", "{}", 100_000), (1, 3));
        assert_eq!(of("film/", "{}", 100_000), (1, 3));
        assert_eq!(of("film.mp4", "{}", 2), (1, 2));
    }

    /// A film of so many figures of twenty shapes each.
    fn crowd(figures: usize) -> Document {
        let mut man =
            serde_json::json!({"all": {"op": "rig", "items": [{"id": "body", "pivot": [0, 0], "source": "s0"}]}});
        for i in 0..20 {
            man[format!("s{i}")] = serde_json::json!({"op": "path", "params": {"kind": "circle", "radius": 9}});
        }
        let nodes: serde_json::Map<_, _> = (0..figures)
            .map(|i| (format!("m{i}"), serde_json::json!({"op": "man"})))
            .collect();
        let doc = serde_json::json!({"version": 1, "output": "m0", "nodes": nodes,
            "components": {"man": {"output": "all", "nodes": man}},
            "format": {"width": 1080, "height": 1920, "fps": 60, "duration": 4}});
        Document::from_json(&doc.to_string()).unwrap()
    }

    #[test]
    fn a_short_film_of_many_figures_has_many_workers() {
        // (The rig counts as two: itself, and its bone.)
        assert_eq!((posing(&crowd(10)) / POSED).round(), 220.0);
        assert_eq!((posing(&crowd(1000)) / POSED).round(), 22_000.0);
        // Shapes that are no figure's don't.
        let mut shapes = crowd(1000);
        shapes.components.get_mut("man").unwrap().nodes.remove("all");
        assert_eq!(posing(&shapes), 0.0);
        // By the seconds one worker would be at it: from eight on, one for two.
        let at = |seconds: f64| worth(240, seconds / 240.0);
        assert_eq!([0.0, 7.9, 8.1, 13.0, 60.0].map(at), [2, 2, 4, 6, 30]);
        assert_eq!(worth(1200, 0.0), 10);
        // It is the same where nobody says how many as for `auto`.
        let target = Target::of(&hd());
        let most = |w: Workers, figures| w.most(&crowd(figures), &target, 180);
        assert_eq!((most(Workers::Auto, 10), most(Workers::Exactly(3), 10)), (1, 3));
        let many = most(Workers::Auto, 1000);
        assert_eq!(
            many > 1,
            std::thread::available_parallelism().is_ok_and(|n| n.get() > 3)
        );
        let nvenc = may_use_nvenc(&target);
        assert_eq!(most(Workers::Unsaid, 1000), if nvenc { many } else { 1 });
    }

    #[test]
    fn the_quality_level_sets_what_a_raymarch_takes_and_the_film_cannot() {
        use crate::output::Quality;
        let film = |extra: &str| {
            Document::from_json(&format!(
                r#"{{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 1}}, "output": "m",
                "nodes": {{"m": {{"op": "raymarch", "params": {{"scene": "float2 map(float3 p) {{ return float2(length(p) - 1.0, 9.0); }}"{extra}}}}}}}}}"#
            ))
            .unwrap()
        };
        let at = |q: Quality, doc: &Document| {
            let mut t = Target::of(&doc.format);
            t.quality = q;
            tuned(doc, &t).map(|d| d.raymarch_samples)
        };
        let doc = film("");
        // Standard is what a frame looked at takes: the film as it is.
        assert_eq!(at(Quality::Standard, &doc), None);
        assert_eq!(at(Quality::Draft, &doc), Some(Some((0, 0))));
        assert_eq!(at(Quality::High, &doc), Some(Some((8, 64))));
        assert_eq!(at(Quality::Master, &doc), Some(Some((32, 256))));
        // A film that writes such a param gets nothing from it.
        let own = film(r#", "glass_samples": 256, "min_samples": 64"#);
        assert_eq!(own.raymarch_samples, None);
        assert_eq!(at(Quality::Standard, &own), None);
        // A film with no raymarch is not copied for it.
        let flat = Document::from_json(
            r#"{"version": 1, "format": {"width": 64, "height": 64, "fps": 30, "duration": 1}, "output": "s", "nodes": {"s": {"op": "solid"}}}"#,
        )
        .unwrap();
        assert!(at(Quality::Master, &flat).is_none());
        // A raymarch inside a component takes the level too.
        let inner = Document::from_json(
            r#"{"version": 1, "format": {"width": 64, "height": 64, "fps": 30, "duration": 1}, "output": "l",
            "components": {"lens": {"output": "m", "nodes": {"m": {"op": "raymarch", "params": {"scene": "float2 map(float3 p) { return float2(length(p) - 1.0, 9.0); }"}}}}},
            "nodes": {"l": {"op": "lens"}}}"#,
        )
        .unwrap();
        assert_eq!(at(Quality::Master, &inner), Some(Some((32, 256))));
        assert_eq!(at(Quality::Draft, &inner), Some(Some((0, 0))));
    }

    #[test]
    fn clocks() {
        let c = Clock::new(30.0, 0.0, 2.0);
        assert_eq!((c.first, c.total), (0, 60));
        assert_eq!(c.span(), (0.0, 2.0));
        // Another rate plays the same seconds.
        let c = Clock::new(60.0, 0.5, 2.0);
        assert_eq!((c.first, c.total), (30, 90));
        assert_eq!(c.time(0), 0.5);
        assert_eq!(rate_arg(30.0), "30");
        assert_eq!(rate_arg(30000.0 / 1001.0), "30000/1001");
        assert_eq!(rate_arg(24000.0 / 1001.0), "24000/1001");
    }

    #[test]
    fn what_is_rendered_is_named_by_shot() {
        let d = serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 60, "duration": 200}, "output": "film",
            "nodes": {"a": {"op": "solid"}, "film": {"op": "sequence", "items": [
                {"id": "one", "source": "a"}, {"id": "two", "source": "a", "start": 70}, {"id": "three", "source": "a", "start": 90}]}}});
        let d = Document::from_json(&d.to_string()).unwrap();
        let clock = Clock::new(30.0, 0.0, 200.0);
        assert_eq!(named(&d, &clock, &[2100..2700]), "two (1:10.00 to 1:30.00)");
        assert_eq!(
            named(&d, &clock, &[0..30, 2400..2700, 2700..2760]),
            "one (0:00.00 to 0:01.00), two to three (1:20.00 to 1:32.00)"
        );
        let many: Vec<_> = (0..12).map(|i| i * 10..i * 10 + 2).collect();
        assert!(named(&d, &clock, &many).ends_with(" and 4 more"));
    }

    /// Sound that a killed export left goes; that of one still running, or
    /// anything else, stays.
    #[cfg(target_os = "linux")]
    #[test]
    fn sound_of_killed_exports_is_taken_away() {
        let dir = std::env::temp_dir().join(format!("ultrafast-sound-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut gone = std::process::Command::new("true").spawn().unwrap();
        let dead = gone.id();
        gone.wait().unwrap();
        let file = |name: String, minutes: u64| {
            let f = std::fs::File::create(dir.join(&name)).unwrap();
            let then = std::time::SystemTime::now() - std::time::Duration::from_secs(60 * minutes);
            f.set_modified(then).unwrap();
            name
        };
        let left = file(format!("{SOUND}{dead}-0.wav"), 20);
        let fresh = file(format!("{SOUND}{dead}-1.wav"), 1);
        let running = file(format!("{SOUND}{}-0.wav", std::process::id()), 20);
        let another = file(format!("sound-{dead}-0.wav"), 20);
        remove_dead_sound(&dir);
        assert!(!dir.join(left).exists());
        for name in [fresh, running, another] {
            assert!(dir.join(&name).exists(), "{name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The soundtrack's temporary WAV goes beside the file being written,
    /// on its disk, not in `$TMPDIR` (memory on many systems).
    #[test]
    fn temporary_sound_goes_beside_the_output() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(beside_dir(&here.join("film.mp4")), here);
        assert_eq!(beside_dir(Path::new("film.mp4")), PathBuf::from("."));
        assert_eq!(beside_dir(&here.join("frames/{frame:05}.png")), std::env::temp_dir());
    }
}
