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

#[cfg(any(all(target_os = "macos", not(feature = "vulkan")), target_os = "linux", windows))]
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use ultrafast_graph::Document;
#[cfg(all(target_os = "macos", not(feature = "vulkan")))]
use ultrafast_media::Writer;
use ultrafast_render::{Mode, Readback, Renderer};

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

#[derive(Debug, Clone, Copy)]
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
            return export_parts(&device, &base, doc, path, target, opts, Workers::Exactly(1), progress);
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
    /// every frame, of `renderer`'s, and a look that is being drawn goes first.
    fn go_on(&self, i: u64, renderer: &mut Renderer) -> Result<bool, String> {
        crate::turns::give_way();
        if self.board.is_some() {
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
            Some(d) if Instant::now() >= d => return Err(DEADLINE_PASSED.into()),
            _ => {}
        }
        Ok(self.board.is_none_or(|(b, start)| b.reach(start, start + i)))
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
    let mut d = doc.fork();
    d.format.motion_blur = mb;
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
                match nvenc::open(renderer, &target) {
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
    use ultrafast_gpu::{Bindings, BufferBinding};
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

    /// Opens the encoder for `t`, with its input buffers.
    pub fn open(renderer: &Renderer, t: &Target) -> Result<Encoder, Error> {
        let codec = match t.codec() {
            Some(VideoCodec::Hevc) => ultrafast_media::Codec::Hevc,
            _ => ultrafast_media::Codec::H264,
        };
        let rate = rate(t);
        // Input buffers: frames on the GPU, queued, being handed over, and
        // held by the encoder until their bitstream is read.
        let slots = in_flight() + QUEUED + 1 + ultrafast_media::nvenc::frames_held(&rate);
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
                Sink::File(Mux::start(path, &t, clock.first, sound.map(|s| s.wav))?)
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
        let kernel = renderer.kernels().utility("k_encode_nv12");
        let (pitch, rows) = (enc.pitch(), enc.height());
        let bufs: Vec<ultrafast_gpu::Buffer> = (0..slots).map(|i| enc.buffer(i).clone()).collect();
        let mut timing = ExportTiming::default();
        let encoded = AtomicU64::new(0);
        // Whether the GPU has room for one more encoder than is needed.
        let room = AtomicBool::new(false);
        // NVENC runs on its own thread: handing it frames and taking their
        // bitstreams overlaps rendering the next ones. This thread waits for
        // each frame's GPU work, then queues the frame's buffer for it.
        let result = std::thread::scope(|scope| -> Result<(), String> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<usize>(QUEUED);
            let (enc, sink, encoded, anew, spare) = (&mut enc, &mut sink, &encoded, &anew, &room);
            let worker = scope.spawn(move || -> Result<f64, String> {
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
                    for (frame, slot) in (0u64..).zip(rx) {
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
                        busy += e0.elapsed().as_secs_f64();
                        encoded.fetch_add(1, Ordering::Relaxed);
                    }
                    enc.finish(&mut write)
                })();
                held.finish(done.is_err() || decoded < total);
                done.map(|()| busy)
            });
            let mut inflight: VecDeque<(ultrafast_gpu::Submitted, usize, Costs)> = VecDeque::new();
            // False once the encoder thread has stopped on an error (which
            // its join reports).
            let hand_over = |inflight: &mut VecDeque<(ultrafast_gpu::Submitted, usize, Costs)>,
                             timing: &mut ExportTiming|
             -> Result<bool, String> {
                let (sub, slot, costs) = inflight.pop_front().unwrap();
                let w0 = Instant::now();
                let gpu_ms = sub.wait().map_err(|e| e.to_string())?.gpu_ms;
                costs.print(gpu_ms);
                timing.gpu += gpu_ms / 1000.0;
                if let Some(total) = run.gpu_us {
                    total.fetch_add((gpu_ms * 1000.0) as u64, Ordering::Relaxed);
                }
                timing.gpu_wait += w0.elapsed().as_secs_f64();
                let q0 = Instant::now();
                let sent = tx.send(slot).is_ok();
                timing.encode_wait += q0.elapsed().as_secs_f64();
                Ok(sent)
            };
            let rendered = (|| -> Result<(), String> {
                for i in 0..total {
                    if !run.go_on(i, renderer)? {
                        break;
                    }
                    if i.is_multiple_of(ROOM_EVERY) && !anew.is_empty() {
                        let m = renderer.device().memory_state();
                        room.store(ahead::room(&m, t.width, t.height), Ordering::Relaxed);
                    }
                    while inflight.len() >= in_flight {
                        if !hand_over(&mut inflight, &mut timing)? {
                            return Ok(());
                        }
                    }
                    let slot = (i as usize) % slots;
                    let buf = &bufs[slot];
                    let c0 = Instant::now();
                    let (sub, report) = renderer
                        .submit_frame_with(doc, clock.time(i), |o| {
                            let mut p = o.header.to_vec();
                            p.extend(o.origin);
                            p.extend([1.0, pitch as f32, rows as f32]);
                            let buffers = [BufferBinding::Buffer(buf)];
                            o.list.dispatch_ex(
                                &kernel,
                                o.texture,
                                &[o.texture],
                                &p,
                                Bindings {
                                    buffers: &buffers,
                                    grid: Some((pitch / 4, rows / 2)),
                                    threadgroup: None,
                                },
                            );
                        })
                        .map_err(|e| e.to_string())?;
                    timing.render_cpu += c0.elapsed().as_secs_f64();
                    timing.handing += report.handing_ms / 1000.0;
                    inflight.push_back((sub, slot, Costs(clock.time(i), report)));
                    progress(encoded.load(Ordering::Relaxed), total);
                }
                while !inflight.is_empty() {
                    if !hand_over(&mut inflight, &mut timing)? {
                        return Ok(());
                    }
                }
                Ok(())
            })();
            drop(tx);
            let encoder = worker.join().map_err(|_| "encoder thread panicked".to_string())?;
            rendered?;
            timing.encode = encoder?;
            progress(total, total);
            Ok(())
        });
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
            bytes: 0,
            reused: 0,
            loudness,
            target: t,
        })
    }
}

/// How many workers an export runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workers {
    Exactly(usize),
    /// One, then more while GPU memory has room for them and they make it
    /// faster.
    Auto,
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

/// The fewest frames a part has with [`Workers::Auto`].
const AUTO_PART: u64 = 120;

/// When [`Workers::Auto`] adds a worker.
struct Ramp {
    most: usize,
    /// Seconds into the export, frames done and GPU seconds used when the
    /// workers last changed.
    since: f64,
    frames: u64,
    gpu: f64,
}

impl Ramp {
    /// How long workers get to show what they take, in seconds and frames
    /// each.
    const SETTLE: f64 = 3.0;
    const FRAMES: u64 = 10;
    /// GPU seconds a second the workers may already use for another to be
    /// worth it. (Frames overlap on the GPU: each one's time counts the
    /// others' too, so this passes 1 where they compete.)
    const BUSY: f64 = 1.2;

    fn new(most: usize) -> Ramp {
        Ramp {
            most,
            since: 0.0,
            frames: 0,
            gpu: 0.0,
        }
    }

    /// Whether to add a worker at `now` seconds, with `frames` done in `gpu`
    /// seconds of GPU time: the ones there have settled, none has stopped
    /// for lack of memory, the GPU has time and there is `room`.
    fn another(
        &mut self,
        now: f64,
        frames: u64,
        gpu: f64,
        active: usize,
        started: usize,
        room: impl Fn() -> bool,
    ) -> bool {
        if active < started {
            self.most = started;
        }
        let t = now - self.since;
        if started >= self.most || t < Self::SETTLE || frames < self.frames + Self::FRAMES * active as u64 {
            return false;
        }
        let busy = (gpu - self.gpu) / t;
        if busy > Self::BUSY || !room() {
            // Asked again as the film changes.
            (self.since, self.frames, self.gpu) = (now, frames, gpu);
            return false;
        }
        (self.since, self.frames, self.gpu) = (now, frames, gpu);
        true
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
/// with [`ultrafast_gpu::Device::with_lanes`] (`workers + 1`) so each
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
    export_parts(device, base, doc, path, target, opts, workers, progress)
}

#[allow(clippy::too_many_arguments)]
fn export_parts(
    device: &ultrafast_gpu::Device,
    base: &Path,
    doc: &Document,
    path: &Path,
    target: Target,
    opts: ExportOptions,
    workers: Workers,
    mut progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    let clock = Clock::of(&target, &doc.format, &opts);
    // A short film is done before more workers would have warmed up.
    let most = match workers {
        Workers::Exactly(n) => n,
        Workers::Auto if clock.total < 2 * AUTO_PART => 1,
        Workers::Auto => {
            let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
            (cpus / 2).clamp(1, crate::estimate::MAX_WORKERS)
        }
    };
    let workers_at_first = match workers {
        Workers::Auto => 1,
        Workers::Exactly(_) => most,
    };
    let most = (most as u64).clamp(1, clock.total.max(1));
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
    if target.video.is_none() || target.container == Container::Gif || one {
        let mut r = Renderer::new_on_demand(device.fork().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        r.set_base_dir(base);
        return export_target(&mut r, doc, path, target, opts, progress);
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
    let workers_for = |frames: u64| match workers {
        Workers::Exactly(_) => most,
        Workers::Auto => most.min((frames / AUTO_PART).max(1)),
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
    let budget = device.memory_bytes() / 3 / most;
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
    let board = Board::new(&ranges, &there, splits);
    let gpu_us = AtomicU64::new(0);
    // Frames in finished parts, and in the part each worker is on.
    let finished = AtomicU64::new(reused);
    let current: Vec<AtomicU64> = (0..most).map(|_| AtomicU64::new(0)).collect();
    device.reset_peak();
    let empty = device.memory_live();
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
        tuned: true,
        gpu_us: Some(&gpu_us),
    };
    // A worker's own queue and renderer.
    let renderer_for = || -> Result<Renderer, String> {
        let lane = device.fork().map_err(|e| e.to_string())?;
        let mut r = Renderer::new_on_demand(lane).map_err(|e| e.to_string())?;
        r.set_base_dir(base);
        r.set_slot_budget(budget);
        Ok(r)
    };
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
        let mut timing = ExportTiming::default();
        let (mut renderer, mut last) = (None, None);
        // (None: it has left the board.)
        while let Some(taken) = board.take(last) {
            let start = taken.frames.start;
            let made = match renderer.take() {
                Some(r) => Ok(r),
                None => renderer_for(),
            };
            let result = made.and_then(|mut r| {
                // Alone, it waits for other programs; with others of this
                // export running, it leaves the film to them.
                r.set_memory_wait(match board.active() {
                    1 => opts.memory_wait,
                    _ => std::time::Duration::ZERO,
                });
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
            current.store(0, Ordering::Relaxed);
            match result {
                Ok((report, frames)) => {
                    timing.add(&report.timing);
                    finished.fetch_add(frames.end - frames.start, Ordering::Relaxed);
                    last = Some(frames.end);
                }
                // The renderer and what it held are gone by now.
                Err(e) if is_short(&e) => {
                    if e.contains(ultrafast_gpu::LEFT_ROOM) {
                        // (What it held goes back to the computer, for the
                        // others, who wait for it meanwhile.)
                        crate::memory::give_back();
                        ultrafast_gpu::let_go_of();
                    }
                    match board.short_of_memory(&taken) {
                        Short::Stop(left) => {
                            note(
                                &opts,
                                &format!("{e}\n  going on with {left} worker{}", if left == 1 { "" } else { "s" }),
                            );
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
        // (What it held goes back to the computer, for the others.)
        drop(renderer);
        crate::memory::give_back();
        timing
    };
    let mut timing = ExportTiming::default();
    let mut most_active = 0;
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
        crate::memory::workers_begin();
        let mut threads: Vec<_> = current.iter().take(workers_at_first).map(start_worker).collect();
        let mut ramp = Ramp::new(most as usize);
        while threads.iter().any(|t| !t.is_finished()) {
            std::thread::park_timeout(std::time::Duration::from_millis(250));
            let on: u64 = current.iter().map(|d| d.load(Ordering::Relaxed)).sum();
            let frames = finished.load(Ordering::Relaxed) + on;
            progress(frames, clock.total);
            if workers == Workers::Auto
                && threads.len() < current.len()
                && board.has_work()
                && ramp.another(
                    start.elapsed().as_secs_f64(),
                    frames,
                    gpu_us.load(Ordering::Relaxed) as f64 / 1e6,
                    board.active(),
                    threads.len(),
                    || {
                        let m = device.memory_state();
                        let each = device.memory_peak().saturating_sub(empty) / board.active().max(1) as u64;
                        // Room for one more of what these take, and then some:
                        // heavier frames may come.
                        m.free() > each / 4 * 5 + m.total / 16
                    },
                )
            {
                threads.push(start_worker(&current[threads.len()]));
            }
        }
        most_active = threads.len();
        for t in threads {
            timing.add(&t.join().unwrap_or_default());
        }
    });
    if let Some(e) = board.failed() {
        if let Some((s, _)) = &*pieces.shelf() {
            let frames = s.frames() + resume::unfinished_frames(&parts_dir);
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
    let way = way_now().unwrap_or(Way::Other);
    // What the film is put together from, and the frames each has.
    let parts: Vec<std::ops::Range<u64>> = match way {
        Way::Nvenc => {
            let made = pieces.finished().into_iter().chain(kept);
            // (One that was made twice counts once.)
            let all: std::collections::BTreeMap<u64, u64> = made.map(|p| (p.start, p.end)).collect();
            all.into_iter().map(|(a, b)| off_clock(&(a..b))).collect()
        }
        Way::Other => board.finished(),
    };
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
        let sound = match target.audio {
            Some(_) => audio_wav(base, doc, clock.span(), path)?,
            None => None,
        };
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
        workers: most_active,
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
        return crate::mux::join(parts, film, path, target, clock.first, wav);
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

    #[test]
    fn workers_are_added_while_the_gpu_has_time_and_room() {
        let mut r = Ramp::new(4);
        let room = || true;
        // Not before the first has settled.
        assert!(!r.another(1.0, 100, 0.1, 1, 1, room));
        assert!(r.another(3.0, 300, 0.3, 1, 1, room));
        // The new one settles too, in frames where they are slow.
        assert!(!r.another(6.5, 310, 0.5, 2, 2, room));
        assert!(r.another(9.0, 320, 0.8, 2, 2, room));
        // A busy GPU, or no room: not now, but asked again later.
        assert!(!r.another(12.0, 400, 6.0, 3, 3, room));
        assert!(!r.another(15.0, 500, 6.5, 3, 3, || false));
        assert!(r.another(18.0, 600, 7.0, 3, 3, room));
        // No more than the most.
        assert!(!r.another(30.0, 900, 8.0, 4, 4, room));
        // Once one has stopped for lack of memory, none are added.
        let mut r = Ramp::new(8);
        assert!(!r.another(10.0, 900, 1.0, 2, 3, room));
        assert!(!r.another(20.0, 1900, 2.0, 3, 3, room));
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
