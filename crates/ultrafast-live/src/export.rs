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
use crate::output::{Container, Quality, Settings, Target, VideoCodec};
use crate::parts::{self, Board, Short};
use crate::resume::{self, Shelf};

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

/// Which finished parts of an export are kept beside its file (in
/// `film.parts` by `film.mp4`) and used again by the next export of it, as
/// far as they show the same picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Keep {
    /// None.
    #[default]
    Nothing,
    /// Those of an export that stopped before it was done.
    Unfinished,
    /// Those of a finished one too: exporting it again renders only what
    /// changed.
    Always,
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
    e.contains("out of GPU memory")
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
struct Costs(f64, ultrafast_render::FrameReport);

impl Costs {
    fn print(&self, gpu_ms: f64) {
        if std::env::var_os("ULTRAFAST_DEBUG_FRAMES").is_none() {
            return;
        }
        let Costs(t, r) = self;
        eprintln!(
            "frame: t={t:.4} cpu {:.2} ms (plan {:.2}), submit {:.2} ms, gpu {gpu_ms:.2} ms, samples {}, kernels {}, once {}",
            r.cpu_encode_ms, r.plan_ms, r.submit_ms, r.mb_samples, r.kernels_run, r.mb_once
        );
    }
}

impl ExportTiming {
    /// One line: per-frame milliseconds of each part.
    pub fn summary(&self, frames: u64) -> String {
        let ms = |s: f64| s * 1000.0 / frames.max(1) as f64;
        format!(
            "per frame: cpu {:.1} ms (media {:.1} ms, of it images {:.1} ms), gpu {:.1} ms, waiting on gpu {:.1} ms, \
             encoder {:.1} ms (waiting on it {:.1} ms), uploads {:.2} MB",
            ms(self.render_cpu),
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
fn mp4_clock(fps: f64) -> (u32, u32) {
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
    if nvenc::takes(target) && std::env::var_os("ULTRAFAST_NVENC").is_none_or(|v| v != "0") {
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
    let out = Partial::new(path, &target);
    let mut report = export_target_as(renderer, doc, &out.file, target, opts, progress, Run::file(&opts))?;
    report.bytes = out.finish()?;
    Ok(report)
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
    /// Joined as it is by ffmpeg's concat demuxer, which lines runs up by
    /// their decode times: no B-frames, so those are the frames' own times
    /// (whichever encoder, NVENC or ffmpeg's, wrote each run).
    Run,
}

/// One run of frames to write: what of the export it is, and when to stop.
#[derive(Clone, Copy)]
struct Run<'a> {
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
    whole: Whole,
    deadline: Option<Instant>,
    cancel: Option<&'static AtomicBool>,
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
            deadline: opts.deadline,
            cancel: opts.cancel,
            board: None,
            tuned: false,
            gpu_us: None,
        }
    }

    /// Whether to render the run's frame `i`, or it ends there. Asked before
    /// every frame.
    fn go_on(&self, i: u64) -> Result<bool, String> {
        let set = |f: Option<&AtomicBool>| f.is_some_and(|f| f.load(Ordering::Relaxed));
        if set(self.cancel) || set(self.board.map(|(b, _)| &b.stop)) {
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

/// `doc` with the motion blur `target`'s quality level renders it with
/// (None: as it is).
fn tuned(doc: &Document, target: &Target) -> Option<Document> {
    let fmt = doc.format;
    let mb = target.quality.motion_blur(fmt.motion_blur);
    (mb != fmt.motion_blur.filter(|m| m.samples > 1)).then(|| {
        let mut d = doc.fork();
        d.format.motion_blur = mb;
        d
    })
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
    let end = opts.end.unwrap_or(fmt.duration).min(fmt.duration);
    let clock = Clock::new(target.fps, opts.start, end);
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
    if nvenc::takes(&target) && std::env::var_os("ULTRAFAST_NVENC").is_none_or(|v| v != "0") {
        match nvenc::export(renderer, doc, path, target, clock, progress, run) {
            Ok(r) => return Ok(r),
            Err(nvenc::Error::Unavailable(e)) => note(
                &opts,
                &format!("NVENC unavailable ({e}); exporting through ffmpeg with readbacks"),
            ),
            Err(nvenc::Error::Failed(e)) => return Err(e),
        }
    }
    export_ffmpeg(renderer, doc, path, target, clock, opts, progress, run)
}

/// A temporary file, taken away when nothing needs it any more, however the
/// export ends.
struct Temp(PathBuf);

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
    let wav = Temp(beside_dir(beside).join(format!(
        ".ultrafast-export-{}-{}.wav",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    )));
    write_wav_f32(&wav, &mix.render(a, b.saturating_sub(a))).map_err(|e| e.to_string())?;
    Ok(Some(Sound {
        wav,
        loudness: mix.loudness,
    }))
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
fn ffmpeg_command() -> std::process::Command {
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
            if !run.go_on(i).map_err(Stop::Ours)? {
                break;
            }
            let c0 = Instant::now();
            let (px, _) = renderer
                .render_readback(doc, clock.time(i), readback, !v.alpha)
                .map_err(|e| Stop::Ours(e.to_string()))?;
            timing.render_cpu += c0.elapsed().as_secs_f64();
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
                if !run.go_on(i)? {
                    break;
                }
                let frame = writer.frame().map_err(|e| e.to_string())?;
                let c0 = Instant::now();
                let (sub, _) = renderer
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
    use ultrafast_gpu::{Bindings, BufferBinding};
    use ultrafast_media::EncodeRate;
    use ultrafast_media::nvenc::Encoder;

    pub enum Error {
        /// No encoder could be opened (no NVIDIA driver, no NVENC, no
        /// external memory): the caller falls back.
        Unavailable(String),
        Failed(String),
    }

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
    /// The first decoding time in the transport stream (90 kHz): its clock
    /// reference runs a little ahead, and stays positive.
    const TS_START: u64 = 90_000;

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
    /// [`ffmpeg::nvenc_b_frames`]), and none in the runs of a parallel
    /// export (see [`Whole::Run`]).
    fn rate(t: &Target, whole: Whole) -> EncodeRate {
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
            multipass: t.quality == Quality::Master,
            b_frames: if whole == Whole::File {
                ffmpeg::nvenc_b_frames(codec)
            } else {
                0
            },
            gop: ffmpeg::GOP,
            key_qp_delta: if codec == VideoCodec::H264 { KEY_QP_DELTA } else { 0 },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export(
        renderer: &mut Renderer,
        doc: &Document,
        path: &Path,
        t: Target,
        clock: Clock,
        progress: &mut dyn FnMut(u64, u64),
        run: Run,
    ) -> Result<ExportReport, Error> {
        let total = clock.total;
        let codec = match t.codec() {
            Some(VideoCodec::Hevc) => ultrafast_media::Codec::Hevc,
            _ => ultrafast_media::Codec::H264,
        };
        let in_flight = in_flight();
        let rate = rate(&t, run.whole);
        // Input buffers: frames on the GPU, queued, being handed over, and
        // held by the encoder until their bitstream is read.
        let slots = in_flight + QUEUED + 1 + ultrafast_media::nvenc::frames_held(&rate);
        let mut enc = Encoder::new(renderer.device(), t.width, t.height, t.fps, codec, rate, slots).map_err(|e| {
            // A full GPU is no reason to encode another way.
            if is_out_of_memory(&e) {
                Error::Failed(e)
            } else {
                Error::Unavailable(e)
            }
        })?;
        let failed = |e: String| Error::Failed(e);
        // ffmpeg only muxes: the video stream is copied as NVENC wrote it,
        // in a transport stream that gives each frame its times (with
        // B-frames, decode order is not display order).
        let sound = if t.audio.is_some() {
            audio_wav(renderer.base_dir(), doc, clock.span(), path).map_err(failed)?
        } else {
            None
        };
        let loudness = sound.as_ref().and_then(|s| s.loudness);
        let wav = sound.map(|s| s.wav);
        let mut args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-y", "-f", "mpegts", "-i", "-"]
            .map(String::from)
            .to_vec();
        if let Some(wav) = &wav {
            args.extend(["-i".into(), wav.to_string_lossy().into_owned()]);
            // The mix is exactly as long as the frames (no -shortest: with
            // a raw stream copied in, it cut the audio short).
            args.extend(["-map", "0:v", "-map", "1:a"].map(String::from));
            args.extend(ffmpeg::audio_args(&t));
        }
        // Frame times on a 1/30000-style clock (what editors and stream
        // joins expect): the 90 kHz times below land on it exactly. (No
        // setts filter: given only a duration, ffmpeg 9 sets every
        // packet's PTS to its DTS, which undoes the reordering.)
        let (timescale, _) = mp4_clock(t.fps);
        args.extend(["-c:v", "copy"].map(String::from));
        // The stream says BT.709 (the encoder's VUI); newer ffmpeg doesn't
        // carry that from a copied stream to the container.
        args.extend(ffmpeg::BT709_TAGS.map(String::from));
        if t.container != Container::Mkv {
            args.extend(["-video_track_timescale".into(), timescale.to_string()]);
        }
        args.extend(ffmpeg::mux_args(&t, clock.first));
        if codec == ultrafast_media::Codec::Hevc && t.container != Container::Mkv {
            args.extend(["-tag:v", "hvc1"].map(String::from));
        }
        args.push(path.to_string_lossy().into_owned());
        let mut child = ffmpeg_command()
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| failed(format!("cannot start ffmpeg to mux: {e}")))?;
        let stdin = child.stdin.take().unwrap();
        let mut ts = crate::ts::TsWriter::new(
            std::io::BufWriter::with_capacity(1 << 20, stdin),
            match codec {
                ultrafast_media::Codec::H264 => crate::ts::Stream::H264,
                ultrafast_media::Codec::Hevc => crate::ts::Stream::Hevc,
            },
        );
        // Frame i is shown at i and decoded in turn, shifted by the frames
        // the encoder may reorder so decoding never comes after showing;
        // ffmpeg starts the file at the first frame's time.
        let step = 90_000.0 / t.fps;
        let reorder = enc.b_frames() as f64;
        let mut decoded = 0u64;
        let mut write = |p: ultrafast_media::nvenc::Packet| {
            let pts = ((p.frame as f64 + reorder) * step).round() as u64 + TS_START;
            let dts = (decoded as f64 * step).round() as u64 + TS_START;
            decoded += 1;
            ts.write(p.data, pts, dts, p.key).map_err(|e| format!("muxer: {e}"))
        };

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
        // NVENC runs on its own thread: handing it frames and taking their
        // bitstreams overlaps rendering the next ones. This thread waits for
        // each frame's GPU work, then queues the frame's buffer for it.
        let result = std::thread::scope(|scope| -> Result<(), String> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<usize>(QUEUED);
            let (enc, write, encoded) = (&mut enc, &mut write, &encoded);
            let worker = scope.spawn(move || -> Result<f64, String> {
                let mut busy = 0.0;
                for slot in rx {
                    let e0 = Instant::now();
                    enc.encode(slot, &mut *write)?;
                    busy += e0.elapsed().as_secs_f64();
                    encoded.fetch_add(1, Ordering::Relaxed);
                }
                enc.finish(&mut *write)?;
                Ok(busy)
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
                    if !run.go_on(i)? {
                        break;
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
        drop(write);
        if result.is_err() {
            // Not a film to finish.
            let _ = child.kill();
        }
        // Closing the pipe ends the stream; ffmpeg then finishes the file.
        let flushed = ts.flush().map_err(|e| format!("muxer: {e}"));
        drop(ts);
        let status = child.wait().map_err(|e| failed(e.to_string()))?;
        drop(wav);
        result.map_err(failed)?;
        if !status.success() {
            return Err(failed(format!("ffmpeg (mux) failed ({status})")));
        }
        flushed.map_err(failed)?;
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
    mut progress: impl FnMut(u64, u64),
) -> Result<ExportReport, String> {
    let target = opts.settings.resolve(Some(path), &doc.format)?;
    let fmt = doc.format;
    let end = opts.end.unwrap_or(fmt.duration).min(fmt.duration);
    let clock = Clock::new(target.fps, opts.start, end);
    let base = doc_path.parent().unwrap_or(Path::new(".")).to_path_buf();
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
    let parts_kept = opts.keep != Keep::Nothing;
    if parts_kept && (target.video.is_none() || target.container == Container::Gif || target.container.is_sequence()) {
        return Err(format!(
            "only video files are exported in parts to keep, not {}",
            target.label()
        ));
    }
    if target.video.is_none() || target.container == Container::Gif || (most == 1 && !parts_kept) {
        let mut r = Renderer::new_on_demand(device.fork().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        r.set_base_dir(&base);
        return export_target(&mut r, doc, path, target, opts, progress);
    }
    let sequence = target.container.is_sequence();
    // Parts that aren't to be kept stay apart from those that were.
    let parts_dir = path.with_extension(if parts_kept { "parts" } else { "partial.parts" });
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
    // Parts go by their first frame on the output's own clock, whatever
    // range of it is exported.
    let name_of = |start: u64| format!("part{:07}.{}", clock.first + start, target.container.name());
    let file_of = |start: u64| match sequence {
        true => path.to_path_buf(),
        false => parts_dir.join(name_of(start)),
    };
    let own = tuned(doc, &target);
    let film = own.as_ref().unwrap_or(doc);
    // What earlier exports left that still holds.
    let whole = 0..clock.total;
    // Shot by shot, so one that changes is rendered again alone.
    let by_shot = (parts_kept && film.uses_shots()).then(|| {
        let mut d = film.clone();
        // (Words that can't be read are reported where it renders.)
        let _ = d.load_cues(&base);
        d.with_shots().doc
    });
    let keys = parts_kept.then(|| resume::Keys::new(by_shot.as_ref().unwrap_or(film), &base, &target, &device.name()));
    let key_of = |frames: &std::ops::Range<u64>| {
        keys.as_ref()
            .map(|k| k.part(clock.time(frames.start), clock.time(frames.end - 1)))
            .unwrap_or_default()
    };
    let shelf = std::sync::Mutex::new(parts_kept.then(|| Shelf::open(&parts_dir)));
    let on_clock = |f: &std::ops::Range<u64>| clock.first + f.start..clock.first + f.end;
    let off_clock = |f: &std::ops::Range<u64>| f.start - clock.first..f.end - clock.first;
    let mut kept: Vec<std::ops::Range<u64>> = match &*shelf.lock().unwrap() {
        Some(s) => s
            .usable(&on_clock(&whole), |f| key_of(&off_clock(f)))
            .into_iter()
            .filter(|(f, name)| *name == name_of(off_clock(f).start))
            .map(|(f, _)| off_clock(&f))
            .collect(),
        None => Vec::new(),
    };
    kept.sort_by_key(|f| f.start);
    let reused: u64 = kept.iter().map(|f| f.end - f.start).sum();
    let cuts = crate::estimate::cuts(film, clock.fps, clock.first, clock.first + clock.total);
    let cuts: Vec<u64> = cuts.iter().map(|c| c - clock.first).collect();
    // As many parts as the workers make of the whole film, or what is left.
    let workers_for = |frames: u64| match workers {
        Workers::Exactly(_) => most,
        Workers::Auto => most.min((frames / AUTO_PART).max(1)),
    };
    let ranges: Vec<std::ops::Range<u64>> = resume::gaps(&whole, &kept)
        .iter()
        .flat_map(|gap| parts::split_at(gap, workers_for(gap.end - gap.start), &cuts))
        .collect();
    let budget = device.memory_bytes() / 3 / most;
    // Forks share the device's counters: one delta counts every worker.
    let before = device.stats();
    let start = Instant::now();
    // Starting a part in the middle of a simulation replays it from its
    // start: those films keep to the parts they were cut into.
    let board = Board::new(&ranges, &kept, !resume::simulated(film));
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
        deadline: opts.deadline,
        cancel: opts.cancel,
        board: None,
        tuned: true,
        gpu_us: Some(&gpu_us),
    };
    // A worker's own queue and renderer.
    let renderer_for = || -> Result<Renderer, String> {
        let lane = device.fork().map_err(|e| e.to_string())?;
        let mut r = Renderer::new_on_demand(lane).map_err(|e| e.to_string())?;
        r.set_base_dir(&base);
        r.set_slot_budget(budget);
        Ok(r)
    };
    // One worker: parts one after another until none are left.
    let work = |current: &AtomicU64| -> ExportTiming {
        let mut timing = ExportTiming::default();
        let (mut renderer, mut last) = (None, None);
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
                part.finish()?;
                Ok(report)
            });
            current.store(0, Ordering::Relaxed);
            match result {
                Ok(report) => {
                    timing.add(&report.timing);
                    let frames = board.done(start);
                    if let Some(s) = shelf.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
                        && let Err(e) = s.put(&name_of(start), on_clock(&frames), key_of(&frames))
                    {
                        note(&opts, &format!("{e}: this part will not be kept"));
                    }
                    finished.fetch_add(frames.end - frames.start, Ordering::Relaxed);
                    last = Some(frames.end);
                }
                // The renderer and what it held are gone by now.
                Err(e) if is_out_of_memory(&e) => match board.short_of_memory(&taken) {
                    Short::Stop(left) => {
                        note(
                            &opts,
                            &format!("{e}\n  going on with {left} worker{}", if left == 1 { "" } else { "s" }),
                        );
                        return timing;
                    }
                    Short::Again => last = None,
                    Short::Fail => {
                        board.fail(e);
                        return timing;
                    }
                },
                Err(e) => {
                    board.fail(e);
                    break;
                }
            }
        }
        board.leave();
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
            let (work, board) = (&work, &board);
            scope.spawn(move || {
                let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(current)));
                done.unwrap_or_else(|p| {
                    board.fail(format!("a worker stopped: {}", panic_text(&p)));
                    ExportTiming::default()
                })
            })
        };
        let mut threads: Vec<_> = current.iter().take(workers_at_first).map(start_worker).collect();
        let mut ramp = Ramp::new(most as usize);
        while threads.iter().any(|t| !t.is_finished()) {
            std::thread::sleep(std::time::Duration::from_millis(250));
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
        if let Some(s) = &*shelf.lock().unwrap_or_else(|e| e.into_inner())
            && s.frames() > 0
        {
            note(
                &opts,
                &format!(
                    "{} of {} frames are kept in {}: the same command goes on from there",
                    s.frames().min(clock.total),
                    clock.total,
                    parts_dir.display()
                ),
            );
        }
        return Err(e);
    }
    let stats = device.stats() - before;
    let readbacks = stats.readbacks;
    timing.upload_bytes = stats.upload_bytes;
    progress(clock.total, clock.total);
    let mut loudness = None;
    if sequence {
        write_sidecar(&base, doc, path, &target, clock, &opts.settings)?;
    } else {
        // Join the runs as they are and add the soundtrack.
        let list = parts_dir.join("parts.txt");
        let entries: String = board
            .finished()
            .iter()
            .map(|r| format!("file '{}'\n", file_of(r.start).file_name().unwrap().to_string_lossy()))
            .collect();
        std::fs::write(&list, entries).map_err(|e| e.to_string())?;
        let sound = if target.audio.is_some() {
            audio_wav(&base, doc, clock.span(), path)?
        } else {
            None
        };
        loudness = sound.as_ref().and_then(|s| s.loudness);
        let wav = sound.map(|s| s.wav);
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
            args.extend(ffmpeg::audio_args(&target));
        }
        args.extend(["-c:v", "copy"].map(String::from));
        if matches!(target.container, Container::Mp4 | Container::Mov) {
            args.extend(["-video_track_timescale".to_string(), mp4_clock(clock.fps).0.to_string()]);
        }
        args.extend(ffmpeg::mux_args(&target, clock.first));
        args.push(out.file.to_string_lossy().into_owned());
        let r = run_ffmpeg(&args, "join the runs");
        drop(wav);
        r?;
    }
    let bytes = out.finish()?;
    match opts.keep {
        Keep::Always => {
            // Those the film has now, and no others.
            let names = board.finished().iter().map(|r| name_of(r.start)).collect();
            if let Some(s) = shelf.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                s.keep_only(&names)?;
            }
        }
        _ => scratch.clear(),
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
            drop(Scratch { dir, keep: false, _unfinished: None, _lock: None });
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
    use std::io::Write;
    match opts.tell {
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
