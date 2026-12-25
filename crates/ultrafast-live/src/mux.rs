//! Where a hardware encoder's frames go: ffmpeg, which puts them in a file
//! with the sound as they are, and files of their own that read back to
//! where they end, however the export ended.

use crate::export::{Temp, Unjoined, ffmpeg_command, mp4_clock};
use crate::ffmpeg;
use crate::mp4::Film;
use crate::output::{Container, Target, VideoCodec};
use crate::ts::{Stream, TsReader, TsWriter};
use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::time::{Duration, Instant};

/// The first decoding time in the transport stream (90 kHz): its clock
/// reference runs a little ahead, and stays positive.
const START: u64 = 90_000;

/// The time of frame `i` of a stream at `fps` on the 90 kHz clock.
pub(crate) fn time_of(i: u64, fps: f64) -> u64 {
    (i as f64 * (90_000.0 / fps)).round() as u64 + START
}

/// The frame whose time is `t`: [`time_of`] back.
fn frame_at(t: u64, fps: f64) -> u64 {
    (t.saturating_sub(START) as f64 * fps / 90_000.0).round() as u64
}

/// The kind of stream `t` has.
pub(crate) fn stream_of(t: &Target) -> Stream {
    match t.codec() {
        Some(VideoCodec::Hevc) => Stream::Hevc,
        _ => Stream::H264,
    }
}

/// A film larger than this has room left for its index, which is written there
/// once it is known: ffmpeg would write all of the film again to put it first
/// (seconds, of some gigabytes).
const LARGE: u64 = 1 << 28;

/// The bytes to leave in front of a film of so many frames for its index
/// (None: it isn't large, or has none).
fn index_room(t: &Target, frames: u64) -> Option<u64> {
    // (About what films come to at the level's quality.)
    let bytes = t.width as u64 * t.height as u64 * frames / 64;
    if bytes < LARGE || !matches!(t.container, Container::Mp4 | Container::Mov) {
        return None;
    }
    let sound = t.audio.map_or(0.0, |_| frames as f64 / t.fps.max(1e-6));
    Some(index_bytes(frames, sound))
}

/// The most an index takes for so many frames and seconds of sound.
fn index_bytes(frames: u64, sound: f64) -> u64 {
    /// The most packets of sound there are in a second.
    const PACKETS: f64 = 100.0;
    // For a frame: its size (4), its times (8 + 8), its place in the file
    // (8 + 12) and its kind (4 + 1). A packet of sound has fewer.
    (frames + (sound * PACKETS) as u64) * 48 + (1 << 16)
}

/// ffmpeg putting encoded frames into a file, with the sound. It only
/// muxes: the stream is copied as it was encoded, in a transport stream
/// that gives each frame its times (with B-frames, decode order is not
/// display order).
pub(crate) struct Mux {
    child: Child,
    ts: TsWriter<BufWriter<ChildStdin>>,
    _sound: Option<Temp>,
}

impl Mux {
    /// Starts writing `path`; its first frame is `first` on the film's own
    /// clock, and it has `total` of them.
    pub fn start(path: &Path, t: &Target, (first, total): (u64, u64), sound: Option<Temp>) -> Result<Mux, String> {
        let mut args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-y", "-f", "mpegts", "-i", "-"]
            .map(String::from)
            .to_vec();
        if let Some(wav) = &sound {
            args.extend(["-i".into(), wav.to_string_lossy().into_owned()]);
            // The mix is exactly as long as the frames (no -shortest: with
            // a raw stream copied in, it cut the audio short).
            args.extend(["-map", "0:v", "-map", "1:a"].map(String::from));
            args.extend(ffmpeg::audio_args(t));
        }
        // Frame times on a 1/30000-style clock (what editors and stream
        // joins expect): the 90 kHz times land on it exactly. (No setts
        // filter: given only a duration, ffmpeg 9 sets every packet's PTS
        // to its DTS, which undoes the reordering.)
        let (timescale, _) = mp4_clock(t.fps);
        args.extend(["-c:v", "copy"].map(String::from));
        // The stream says BT.709 (the encoder's VUI); newer ffmpeg doesn't
        // carry that from a copied stream to the container.
        args.extend(ffmpeg::BT709_TAGS.map(String::from));
        if t.container != Container::Mkv {
            args.extend(["-video_track_timescale".into(), timescale.to_string()]);
        }
        match index_room(t, total) {
            Some(bytes) => args.extend(["-moov_size".into(), bytes.to_string()]),
            None => args.extend(ffmpeg::mux_args(t, first)),
        }
        let stream = stream_of(t);
        if stream == Stream::Hevc && t.container != Container::Mkv {
            args.extend(["-tag:v", "hvc1"].map(String::from));
        }
        args.push(path.to_string_lossy().into_owned());
        let mut child = ffmpeg_command()
            .args(&args)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start ffmpeg to mux: {e}"))?;
        let stdin = child.stdin.take().unwrap();
        Ok(Mux {
            child,
            ts: TsWriter::new(BufWriter::with_capacity(1 << 20, stdin), stream),
            _sound: sound,
        })
    }

    pub fn write(&mut self, data: &[u8], pts: u64, dts: u64, key: bool) -> Result<(), String> {
        self.ts.write(data, pts, dts, key).map_err(|e| format!("muxer: {e}"))
    }

    /// Ends the film, and waits until its file is whole.
    pub fn finish(mut self) -> Result<(), String> {
        let flushed = self.ts.flush().map_err(|e| format!("muxer: {e}"));
        // Closing the pipe ends the stream; ffmpeg then finishes the file.
        drop(self.ts);
        let status = self.child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("ffmpeg (mux) failed ({status})"));
        }
        flushed
    }

    /// It is not a film to finish.
    pub fn stop(mut self) {
        let _ = self.child.kill();
        drop(self.ts);
        let _ = self.child.wait();
    }
}

/// Encoded frames in a file of their own: a part of an export.
pub(crate) struct Track {
    ts: TsWriter<BufWriter<File>>,
    flushed: Instant,
}

impl Track {
    /// How long frames may stay in this process, where a crash loses them.
    const HOLD: Duration = Duration::from_secs(1);

    pub fn create(path: &Path, stream: Stream) -> io::Result<Track> {
        Ok(Track {
            ts: TsWriter::new(BufWriter::with_capacity(1 << 20, File::create(path)?), stream),
            flushed: Instant::now(),
        })
    }

    /// Takes a frame. Whether everything so far is in the file now.
    pub fn write(&mut self, data: &[u8], pts: u64, dts: u64, key: bool) -> io::Result<bool> {
        self.ts.write(data, pts, dts, key)?;
        let flush = self.flushed.elapsed() >= Self::HOLD;
        if flush {
            self.ts.flush()?;
            self.flushed = Instant::now();
        }
        Ok(flush)
    }

    /// Everything is in the file.
    pub fn flush(&mut self) -> io::Result<()> {
        self.ts.flush()
    }

    /// Everything is in the file, also if the machine stops now.
    pub fn finish(mut self) -> io::Result<()> {
        self.ts.flush()?;
        self.ts.get_ref().get_ref().sync_data()
    }
}

/// Where the frames of a part are.
pub(crate) enum Source {
    /// In a file [`Track`] wrote.
    File(PathBuf),
    /// In the film that was there before, from this frame of its own on.
    Film(u64),
}

impl Source {
    fn name(&self) -> String {
        match self {
            Source::File(path) => path.display().to_string(),
            Source::Film(_) => "the film that is there".into(),
        }
    }
}

/// Puts the parts of an export (where each is, and the frames it holds, in
/// order) into one film: its first frame on its own clock, and how many it
/// has. `film` is the one that was there before.
pub(crate) fn join(
    parts: &[(Source, std::ops::Range<u64>)],
    mut film: Option<Film>,
    path: &Path,
    t: &Target,
    clock: (u64, u64),
    sound: Option<Temp>,
) -> Result<(), Unjoined> {
    let mut mux = Mux::start(path, t, clock, sound).map_err(Unjoined::Other)?;
    let written = (|| -> Result<(), Unjoined> {
        for (n, (source, frames)) in parts.iter().enumerate() {
            let damaged = |e: String| Unjoined::Damaged(n, format!("{}: {e}", source.name()));
            let mut units = match source {
                Source::File(path) => {
                    let f = File::open(path).map_err(|e| damaged(e.to_string()))?;
                    Some(TsReader::new(BufReader::with_capacity(1 << 20, f)))
                }
                Source::Film(_) => None,
            };
            // A part's times count from its own first frame, and every part
            // was made with the same settings: decoded in turn, and shown as
            // many frames later as the part says.
            for i in frames.clone() {
                let of_part = i - frames.start;
                let (data, shown, key) = match (&mut units, source, &mut film) {
                    (Some(units), _, _) => {
                        let (u, _) = units
                            .next_unit()
                            .map_err(|e| damaged(e.to_string()))?
                            .ok_or_else(|| damaged(format!("frame {i} is missing")))?;
                        (u.data, frame_at(u.pts, t.fps), u.key)
                    }
                    (None, Source::Film(from), Some(film)) => {
                        let u = film.unit(from + of_part).map_err(|e| damaged(e.to_string()))?;
                        (u.data, of_part.saturating_add_signed(u.later), u.key)
                    }
                    _ => return Err(damaged("it is gone".into())),
                };
                let pts = time_of(frames.start + shown, t.fps);
                mux.write(&data, pts, time_of(i, t.fps), key).map_err(Unjoined::Other)?;
            }
        }
        Ok(())
    })();
    match written {
        Ok(()) => mux.finish().map_err(Unjoined::Other),
        // A dead ffmpeg shows up as a broken pipe: its own error is the one.
        Err(Unjoined::Other(e)) => Err(Unjoined::Other(mux.finish().err().unwrap_or(e))),
        Err(e) => {
            mux.stop();
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a large film has room left for its index, and it fits there: with
    /// a place in the file, a size and two times of its own for every frame.
    #[test]
    fn a_large_film_has_room_for_its_index() {
        let of = |settings: serde_json::Value, width, height| {
            let format = ultrafast_graph::Format {
                width,
                height,
                fps: 60.0,
                duration: 1.0,
                motion_blur: None,
            };
            let s = crate::output::Settings::from_json(&settings).unwrap();
            s.resolve(None, &format).unwrap()
        };
        let mp4 = serde_json::json!({});
        assert_eq!(index_room(&of(mp4.clone(), 320, 180), 6_000), None);
        assert_eq!(index_room(&of(mp4.clone(), 3840, 2160), 60), None);
        assert!(index_room(&of(mp4, 3840, 2160), 6_000).is_some());
        let mkv = serde_json::json!({"format": "mkv"});
        assert_eq!(index_room(&of(mkv, 3840, 2160), 6_000), None);
        if !ffmpeg::encoder_opens("libx264") {
            return;
        }
        let dir = std::env::temp_dir().join(format!("ultrafast-mux-index-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let film = dir.join("film.mp4");
        let (picture, sound) = (
            "color=size=64x64:rate=60:duration=200",
            "sine=duration=200:sample_rate=96000",
        );
        let made = std::process::Command::new("ffmpeg")
            .args([
                "-v", "error", "-y", "-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", sound,
            ])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-bf",
                "2",
                "-g",
                "30",
                "-c:a",
                "aac",
            ])
            .args(["-moov_size", &index_bytes(12_000, 200.0).to_string()])
            .arg(&film)
            .status();
        assert!(made.is_ok_and(|s| s.success()));
        let bytes = std::fs::read(&film).unwrap();
        assert_eq!(&bytes[36..40], b"moov", "the index comes first");
        let mut film = Film::open(&film).unwrap();
        assert_eq!(film.frames(), 12_000);
        assert!(film.unit(11_999).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn times_go_back_to_frames() {
        for fps in [23.976, 24.0, 25.0, 29.97, 30.0, 59.94, 60.0, 120.0] {
            for i in (0..2000).chain([100_000, 1_000_000]) {
                assert_eq!(frame_at(time_of(i, fps), fps), i, "{fps} fps");
            }
        }
    }
}
