//! The pieces a film is encoded in. Each is encoded on its own, whatever
//! comes before it, and where they start depends on the film alone: at its
//! cuts, and in between every so often. So the same frames come out the same
//! in a film made in one go, by several workers, or around what an earlier
//! export left, and a film that is mended is the film rendered whole.
//!
//! What is kept of an export is kept by the piece, in a file each.

use crate::export::Clock;
use crate::output::{Rate, Target, VideoCodec};
use crate::parts::PART_FRAMES;
use crate::resume::{Keys, Shelf};
use crate::scenes::scenes;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use ultrafast_graph::Document;

/// The frames of a piece in a long shot: the encoder's key-frame interval,
/// so that pieces cost no extra key frames there.
const LONG: u64 = crate::ffmpeg::GOP as u64;

/// The fewest frames a piece has at `fps`, two seconds': shorter shots share
/// one, as each piece has an encoder of its own (and opening and closing one
/// takes some 50 ms of the processor).
fn short(fps: f64) -> u64 {
    ((fps * 2.0).round() as u64).max(24)
}

/// Whether `target` can be encoded in pieces. Not where the encoder has to
/// see the whole film, to keep to an average or a limit, or is not one that
/// starts anew.
pub fn apply(target: &Target) -> bool {
    target.video.is_some_and(|v| {
        matches!(v.codec, VideoCodec::H264 | VideoCodec::Hevc)
            && !v.alpha
            && !matches!(v.rate, Some(Rate::Bitrate(_)))
            && v.max_bitrate.is_none()
    })
}

/// Where the pieces of `film` start when it is exported as `target`, but for
/// the first: frames of the output's own clock, in order.
pub fn starts(film: &Document, target: &Target) -> Vec<u64> {
    if !apply(target) {
        return Vec::new();
    }
    let fps = film.format.fps.max(1e-6);
    // The first frame at another rate that shows a frame of the film's.
    let on_clock = |f: u64| (f as f64 / fps * target.fps - 1e-6).ceil().max(0.0) as u64;
    let shots: Vec<Range<u64>> = scenes(film)
        .into_iter()
        .map(|s| on_clock(s.first)..on_clock(s.end))
        .collect();
    let total = on_clock(film.format.frame_count());
    let short = short(target.fps);
    let mut out: Vec<u64> = Vec::new();
    let mut add = |from: u64, to: u64| {
        if to <= from {
            return;
        }
        // (A short one goes with the one before it.)
        let mut at = match out.last() {
            Some(l) if from < l + short => l + LONG,
            _ => {
                out.push(from);
                from + LONG
            }
        };
        while at + short <= to {
            out.push(at);
            at += LONG;
        }
    };
    let mut at = 0;
    for s in &shots {
        add(at, s.start);
        add(s.start, s.end);
        at = s.end;
    }
    add(at, total);
    out.retain(|s| *s > 0);
    out
}

/// The pieces of a run of an export's frames: `starts` are of the output's
/// own clock, `run` as well.
pub fn within(starts: &[u64], run: &Range<u64>) -> Vec<Range<u64>> {
    let inside = starts.iter().copied().filter(|s| *s > run.start && *s < run.end);
    let mut out = Vec::new();
    let mut from = run.start;
    for s in inside.chain([run.end]) {
        if s > from {
            out.push(from..s);
            from = s;
        }
    }
    out
}

/// Of these parts, in order, the film's own `pieces`: whole, or as far as
/// exports that stopped got with them. Others may show the same frames, but
/// the film rendered whole has no pieces like them.
pub fn own(parts: Vec<Range<u64>>, pieces: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::new();
    for p in parts {
        let next = pieces.partition_point(|o| o.start <= p.start);
        let Some(piece) = next.checked_sub(1).map(|i| &pieces[i]) else {
            continue;
        };
        // (One export goes on where the one before it stopped.)
        let goes_on = out.last().is_some_and(|l| l.end == p.start && l.start >= piece.start);
        if p.end <= piece.end && (p.start == piece.start || goes_on) {
            out.push(p);
        }
    }
    out
}

/// What ends the name of a piece's file.
#[cfg(any(target_os = "linux", windows))]
const ENDING: &str = ".ts";

/// What an export has of its pieces, in files and on its shelf.
pub struct Pieces<'a> {
    /// The folder their files are in.
    pub dir: PathBuf,
    pub clock: Clock,
    /// Where pieces start, on the output's own clock.
    pub starts: Vec<u64>,
    /// The film's keys, which take a moment to make.
    pub make_keys: &'a (dyn Fn() -> Keys<'a> + Sync),
    pub keys: OnceLock<Keys<'a>>,
    /// The list of them that outlives the export (None: there is none), and
    /// what keeps other exports from it.
    pub shelf: Mutex<Option<(Shelf, Option<std::fs::File>)>>,
    /// The pieces that are done, on the output's own clock.
    pub done: Mutex<Vec<Range<u64>>>,
}

impl<'a> Pieces<'a> {
    pub fn new(dir: PathBuf, clock: Clock, starts: Vec<u64>, make_keys: &'a (dyn Fn() -> Keys<'a> + Sync)) -> Self {
        Pieces {
            dir,
            clock,
            starts,
            make_keys,
            keys: OnceLock::new(),
            shelf: Mutex::new(None),
            done: Mutex::new(Vec::new()),
        }
    }

    pub fn shelf(&self) -> std::sync::MutexGuard<'_, Option<(Shelf, Option<std::fs::File>)>> {
        self.shelf.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The key of frames of the output's own clock.
    pub fn key(&self, frames: &Range<u64>) -> String {
        let time = |i: u64| i as f64 / self.clock.fps;
        let keys = self.keys.get_or_init(self.make_keys);
        keys.part(time(frames.start), time(frames.end.max(frames.start + 1) - 1))
    }

    /// Writes the list of them down, unless it was written less than `age`
    /// ago. (One that can't be written costs the next export more.)
    #[cfg(any(target_os = "linux", windows))]
    fn save(&self, age: std::time::Duration) {
        if let Some((shelf, _)) = &mut *self.shelf() {
            let _ = shelf.save(age);
        }
    }

    /// The pieces that are done, in order.
    pub fn finished(&self) -> Vec<Range<u64>> {
        let mut all = self.done.lock().unwrap_or_else(|e| e.into_inner()).clone();
        all.sort_by_key(|p| p.start);
        all
    }

    /// The file of the piece whose first frame on the output's own clock is
    /// `first`, once it is done.
    #[cfg(any(target_os = "linux", windows))]
    pub fn file(&self, first: u64) -> PathBuf {
        self.dir.join(stem(first) + ENDING)
    }

    /// Where the piece that has frame `at` ends.
    #[cfg(any(target_os = "linux", windows))]
    fn end_of(&self, at: u64) -> u64 {
        let next = self.starts.partition_point(|s| *s <= at);
        self.starts.get(next).copied().unwrap_or(u64::MAX)
    }

    /// The frames `frames` are being encoded as a piece.
    #[cfg(any(target_os = "linux", windows))]
    fn begin(&self, frames: Range<u64>, stream: crate::ts::Stream) -> std::io::Result<crate::mux::Track> {
        let first = frames.start;
        let kept = self.shelf().is_some();
        if kept {
            // (Unless it is on the list, it is made again if this stops.)
            let key = self.key(&frames);
            if let Some((shelf, _)) = &mut *self.shelf() {
                let _ = shelf.start(&stem(first), frames, key);
            }
        }
        crate::mux::Track::create(&self.unfinished(first), stream)
    }

    /// The file of the piece whose first frame is `first`, until it is done.
    #[cfg(any(target_os = "linux", windows))]
    fn unfinished(&self, first: u64) -> PathBuf {
        self.dir.join(stem(first) + crate::resume::UNFINISHED)
    }

    /// The piece `frames` is whole: all of it is in its file, on the disk.
    #[cfg(any(target_os = "linux", windows))]
    fn end(&self, frames: Range<u64>) -> std::io::Result<()> {
        let stem = stem(frames.start);
        let name = format!("{stem}{ENDING}");
        // On the list before it has its name: it isn't lost if this stops in
        // between.
        if self.shelf().is_some() {
            let key = self.key(&frames);
            if let Some((shelf, _)) = &mut *self.shelf() {
                // (One that isn't listed is made again next time.)
                let _ = shelf.put(&name, frames.clone(), key);
            }
        }
        std::fs::rename(self.unfinished(frames.start), self.dir.join(&name))?;
        self.done.lock().unwrap_or_else(|e| e.into_inner()).push(frames);
        give_back();
        Ok(())
    }

    /// How far the run that began at `start` got, when it ended early and
    /// others go on from there: to the end of its last whole piece; and as
    /// far as it was in the next, whose frames so far become a piece of their
    /// own, if so many of them are worth one (it has a key frame more).
    #[cfg(any(target_os = "linux", windows))]
    pub fn reached(&self, start: u64, worth: impl Fn(u64) -> bool) -> u64 {
        let mut at = start;
        for p in self.finished() {
            if p.start == at {
                at = p.end;
            }
        }
        let file = self.unfinished(at);
        let more = at..at + crate::resume::whole_frames(&file);
        let kept = !more.is_empty()
            && worth(more.end - more.start)
            && crate::resume::on_the_disk(&file).is_some()
            && self.end(more.clone()).is_ok();
        if kept { more.end } else { at }
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn reached(&self, start: u64, _: impl Fn(u64) -> bool) -> u64 {
        start
    }
}

/// Gives the computer what was freed, now and then: every piece opens and
/// closes an encoder, and of what the driver takes for one and lets go of
/// again, the allocator keeps more and more the longer a film is.
#[cfg(any(target_os = "linux", windows))]
fn give_back() {
    use std::time::{Duration, Instant};
    /// It takes some milliseconds, which allocations may wait for.
    const EVERY: Duration = Duration::from_secs(1);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed() < EVERY) {
        return;
    }
    *last = Some(Instant::now());
    drop(last);
    crate::memory::give_back();
}

/// The name of a piece's files: its first frame on the output's own clock,
/// whatever range of it is exported.
pub fn stem(first: u64) -> String {
    format!("part{first:07}")
}

/// Encoded frames going into the files of their pieces, one after another.
#[cfg(any(target_os = "linux", windows))]
pub struct Writer<'p, 'a> {
    pieces: &'p Pieces<'a>,
    stream: crate::ts::Stream,
    /// The file of the piece it is in (None: the one before it could not be
    /// ended, or this one's could not be made, as on a disk that is full).
    track: Option<crate::mux::Track>,
    /// The run's frames, on the output's own clock; and the piece's first.
    run: Range<u64>,
    start: u64,
    /// Frames the piece has.
    frames: u64,
}

#[cfg(any(target_os = "linux", windows))]
impl<'p, 'a> Writer<'p, 'a> {
    /// For the frames `run` of the output's own clock.
    pub fn start(pieces: &'p Pieces<'a>, run: Range<u64>, stream: crate::ts::Stream) -> std::io::Result<Self> {
        let first = run.start..pieces.end_of(run.start).min(run.end);
        Ok(Writer {
            pieces,
            stream,
            track: Some(pieces.begin(first, stream)?),
            start: run.start,
            frames: 0,
            run,
        })
    }

    /// Takes the run's next unit, shown as its frame `shown` (in the order of
    /// showing, shifted as the encoder does).
    pub fn write(&mut self, data: &[u8], shown: u64, key: bool) -> std::io::Result<()> {
        let next = self.start + self.frames;
        // Every frame of the piece before it is there: they were encoded on
        // their own.
        if self.frames > 0 && self.pieces.end_of(self.start) == next {
            self.end()?;
            let frames = next..self.pieces.end_of(next).min(self.run.end);
            self.track = Some(self.pieces.begin(frames, self.stream)?);
        }
        let track = self.track.as_mut().ok_or(std::io::ErrorKind::NotConnected)?;
        // Its times count from the piece's own first frame.
        let fps = self.pieces.clock.fps;
        let since = self.start - self.run.start;
        let shown = shown.checked_sub(since).ok_or(std::io::ErrorKind::InvalidData)?;
        let pts = crate::mux::time_of(shown, fps);
        let dts = crate::mux::time_of(self.frames, fps);
        if track.write(data, pts, dts, key)? {
            self.pieces.save(Shelf::HOLD);
        }
        self.frames += 1;
        Ok(())
    }

    /// The piece has all its frames. (If that can't be put on the disk, what
    /// is there is the start of one, and nothing more goes into it.)
    fn end(&mut self) -> std::io::Result<()> {
        let track = self.track.take().ok_or(std::io::ErrorKind::NotConnected)?;
        let next = self.start + self.frames;
        track.finish()?;
        self.pieces.end(self.start..next)?;
        (self.start, self.frames) = (next, 0);
        Ok(())
    }

    /// The run's frames are all there: the last piece is whole.
    pub fn finish(mut self) -> std::io::Result<()> {
        if self.frames > 0 {
            self.end()?;
        }
        self.pieces.save(std::time::Duration::ZERO);
        Ok(())
    }

    /// The frames so far are in files: those of the piece it is in, too.
    pub fn flush(&mut self) -> std::io::Result<()> {
        if let Some(track) = &mut self.track {
            track.flush()?;
        }
        self.pieces.save(std::time::Duration::ZERO);
        Ok(())
    }

    /// The run ends before all its frames came. A piece that has all of its
    /// own is whole: the run may have stopped where it waits for the next
    /// one's encoder.
    pub fn stop(mut self) -> std::io::Result<()> {
        let end = self.pieces.end_of(self.start).min(self.run.end);
        match self.track.is_some() && self.start + self.frames == end {
            true => self.finish(),
            false => self.flush(),
        }
    }
}

/// Runs of frames for `workers` to take: the pieces of `gap`, a few together,
/// about as many frames in each as parts have.
pub fn shared_out(gap: &Range<u64>, workers: u64, starts: &[u64]) -> Vec<Range<u64>> {
    let total = gap.end - gap.start;
    let n = total.div_ceil(PART_FRAMES).max(workers).clamp(1, total.max(1));
    let pieces = within(starts, gap);
    let mut out: Vec<Range<u64>> = Vec::new();
    for p in pieces {
        // A run ends where the next one should start, or past it.
        let run = (p.start - gap.start) * n / total;
        match out.last_mut() {
            Some(last) if (last.start - gap.start) * n / total == run => last.end = p.end,
            _ => out.push(p),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::Settings;
    use serde_json::json;

    fn film(cuts: &[f64], seconds: f64) -> Document {
        let mut items = Vec::new();
        for (i, c) in [0.0].iter().chain(cuts).enumerate() {
            items.push(json!({"id": format!("s{i}"), "source": "a", "start": c}));
        }
        let d = json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 60, "duration": seconds}, "output": "film",
            "nodes": {"a": {"op": "solid"}, "film": {"op": "sequence", "items": items}}});
        Document::from_json(&d.to_string()).unwrap()
    }

    fn of(d: &Document, settings: serde_json::Value) -> Vec<u64> {
        let t = Settings::from_json(&settings)
            .unwrap()
            .resolve(None, &d.format)
            .unwrap();
        starts(d, &t)
    }

    #[test]
    fn pieces_start_at_cuts_and_in_long_shots() {
        let d = film(&[2.0, 5.5, 5.6], 20.0);
        // Shots of 120, 210, 6 and 864 frames: the third is too short for a
        // piece of its own start.
        assert_eq!(of(&d, json!({})), [120, 330, 580, 830, 1080]);
        // The same cuts at half the rate.
        assert_eq!(of(&d, json!({"fps": 30})), [60, 165, 415]);
        // Shots under two seconds share a piece with the one before them.
        assert_eq!(of(&film(&[1.5, 3.0, 4.5], 20.0), json!({})), [180, 430, 680, 930]);
        // Nothing but the film says where: all of a piece, every so often.
        assert_eq!(of(&film(&[], 12.0), json!({})), [250, 500]);
        assert!(of(&film(&[], 4.0), json!({})).is_empty());
        // An average or a limit is kept over the whole film.
        for s in [
            json!({"bitrate": "8M"}),
            json!({"max_bitrate": "8M"}),
            json!({"codec": "prores", "format": "mov"}),
        ] {
            assert!(of(&d, s.clone()).is_empty(), "{s}");
        }
        assert_eq!(of(&d, json!({"crf": 16, "codec": "hevc"})).len(), 5);
    }

    /// A change of one cut moves the pieces at it, and no others.
    #[test]
    fn a_cut_that_moves_moves_its_own_pieces() {
        let a = of(&film(&[2.0, 5.0, 9.0, 14.0], 20.0), json!({}));
        let b = of(&film(&[2.0, 5.5, 9.0, 14.0], 20.0), json!({}));
        let same: Vec<&u64> = a.iter().filter(|s| b.contains(s)).collect();
        assert_eq!(a.len() - same.len(), 1, "{a:?} {b:?}");
    }

    #[test]
    fn runs_are_of_whole_pieces() {
        let starts = [120, 330, 580, 830, 1080];
        assert_eq!(within(&starts, &(0..1200)).len(), 6);
        assert_eq!(within(&starts, &(330..830)), [330..580, 580..830]);
        // Starting or ending in the middle of one.
        assert_eq!(within(&starts, &(400..600)), [400..580, 580..600]);
        assert_eq!(within(&[], &(5..9)), [5..9]);
        for (gap, workers) in [(0..1200, 1), (0..1200, 2), (330..1080, 4), (100..130, 8), (7..8, 1)] {
            let runs = shared_out(&gap, workers, &starts);
            assert_eq!((runs[0].start, runs[runs.len() - 1].end), (gap.start, gap.end));
            assert!(runs.windows(2).all(|w| w[0].end == w[1].start));
            for r in &runs[1..] {
                assert!(starts.contains(&r.start), "{r:?} of {gap:?}");
            }
        }
        assert_eq!(shared_out(&(0..1200), 1, &starts).len(), 3);
        assert_eq!(shared_out(&(0..1200), 2, &[]), [0..1200]);
    }

    #[test]
    fn parts_are_the_films_own_or_begin_like_them() {
        let pieces = [0..120, 120..330, 330..580];
        let of = |parts: &[Range<u64>]| own(parts.to_vec(), &pieces);
        assert_eq!(of(&pieces), pieces);
        // Stopped twice in one piece, and gone on with.
        let stopped = [0..120, 120..200, 200..260, 330..580];
        assert_eq!(of(&stopped), stopped);
        // Starting elsewhere, reaching over a cut, or with a gap before them.
        assert_eq!(of(&[20..120, 120..330]), [120..330]);
        assert_eq!(of(&[0..120, 120..400]), [0..120]);
        assert_eq!(of(&[120..200, 210..330]), [120..200]);
        assert_eq!(of(&[0..120, 130..330, 330..400]), [0..120, 330..400]);
        assert!(own(vec![5..9], &[]).is_empty());
    }

    /// Frames go to their pieces' files, whoever encodes them.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn frames_go_to_their_pieces() {
        use crate::ts::{Stream, TsReader};
        let dir = std::env::temp_dir().join(format!("ultrafast-pieces-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let clock = Clock {
            fps: 60.0,
            first: 100,
            total: 200,
        };
        let no_keys = || -> Keys<'_> { unreachable!("nothing is kept") };
        let p = Pieces::new(dir.clone(), clock, vec![130, 250], &no_keys);
        let mut w = Writer::start(&p, 100..280, Stream::H264).unwrap();
        for i in 0..180u64 {
            w.write(&[i as u8; 400], i, [0, 30, 150].contains(&i)).unwrap();
        }
        assert_eq!(p.finished(), [100..130, 130..250]);
        w.finish().unwrap();
        assert_eq!(p.finished(), [100..130, 130..250, 250..280]);
        let file = std::fs::File::open(p.file(130)).unwrap();
        let mut r = TsReader::new(std::io::BufReader::new(file));
        let (first, _) = r.next_unit().unwrap().unwrap();
        assert_eq!((first.data[0], first.key), (30, true));
        // Its times start anew.
        assert_eq!(first.pts, crate::mux::time_of(0, 60.0));
        // One that stops in the middle of a piece has what came of it.
        let mut w = Writer::start(&p, 280..300, Stream::H264).unwrap();
        w.write(&[1; 300], 0, true).unwrap();
        w.write(&[2; 300], 1, false).unwrap();
        w.stop().unwrap();
        assert!(dir.join(stem(280) + crate::resume::UNFINISHED).exists());
        assert!(!p.file(280).exists());
        // Others go on from there: after the last whole piece, or after the
        // frame that is whole for certain, if it is worth a piece of its own.
        assert_eq!(p.reached(100, |_| false), 280);
        assert_eq!(p.reached(300, |_| true), 300);
        assert_eq!(p.finished().len(), 3);
        assert_eq!(p.reached(100, |n| n == 1), 281);
        assert_eq!(p.finished().last(), Some(&(280..281)));
        assert!(p.file(280).exists() && !dir.join(stem(280) + crate::resume::UNFINISHED).exists());
        // Of HEVC's (0 4 3 2 1 8 ...), those up to where none is missing.
        let mut w = Writer::start(&p, 281..300, Stream::Hevc).unwrap();
        for f in [0, 4, 3, 2, 1, 8, 7] {
            w.write(&[f as u8; 400], f + 3, f == 0).unwrap();
        }
        w.stop().unwrap();
        assert_eq!(p.reached(281, |_| true), 286);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An export may stop right where a piece ends, to wait for the next
    /// one's encoder: that piece is whole, to its last frame.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn one_that_stops_where_a_piece_ends_has_all_of_it() {
        use crate::ts::{Stream, TsReader};
        let dir = std::env::temp_dir().join(format!("ultrafast-stops-{}", std::process::id()));
        let clock = Clock {
            fps: 60.0,
            first: 100,
            total: 200,
        };
        let no_keys = || -> Keys<'_> { unreachable!("nothing is kept") };
        // As H.264's frames come, and HEVC's (0 4 2 1 3 8 ..., the last group
        // a short one).
        let plain: Vec<u64> = (0..30).collect();
        let mut grouped = vec![0u64];
        while grouped.len() < 30 {
            let (at, end) = (grouped.len() as u64 - 1, (grouped.len() as u64 + 3).min(29));
            grouped.push(end);
            grouped.extend((at + 1..end).rev());
        }
        for (stream, order, later) in [(Stream::H264, plain, 0), (Stream::Hevc, grouped, 3)] {
            // The run's last piece, and one that others follow.
            for (first, run) in [(250, 250..280), (100, 100..280)] {
                for frames in [29, 30] {
                    let _ = std::fs::remove_dir_all(&dir);
                    std::fs::create_dir_all(&dir).unwrap();
                    let p = Pieces::new(dir.clone(), clock, vec![130, 250], &no_keys);
                    let mut w = Writer::start(&p, run.clone(), stream).unwrap();
                    for f in &order[..frames] {
                        w.write(&[*f as u8; 400], f + later, *f == 0).unwrap();
                    }
                    assert!(p.finished().is_empty());
                    w.stop().unwrap();
                    let left = dir.join(stem(first) + crate::resume::UNFINISHED);
                    assert_eq!(left.exists(), frames < 30);
                    if frames < 30 {
                        assert!(p.finished().is_empty() && !p.file(first).exists());
                        continue;
                    }
                    assert_eq!(p.finished(), [first..first + 30]);
                    let file = std::fs::File::open(p.file(first)).unwrap();
                    let mut r = TsReader::new(std::io::BufReader::new(file));
                    let mut units = 0;
                    while r.next_unit().unwrap().is_some() {
                        units += 1;
                    }
                    assert_eq!(units, 30);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A piece that could not be put on the disk is not whole, whether it was
    /// to end when the next one began or when the export stopped.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_piece_the_disk_has_no_room_for_is_not_whole() {
        use crate::ts::Stream;
        let dir = std::env::temp_dir().join(format!("ultrafast-full-{}", std::process::id()));
        let clock = Clock {
            fps: 60.0,
            first: 100,
            total: 200,
        };
        let no_keys = || -> Keys<'_> { unreachable!("nothing is kept") };
        for (full, frames) in [(100, 31), (100, 30), (130, 151), (130, 150), (100, 10)] {
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            // (Its file is one that is always full. Frames go there when a
            // piece ends: they fit into what is held until then.)
            std::os::unix::fs::symlink("/dev/full", dir.join(stem(full) + crate::resume::UNFINISHED)).unwrap();
            let p = Pieces::new(dir.clone(), clock, vec![130, 250], &no_keys);
            let mut w = Writer::start(&p, 100..280, Stream::H264).unwrap();
            let failed = (0..frames).find(|i| w.write(&[*i as u8; 400], *i, [0, 30, 150].contains(i)).is_err());
            let ends = [30, 150].into_iter().find(|f| *f + 100 > full);
            assert_eq!(failed, ends.filter(|f| *f < frames), "{full}, {frames} frames");
            assert!(w.stop().is_err() || failed.is_some());
            let whole: &[Range<u64>] = if full == 100 { &[] } else { &[100..130] };
            assert_eq!(p.finished(), whole, "{full}, {frames} frames");
            assert!(!p.file(full).exists());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
