//! Reads encoded frames back out of an MP4 or MOV: the pieces of a film that
//! is there already, for the next export of it to take as they are.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// The largest index of a film (a `moov`) that is read.
const MOST: u64 = 256 << 20;

/// A frame as the encoder made it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    /// Annex B.
    pub data: Vec<u8>,
    /// How many frames after it is decoded it is shown.
    pub later: i64,
    pub key: bool,
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    at: u64,
    size: u32,
    later: i64,
    key: bool,
}

/// The picture of a film.
pub struct Film {
    file: File,
    hevc: bool,
    /// Bytes of the length before each NAL unit.
    length: usize,
    /// The parameter sets (Annex B) that come before key frames.
    sets: Vec<u8>,
    samples: Vec<Sample>,
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

fn u16_at(b: &[u8], at: usize) -> io::Result<usize> {
    let v = b.get(at..at + 2).ok_or_else(|| bad("cut off"))?;
    Ok(u16::from_be_bytes([v[0], v[1]]) as usize)
}

fn u32_at(b: &[u8], at: usize) -> io::Result<u32> {
    let v = b.get(at..at + 4).ok_or_else(|| bad("cut off"))?;
    Ok(u32::from_be_bytes([v[0], v[1], v[2], v[3]]))
}

/// The boxes in `b`: what each is, and what is in it.
fn boxes(b: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut at = 0;
    while let (Ok(size), Some(kind)) = (u32_at(b, at), b.get(at + 4..at + 8)) {
        let (head, size) = match size {
            0 => (8, b.len() - at),
            1 => match (u32_at(b, at + 8), u32_at(b, at + 12)) {
                (Ok(0), Ok(low)) => (16, low as usize),
                _ => break,
            },
            n => (8, n as usize),
        };
        let Some(inside) = at.checked_add(size).and_then(|end| b.get(at + head..end)) else {
            break;
        };
        out.push(([kind[0], kind[1], kind[2], kind[3]], inside));
        at += size;
    }
    out
}

fn inside<'a>(b: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(b, |b, kind| {
        boxes(b).into_iter().find(|(k, _)| k == *kind).map(|(_, i)| i)
    })
}

impl Film {
    /// The film at `path` (an error where it isn't one this reads).
    pub fn open(path: &Path) -> io::Result<Film> {
        let mut file = File::open(path)?;
        let moov = find_moov(&mut file)?;
        let is_video = |trak: &[u8]| {
            let handler = inside(trak, &[b"mdia", b"hdlr"]).and_then(|h| h.get(8..12));
            handler.is_some_and(|h| h == b"vide")
        };
        let trak = boxes(&moov)
            .into_iter()
            .find(|(k, t)| k == b"trak" && is_video(t))
            .ok_or_else(|| bad("no picture"))?
            .1;
        let table = inside(trak, &[b"mdia", b"minf", b"stbl"]).ok_or_else(|| bad("no frames"))?;
        let part = |kind: &[u8; 4]| inside(table, &[kind]);
        // What the frames are.
        let (kind, entry) = part(b"stsd")
            .and_then(|s| boxes(s.get(8..)?).into_iter().next())
            .ok_or_else(|| bad("no codec"))?;
        let hevc = match &kind {
            b"avc1" | b"avc3" => false,
            b"hvc1" | b"hev1" => true,
            _ => return Err(bad("another codec")),
        };
        let config = entry
            .get(78..)
            .and_then(|e| inside(e, &[if hevc { b"hvcC" } else { b"avcC" }]))
            .ok_or_else(|| bad("no codec settings"))?;
        let (length, sets) = if hevc { hevc_sets(config)? } else { avc_sets(config)? };
        let samples = samples(&part)?;
        Ok(Film {
            file,
            hevc,
            length,
            sets,
            samples,
        })
    }

    pub fn frames(&self) -> u64 {
        self.samples.len() as u64
    }

    /// Whether a decoder can start at frame `i` (in the order of decoding).
    pub fn starts_at(&self, i: u64) -> bool {
        self.samples.get(i as usize).is_some_and(|s| s.key)
    }

    /// Frame `i`, in the order of decoding.
    pub fn unit(&mut self, i: u64) -> io::Result<Unit> {
        let s = *self.samples.get(i as usize).ok_or_else(|| bad("no such frame"))?;
        let mut raw = vec![0; s.size as usize];
        self.file.seek(SeekFrom::Start(s.at))?;
        self.file.read_exact(&mut raw)?;
        let mut data = Vec::with_capacity(raw.len() + self.sets.len() + 16);
        // (A unit that says its own parameter sets needs no others.)
        let mut want_sets = s.key;
        let mut body = Vec::with_capacity(raw.len() + 16);
        let mut at = 0;
        while at < raw.len() {
            let size = raw
                .get(at..at + self.length)
                .ok_or_else(|| bad("a frame is cut off"))?
                .iter()
                .fold(0usize, |n, b| (n << 8) | *b as usize);
            at += self.length;
            let nal = raw.get(at..at + size).filter(|n| !n.is_empty());
            let nal = nal.ok_or_else(|| bad("a frame is cut off"))?;
            at += size;
            let (kind, first, set) = match self.hevc {
                true => ((nal[0] >> 1) & 0x3f, 35, 33),
                false => (nal[0] & 0x1f, 9, 7),
            };
            want_sets &= kind != set;
            // An access unit delimiter stays in front.
            let to = if kind == first { &mut data } else { &mut body };
            to.extend_from_slice(&[0, 0, 0, 1]);
            to.extend_from_slice(nal);
        }
        if want_sets {
            data.extend_from_slice(&self.sets);
        }
        data.extend_from_slice(&body);
        Ok(Unit {
            data,
            later: s.later,
            key: s.key,
        })
    }
}

/// The film's index.
fn find_moov(file: &mut File) -> io::Result<Vec<u8>> {
    let len = file.metadata()?.len();
    let mut at = 0u64;
    while at + 8 <= len {
        let mut head = [0u8; 16];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut head[..8])?;
        let (skip, size) = match u32_at(&head, 0)? {
            0 => (8, len - at),
            1 => {
                file.read_exact(&mut head[8..])?;
                let long = u64::from_be_bytes([
                    head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
                ]);
                (16, long)
            }
            n => (8, n as u64),
        };
        if size < skip || size > len - at {
            return Err(bad("cut off"));
        }
        if &head[4..8] == b"moov" {
            if size > MOST {
                return Err(bad("too long an index"));
            }
            let mut moov = vec![0; (size - skip) as usize];
            file.read_exact(&mut moov)?;
            return Ok(moov);
        }
        at += size;
    }
    Err(bad("no index"))
}

/// NAL units with a 16-bit length each, from `at` on, as Annex B.
fn sets_at(b: &[u8], at: &mut usize, n: usize, out: &mut Vec<u8>) -> io::Result<()> {
    for _ in 0..n {
        let size = u16_at(b, *at)?;
        let nal = b.get(*at + 2..*at + 2 + size).ok_or_else(|| bad("cut off"))?;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        *at += 2 + size;
    }
    Ok(())
}

fn byte(b: &[u8], at: usize) -> io::Result<usize> {
    b.get(at).map(|v| *v as usize).ok_or_else(|| bad("cut off"))
}

/// The length's size and the parameter sets of an `avcC`.
fn avc_sets(b: &[u8]) -> io::Result<(usize, Vec<u8>)> {
    let length = (byte(b, 4)? & 3) + 1;
    let mut out = Vec::new();
    let mut at = 6;
    sets_at(b, &mut at, byte(b, 5)? & 0x1f, &mut out)?;
    let pictures = byte(b, at)?;
    at += 1;
    sets_at(b, &mut at, pictures, &mut out)?;
    Ok((length, out))
}

/// And of an `hvcC`.
fn hevc_sets(b: &[u8]) -> io::Result<(usize, Vec<u8>)> {
    let length = (byte(b, 21)? & 3) + 1;
    let mut out = Vec::new();
    let mut at = 23;
    for _ in 0..byte(b, 22)? {
        let n = u16_at(b, at + 1)?;
        at += 3;
        sets_at(b, &mut at, n, &mut out)?;
    }
    Ok((length, out))
}

/// Where every frame is, in the order of decoding, and when it is shown.
fn samples<'a>(part: &dyn Fn(&[u8; 4]) -> Option<&'a [u8]>) -> io::Result<Vec<Sample>> {
    let need = |kind: &[u8; 4]| part(kind).ok_or_else(|| bad("no table of frames"));
    // Their sizes.
    let sizes = need(b"stsz")?;
    let n = u32_at(sizes, 8)? as usize;
    let same = u32_at(sizes, 4)?;
    let size = |i: usize| match same {
        0 => u32_at(sizes, 12 + 4 * i),
        s => Ok(s),
    };
    // (Not more than there can be.)
    if n > (1 << 26) || (same == 0 && sizes.len() < 12 + 4 * n) {
        return Err(bad("cut off"));
    }
    // Where their chunks start.
    let chunks: Vec<u64> = match (part(b"stco"), part(b"co64")) {
        (Some(c), _) => (0..u32_at(c, 4)? as usize)
            .map(|i| u32_at(c, 8 + 4 * i).map(u64::from))
            .collect::<io::Result<_>>()?,
        (None, Some(c)) => (0..u32_at(c, 4)? as usize)
            .map(|i| Ok(((u32_at(c, 8 + 8 * i)? as u64) << 32) | u32_at(c, 12 + 8 * i)? as u64))
            .collect::<io::Result<_>>()?,
        _ => return Err(bad("no table of frames")),
    };
    // How many are in each: from these chunks on, that many.
    let runs = need(b"stsc")?;
    let runs: Vec<(usize, usize)> = (0..u32_at(runs, 4)? as usize)
        .map(|i| Ok((u32_at(runs, 8 + 12 * i)? as usize, u32_at(runs, 12 + 12 * i)? as usize)))
        .collect::<io::Result<_>>()?;
    let mut out = Vec::with_capacity(n);
    for (c, start) in chunks.iter().enumerate() {
        let run = runs.iter().rev().find(|(first, _)| *first <= c + 1);
        let (_, per) = run.ok_or_else(|| bad("no table of frames"))?;
        let mut at = *start;
        for _ in 0..*per {
            if out.len() == n {
                break;
            }
            let size = size(out.len())?;
            out.push(Sample {
                at,
                size,
                later: 0,
                key: true,
            });
            at += size as u64;
        }
    }
    if out.len() != n || n == 0 {
        return Err(bad("frames are missing"));
    }
    // The ticks of a frame (all the same, in a film written frame by frame).
    let times = need(b"stts")?;
    let tick = u32_at(times, 12)? as i64;
    if tick <= 0 {
        return Err(bad("no times"));
    }
    // How much later they are shown than decoded.
    if let Some(c) = part(b"ctts") {
        let mut i = 0;
        for e in 0..u32_at(c, 4)? as usize {
            let count = u32_at(c, 8 + 8 * e)? as usize;
            let ticks = u32_at(c, 12 + 8 * e)? as i32 as i64;
            for s in out.iter_mut().skip(i).take(count) {
                s.later = (ticks as f64 / tick as f64).round() as i64;
            }
            i += count;
        }
    }
    // Where decoding can start.
    if let Some(s) = part(b"stss") {
        out.iter_mut().for_each(|s| s.key = false);
        for i in 0..u32_at(s, 4)? as usize {
            let at = u32_at(s, 8 + 4 * i)? as usize;
            if let Some(s) = at.checked_sub(1).and_then(|at| out.get_mut(at)) {
                s.key = true;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn boxed(kind: &[u8; 4], inside: &[u8]) -> Vec<u8> {
        let mut b = ((inside.len() + 8) as u32).to_be_bytes().to_vec();
        b.extend(kind);
        b.extend(inside);
        b
    }

    fn words(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_be_bytes()).collect()
    }

    /// A film of 4 frames in 2 chunks, the third shown before the second.
    fn film(first_chunk: u32, second_chunk: u32) -> Vec<u8> {
        let mut entry = vec![0u8; 78];
        // Version, profile and the rest; lengths of 4 bytes; one set of each.
        entry.extend(boxed(
            b"avcC",
            &[1, 100, 0, 40, 0xff, 0xe1, 0, 3, 0x67, 1, 2, 1, 0, 2, 0x68, 9],
        ));
        let mut stsd = words(&[0, 1]);
        stsd.extend(boxed(b"avc1", &entry));
        let table = [
            boxed(b"stsd", &stsd),
            boxed(b"stts", &words(&[0, 1, 4, 1000])),
            boxed(b"ctts", &words(&[0, 4, 1, 1000, 1, 2000, 1, 0, 1, 1000])),
            boxed(b"stss", &words(&[0, 2, 1, 4])),
            boxed(b"stsc", &words(&[0, 2, 1, 3, 1, 2, 1, 1])),
            boxed(b"stsz", &words(&[0, 0, 4, 7, 6, 6, 10])),
            boxed(b"stco", &words(&[0, 2, first_chunk, second_chunk])),
        ]
        .concat();
        let mut hdlr = words(&[0, 0]);
        hdlr.extend(b"vide");
        hdlr.extend([0; 12]);
        let mdia = [boxed(b"hdlr", &hdlr), boxed(b"minf", &boxed(b"stbl", &table))].concat();
        let mut sound = words(&[0, 0]);
        sound.extend(b"soun");
        let moov = [
            boxed(b"mvhd", &[0; 20]),
            boxed(b"trak", &boxed(b"mdia", &boxed(b"hdlr", &sound))),
            boxed(b"trak", &boxed(b"mdia", &mdia)),
        ]
        .concat();
        boxed(b"moov", &moov)
    }

    #[test]
    fn frames_are_found_where_the_index_says() {
        let dir = std::env::temp_dir().join(format!("ultrafast-mp4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("film.mp4");
        let ftyp = boxed(b"ftyp", b"isomiso2");
        let moov = film(0, 0).len();
        let at = (ftyp.len() + moov + 8) as u32;
        // Three frames, some bytes of sound, a fourth that says its own sets.
        let frames: &[u8] = &[
            0, 0, 0, 3, 0x65, 5, 5, 0, 0, 0, 2, 0x41, 6, 0, 0, 0, 2, 0x01, 7, 99, 99, 0, 0, 0, 1, 0x67, 0, 0, 0, 1,
            0x65,
        ];
        let mdat = boxed(b"mdat", frames);
        let bytes = [ftyp, film(at, at + 21), mdat].concat();
        std::fs::write(&path, &bytes).unwrap();
        let mut f = Film::open(&path).unwrap();
        assert_eq!(f.frames(), 4);
        let u: Vec<Unit> = (0..4).map(|i| f.unit(i).unwrap()).collect();
        // A key frame gets the sets it needs in front.
        assert_eq!(
            u[0].data,
            [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 9, 0, 0, 0, 1, 0x65, 5, 5]
        );
        assert_eq!(u[1].data, [0, 0, 0, 1, 0x41, 6]);
        // One that has its own doesn't get others.
        assert_eq!(u[3].data, [0, 0, 0, 1, 0x67, 0, 0, 0, 1, 0x65]);
        assert_eq!(u.iter().map(|u| u.later).collect::<Vec<_>>(), [1, 2, 0, 1]);
        assert_eq!((f.starts_at(0), f.starts_at(1), f.starts_at(3)), (true, false, true));
        assert!(f.unit(4).is_err());
        // Cut off anywhere, it is refused or says so, and nothing worse.
        for n in 0..bytes.len() {
            std::fs::write(&path, &bytes[..n]).unwrap();
            if let Ok(mut f) = Film::open(&path) {
                (0..f.frames()).for_each(|i| drop(f.unit(i)));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What is read out of a film ffmpeg wrote decodes to the film.
    #[test]
    fn frames_decode_to_the_film() {
        let dir = std::env::temp_dir().join(format!("ultrafast-mp4-film-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let made = |codec: &str, tag: &str, out: &Path| {
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=2:size=128x72:rate=30",
                ])
                .args([
                    "-c:v", codec, "-g", "20", "-bf", "2", "-tag:v", tag, "-pix_fmt", "yuv420p",
                ])
                .args(["-movflags", "+faststart", "-video_track_timescale", "30000"])
                .arg(out)
                .status()
                .is_ok_and(|s| s.success())
        };
        let hashes = |file: &Path| {
            let o = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(file)
                .args(["-f", "framemd5", "-"])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            let hash = |l: &str| l.rsplit(',').next().unwrap_or("").trim().to_string();
            text.lines()
                .filter(|l| !l.starts_with('#'))
                .map(hash)
                .collect::<Vec<_>>()
        };
        for (codec, tag, ext) in [("libx264", "avc1", "h264"), ("libx265", "hvc1", "hevc")] {
            let film = dir.join(format!("{ext}.mp4"));
            if !made(codec, tag, &film) {
                continue;
            }
            let mut f = Film::open(&film).unwrap();
            assert_eq!(f.frames(), 60, "{codec}");
            let raw: Vec<u8> = (0..60).flat_map(|i| f.unit(i).unwrap().data).collect();
            let file = dir.join(format!("raw.{ext}"));
            std::fs::write(&file, raw).unwrap();
            assert_eq!(hashes(&file), hashes(&film), "{codec}");
            // Never shown before it is decoded.
            assert!((0..60).all(|i| f.unit(i).unwrap().later >= 0), "{codec}");
            assert!(f.starts_at(0) && f.starts_at(20), "{codec}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
