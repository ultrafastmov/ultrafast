//! Compiled pipelines kept on disk between runs, so that a driver compiles
//! none twice: `pipelines/<driver>/` in ultrafast's cache folder.
//!
//! NVIDIA's driver puts the same 2 MiB (a dictionary its data is compressed
//! with) into nearly every pipeline's data, next to some 70 KB of its own.
//! Such a block is kept once for all of them.
//!
//! Several processes, also of older versions, use the folder at once, and
//! [`crate::kept`] removes from it. Whatever one finds missing or damaged is
//! compiled again.

use crate::kept::{HOUR, keep_to_limit};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

/// Writes `data` to `path` whole (write, then rename): another process may
/// be reading it. Leaves nothing behind when it can't (a full disk).
pub(crate) fn write_whole(path: &Path, data: &[u8]) -> bool {
    let Some(dir) = path.parent() else { return false };
    let _ = std::fs::create_dir_all(dir);
    // (A name of its own: another thread may be writing the same.)
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let nth = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp{}-{nth}", std::process::id()));
    let done = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done.is_ok()
}

/// A seeded content hash (SipHash).
fn hash64(seed: u64, parts: &[&[u8]]) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    h.write_u64(seed);
    for p in parts {
        h.write_usize(p.len());
        h.write(p);
    }
    h.finish()
}

/// A 128-bit content hash (two differently seeded ones).
pub(crate) fn hash128(parts: &[&[u8]]) -> u128 {
    ((hash64(0x9e37_79b9, parts) as u128) << 64) | hash64(0x7f4a_7c15, parts) as u128
}

/// Notes on a file that it was just used (`data` is what it holds): what was
/// used longest ago goes first. That is its time of change, set by hand: many
/// systems write down when a file was read once a day at most, or never.
fn note_use(path: &Path, data: &[u8]) {
    let changed = std::fs::metadata(path).and_then(|m| m.modified());
    if !changed.is_ok_and(|t| t.elapsed().is_ok_and(|age| age > HOUR)) {
        return;
    }
    let noted = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|f| f.set_modified(SystemTime::now()));
    // (Another user's file: only its owner may set its time.)
    if noted.is_err() {
        write_whole(path, data);
    }
}

/// A block of driver data is kept apart from this size on.
const LARGE: usize = 1 << 20;

/// The large blocks in a pipeline's data, as NVIDIA's driver lays it out:
/// after Vulkan's header a count, then for each entry a key, a size and a
/// block that starts with `CPKV`. None in data laid out any other way, which
/// is then kept whole.
fn large_blocks(data: &[u8]) -> Vec<Range<usize>> {
    let word = |at: usize| Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize);
    let find = || {
        let mut at = word(0)?;
        let count = word(at)?;
        at += 4;
        let mut found = Vec::new();
        for _ in 0..count {
            let size = word(at + 16)?;
            let block = at + 20..at + 60 + size;
            if !data.get(block.clone())?.starts_with(b"CPKV") {
                return None;
            }
            at = block.end;
            if size >= LARGE {
                found.push(block);
            }
        }
        (at == data.len()).then_some(found)
    };
    find().unwrap_or_default()
}

/// How a file starts; then a hash of all that follows, and the pieces the
/// data is made of: a length and that many bytes, or [`APART`] and the name
/// of a block kept apart.
const MAGIC: &[u8; 8] = b"ufpipe1\n";
const APART: u32 = u32::MAX;

/// A block kept apart, once a process has read or written it.
struct Block {
    data: Arc<Vec<u8>>,
    /// When its files were last seen to be there and noted as used.
    noted: Instant,
}

/// The compiled pipelines of one driver: a file each, `<key>.pipe`, and the
/// blocks many of them hold in `blocks/<hash>.block`.
pub(crate) struct Pipelines {
    /// The driver, by its pipeline-cache UUID.
    driver: [u8; 16],
    dir: Option<PathBuf>,
    /// The same, shared between machines.
    shared: Option<PathBuf>,
    blocks: Mutex<HashMap<u128, Block>>,
}

impl Pipelines {
    /// `dir` and `shared` are the folders of this driver.
    pub fn new(driver: [u8; 16], dir: Option<PathBuf>, shared: Option<PathBuf>) -> Self {
        Self {
            driver,
            dir,
            shared,
            blocks: Mutex::default(),
        }
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    pub fn shared(&self) -> Option<&Path> {
        self.shared.as_deref()
    }

    /// The stored data of a pipeline, whole, as the driver gave it.
    pub fn load(&self, key: u128) -> Option<Vec<u8>> {
        if let Some(dir) = &self.dir {
            let path = file(dir, key);
            if let Ok(stored) = std::fs::read(&path)
                && let Some(data) = self.unpack(dir, &stored)
            {
                note_use(&path, &stored);
                return Some(data);
            }
            // As ultrafast up to 0.6.1 kept it. Its file stays: such a
            // version may be in use beside this one.
            if let Some(data) = self.kept_whole(dir, key) {
                self.store_in(dir, key, &data);
                keep_to_limit(dir);
                return Some(data);
            }
        }
        // Built before on another machine: kept locally from now on.
        let shared = self.shared.as_ref()?;
        let data = std::fs::read(file(shared, key))
            .ok()
            .and_then(|stored| self.unpack(shared, &stored))
            .or_else(|| self.kept_whole(shared, key))?;
        if let Some(dir) = &self.dir {
            self.store_in(dir, key, &data);
            keep_to_limit(dir);
        }
        Some(data)
    }

    fn kept_whole(&self, dir: &Path, key: u128) -> Option<Vec<u8>> {
        let data = std::fs::read(file(dir, key).with_extension("bin")).ok()?;
        (data.get(16..32) == Some(&self.driver[..])).then_some(data)
    }

    /// Keeps a pipeline's data, here and for the other machines.
    pub fn store(self: &Arc<Self>, key: u128, data: Vec<u8>) {
        if let Some(dir) = &self.dir {
            self.store_in(dir, key, &data);
            keep_to_limit(dir);
        }
        // Shared with the other machines off this thread.
        if self.shared.is_some() {
            let all = self.clone();
            std::thread::spawn(move || {
                if let Some(shared) = &all.shared {
                    all.store_in(shared, key, &data);
                }
            });
        }
    }

    fn store_in(&self, dir: &Path, key: u128, data: &[u8]) {
        let mut pieces = Vec::new();
        let inline = |pieces: &mut Vec<u8>, bytes: &[u8]| {
            pieces.extend((bytes.len() as u32).to_le_bytes());
            pieces.extend(bytes);
        };
        let mut at = 0;
        for block in large_blocks(data) {
            // (Where the block can't be kept, the file holds it.)
            let Some(name) = self.keep_block(dir, &data[block.clone()]) else {
                continue;
            };
            inline(&mut pieces, &data[at..block.start]);
            pieces.extend(APART.to_le_bytes());
            pieces.extend(name.to_le_bytes());
            at = block.end;
        }
        inline(&mut pieces, &data[at..]);
        let mut whole = MAGIC.to_vec();
        whole.extend(hash64(0, &[&pieces]).to_le_bytes());
        whole.extend(pieces);
        write_whole(&file(dir, key), &whole);
    }

    /// The data a file holds. None when it is damaged, or a block of it gone.
    fn unpack(&self, dir: &Path, stored: &[u8]) -> Option<Vec<u8>> {
        let (hash, mut rest) = stored.strip_prefix(MAGIC)?.split_at_checked(8)?;
        if hash != hash64(0, &[rest]).to_le_bytes() {
            return None;
        }
        // (Most hold one large block.)
        let mut data = Vec::with_capacity(rest.len() + LARGE * 2 + 60);
        while let Some((length, after)) = rest.split_at_checked(4) {
            let length = u32::from_le_bytes(length.try_into().ok()?);
            if length == APART {
                let (name, after) = after.split_at_checked(16)?;
                data.extend_from_slice(&self.block(dir, u128::from_le_bytes(name.try_into().ok()?))?);
                rest = after;
            } else {
                let (bytes, after) = after.split_at_checked(length as usize)?;
                data.extend_from_slice(bytes);
                rest = after;
            }
        }
        rest.is_empty().then_some(data)
    }

    /// A block kept apart in `dir`, by name.
    fn block(&self, dir: &Path, name: u128) -> Option<Arc<Vec<u8>>> {
        let path = block_file(dir, name);
        let mut blocks = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(known) = blocks.get_mut(&name) {
            if known.noted.elapsed() > HOUR {
                note_use(&path, &known.data);
                known.noted = Instant::now();
            }
            return Some(known.data.clone());
        }
        let data = std::fs::read(&path).ok()?;
        if hash128(&[&data]) != name {
            // (Out of the way of whoever compiles what needs it.)
            let _ = std::fs::remove_file(&path);
            return None;
        }
        note_use(&path, &data);
        let data = Arc::new(data);
        let noted = Instant::now();
        blocks.insert(
            name,
            Block {
                data: data.clone(),
                noted,
            },
        );
        Some(data)
    }

    /// Keeps a block apart in `dir`, unless it is there, and names it.
    fn keep_block(&self, dir: &Path, data: &[u8]) -> Option<u128> {
        let known = {
            let blocks = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
            blocks.iter().find(|(_, b)| b.data[..] == *data).map(|(name, _)| *name)
        };
        let name = known.unwrap_or_else(|| hash128(&[data]));
        let path = block_file(dir, name);
        // (Its file may be damaged: only one of its length counts.)
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == data.len() as u64) {
            note_use(&path, data);
        } else if !write_whole(&path, data) {
            return None;
        }
        if known.is_none() {
            let block = Block {
                data: Arc::new(data.to_vec()),
                noted: Instant::now(),
            };
            let mut blocks = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
            blocks.insert(name, block);
        }
        Some(name)
    }
}

fn file(dir: &Path, key: u128) -> PathBuf {
    dir.join(format!("{key:032x}.pipe"))
}

fn block_file(dir: &Path, name: u128) -> PathBuf {
    dir.join("blocks").join(format!("{name:032x}.block"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kept::{Limit, sweep};
    use std::time::Duration;

    pub const DRIVER: [u8; 16] = [7; 16];

    /// A folder of a test's own, gone with it.
    pub struct Folder(pub PathBuf);

    impl Folder {
        pub fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("uf-kept-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub fn size(&self) -> u64 {
            fn of(dir: &Path) -> u64 {
                let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
                all.map(|e| match e.metadata() {
                    Ok(m) if m.is_dir() => of(&e.path()),
                    Ok(m) => m.len(),
                    Err(_) => 0,
                })
                .sum()
            }
            of(&self.0)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Bytes that don't repeat.
    pub fn noise(seed: u32, length: usize) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        };
        (0..length).map(|_| next()).collect()
    }

    /// Data as NVIDIA's driver lays it out.
    pub fn nvidia(entries: &[&[u8]]) -> Vec<u8> {
        let mut data = [32u32, 1, 0x10de, 0x2b85].map(u32::to_le_bytes).concat();
        data.extend(DRIVER);
        data.extend((entries.len() as u32).to_le_bytes());
        for e in entries {
            let size = (e.len() as u32).to_le_bytes();
            let key = hash128(&[e]).to_le_bytes();
            data.extend(key);
            data.extend(size);
            data.extend(b"CPKV\0\0\0\0");
            data.extend(key);
            data.extend([1; 8]);
            data.extend(size);
            data.extend([0; 4]);
            data.extend(*e);
        }
        data
    }

    fn open(f: &Folder) -> Arc<Pipelines> {
        Arc::new(Pipelines::new(DRIVER, Some(f.0.join("pipelines/x")), None))
    }

    #[test]
    fn a_block_many_pipelines_hold_is_kept_once() {
        let f = Folder::new("once");
        let dictionary = noise(1, 2 << 20);
        let data: Vec<Vec<u8>> = (0..20)
            .map(|i| {
                let own = noise(i + 2, 3000 + i as usize);
                match i % 3 {
                    0 => nvidia(&[&dictionary, &own]),
                    1 => nvidia(&[&own]),
                    _ => nvidia(&[&own, &dictionary]),
                }
            })
            .collect();
        let writer = open(&f);
        data.iter()
            .enumerate()
            .for_each(|(i, d)| writer.store(i as u128, d.clone()));
        assert!(f.size() < 2_200_000, "{}", f.size());
        // The one that wrote them, and another process.
        for p in [writer, open(&f)] {
            for (i, d) in data.iter().enumerate() {
                assert!(p.load(i as u128).as_ref() == Some(d), "{i}");
            }
        }
        assert_eq!(open(&f).load(99), None);
    }

    #[test]
    fn data_laid_out_any_other_way_is_kept_whole() {
        let f = Folder::new("whole");
        let good = nvidia(&[&noise(1, 500), &noise(2, LARGE)]);
        let mut more = good.clone();
        more.push(0);
        let mut counts_wrong = good.clone();
        counts_wrong[32] = 200;
        let mut size_wrong = good.clone();
        size_wrong[52..56].fill(0xff);
        let all = [
            vec![],
            vec![1, 2, 3],
            vec![0xff; 64],
            noise(3, LARGE * 2),
            good[..good.len() - 1].to_vec(),
            more,
            counts_wrong,
            size_wrong,
        ];
        assert_eq!(large_blocks(&good).len(), 1);
        for (i, d) in all.iter().enumerate() {
            assert!(large_blocks(d).is_empty(), "{i}");
            open(&f).store(i as u128, d.clone());
            assert!(open(&f).load(i as u128).as_ref() == Some(d), "{i}");
        }
        assert!(!f.0.join("pipelines/x/blocks").exists());
    }

    #[test]
    fn what_is_damaged_or_gone_is_made_again() {
        let f = Folder::new("damaged");
        let data = nvidia(&[&noise(1, 5000), &noise(2, LARGE)]);
        let p = open(&f);
        p.store(5, data.clone());
        let pipe = file(p.dir().unwrap(), 5);
        let block = std::fs::read_dir(p.dir().unwrap().join("blocks")).unwrap();
        let block = block.flatten().next().unwrap().path();
        for path in [&pipe, &block] {
            let whole = std::fs::read(path).unwrap();
            let mut flipped = whole.clone();
            flipped[whole.len() / 2] ^= 1;
            let cuts = [0, 1, 8, 20, 24, 30, whole.len() / 2, whole.len() - 1];
            let cut = cuts.iter().map(|&n| Some(whole[..n].to_vec()));
            for bad in cut.chain([Some(flipped), Some(vec![0; whole.len()]), None]) {
                match &bad {
                    Some(b) => std::fs::write(path, b).unwrap(),
                    None => std::fs::remove_file(path).unwrap(),
                }
                let q = open(&f);
                assert!(q.load(5).is_none(), "{path:?}");
                q.store(5, data.clone());
                assert!(open(&f).load(5).as_ref() == Some(&data), "{path:?}");
            }
        }
    }

    #[test]
    fn what_an_older_version_kept_is_used_and_left() {
        let f = Folder::new("older");
        let dir = f.0.join("pipelines/x");
        std::fs::create_dir_all(&dir).unwrap();
        let data = nvidia(&[&noise(1, 5000), &noise(2, LARGE)]);
        let old = file(&dir, 5).with_extension("bin");
        std::fs::write(&old, &data).unwrap();
        assert!(open(&f).load(5).as_ref() == Some(&data));
        assert_eq!(std::fs::read(&old).unwrap(), data);
        std::fs::remove_file(&old).unwrap();
        assert!(open(&f).load(5).as_ref() == Some(&data));
        // Not a pipeline of this driver, or none at all.
        let mut foreign = data.clone();
        foreign[20] ^= 1;
        for bad in [foreign, data[..30].to_vec(), vec![]] {
            std::fs::write(file(&dir, 6).with_extension("bin"), bad).unwrap();
            assert!(open(&f).load(6).is_none());
        }
    }

    #[test]
    fn what_another_machine_kept_is_used_and_kept_here() {
        let (here, there) = (Folder::new("here"), Folder::new("there"));
        let data = nvidia(&[&noise(1, 5000), &noise(2, LARGE)]);
        let (dir, shared) = (here.0.join("pipelines/x"), there.0.join("pipelines/x"));
        Pipelines::new(DRIVER, None, None).store_in(&shared, 5, &data);
        let p = Pipelines::new(DRIVER, Some(dir), Some(shared));
        assert!(p.load(5).as_ref() == Some(&data));
        assert!(open(&here).load(5).as_ref() == Some(&data));
    }

    #[test]
    fn what_is_used_is_noted_once_an_hour() {
        let f = Folder::new("noted");
        let p = open(&f);
        p.store(5, nvidia(&[&noise(1, 5000), &noise(2, LARGE)]));
        let block = std::fs::read_dir(p.dir().unwrap().join("blocks")).unwrap();
        let block = block.flatten().next().unwrap().path();
        for path in [file(p.dir().unwrap(), 5), block] {
            let changed = || std::fs::metadata(&path).unwrap().modified().unwrap();
            let set = |ago: u64| {
                let then = SystemTime::now() - Duration::from_secs(ago);
                let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.set_modified(then).unwrap();
                changed()
            };
            let recently = set(600);
            open(&f).load(5).unwrap();
            assert_eq!(changed(), recently);
            let long_ago = set(100_000);
            open(&f).load(5).unwrap();
            assert!(changed() > long_ago + Duration::from_secs(90_000));
        }
    }

    #[test]
    fn a_folder_nothing_can_be_written_to_does_no_harm() {
        let f = Folder::new("unwritable");
        std::fs::write(f.0.join("pipelines"), "a file").unwrap();
        let data = nvidia(&[&noise(1, 5000), &noise(2, LARGE)]);
        let p = open(&f);
        p.store(5, data);
        assert!(p.load(5).is_none());
        // And a rename that fails leaves nothing half written.
        std::fs::create_dir_all(f.0.join("taken/x")).unwrap();
        assert!(!write_whole(&f.0.join("taken"), b"data"));
        let names = std::fs::read_dir(&f.0).unwrap().flatten().map(|e| e.file_name());
        let half: Vec<_> = names.filter(|n| n.to_string_lossy().contains("tmp")).collect();
        assert!(half.is_empty(), "{half:?}");
    }

    #[test]
    fn files_that_go_while_others_use_them_cost_a_compile_at_most() {
        let f = Folder::new("at-once");
        let dictionaries = [noise(1, LARGE), noise(2, LARGE)];
        let data: Vec<Vec<u8>> = (0..24)
            .map(|i| nvidia(&[&noise(i + 9, 20_000), &dictionaries[i as usize % 2]]))
            .collect();
        let until = Instant::now() + Duration::from_millis(1500);
        let (found, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for t in 0..6 {
                let (f, data, found, made) = (&f, &data, &found, &made);
                s.spawn(move || {
                    // (Each round is a process of its own.)
                    for round in 0.. {
                        let p = open(f);
                        for i in 0..data.len() {
                            let i = (i * 7 + t + round) % data.len();
                            match p.load(i as u128) {
                                Some(d) => {
                                    assert!(d == data[i], "{i} is another");
                                    found.fetch_add(1, Ordering::Relaxed);
                                }
                                None => {
                                    p.store(i as u128, data[i].clone());
                                    made.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                        if Instant::now() > until {
                            break;
                        }
                    }
                });
            }
            for _ in 0..2 {
                s.spawn(|| {
                    while Instant::now() < until {
                        sweep(&f.0, Limit::of(1_500_000), &|| ());
                        std::thread::sleep(Duration::from_millis(3));
                    }
                });
            }
        });
        let (found, made) = (found.into_inner(), made.into_inner());
        assert!(found > 0 && made > data.len(), "{found} found, {made} made");
    }
}
