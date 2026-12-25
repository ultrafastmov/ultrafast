//! Keeps what ultrafast stores between runs within a limit: compiled kernels
//! (`kernels/` in its cache folder) and what the GPU's driver made of them
//! (`pipelines/<driver>/`). Every kernel of every film and version ever drawn
//! was kept for good, and so were the pipelines of drivers long replaced.

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, SystemTime};

pub(crate) const HOUR: Duration = Duration::from_secs(3600);

/// What the kernels and pipelines on disk may take together.
#[derive(Clone, Copy)]
pub(crate) struct Limit {
    /// Beyond this goes what wasn't used in the last [`RECENT`].
    usual: u64,
    /// And beyond this whatever was used longest ago.
    most: u64,
}

impl Limit {
    /// So much and no more, used recently or not.
    pub(crate) fn of(bytes: u64) -> Limit {
        Limit {
            usual: bytes,
            most: bytes,
        }
    }
}

/// A pipeline and its kernel take some 160 KB, a long film has a hundred: 4 GB
/// are 250 such films. Whoever works on more of them at once would have them
/// compiled again and again if that were all.
const LIMIT: Limit = Limit {
    usual: 4 << 30,
    most: 20 << 30,
};

/// How long what was used stays, up to the most that is kept.
const RECENT: Duration = Duration::from_secs(7 * 24 * 3600);

/// `ULTRAFAST_KERNEL_CACHE_GB`, if set, is the most that is kept, used
/// recently or not; 0 sets no limit.
fn limit(given: Option<&str>) -> Option<Limit> {
    let given = given
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|gb| gb.is_finite() && *gb >= 0.0);
    let Some(gb) = given else { return Some(LIMIT) };
    (gb > 0.0).then_some(Limit::of((gb * (1u64 << 30) as f64) as u64))
}

/// To be called when something was added to `folder`, a folder in
/// ultrafast's cache folder: now and then it looks, on a thread of its own,
/// whether kernels and pipelines take more than they may, and removes those
/// used longest ago. Nothing waits for it, and all processes together look at
/// most once an hour.
pub fn keep_to_limit(folder: &Path) {
    static ADDED: AtomicU32 = AtomicU32::new(0);
    if ADDED.fetch_add(1, Ordering::Relaxed).is_multiple_of(256)
        && let Some(root) = root(folder)
    {
        look(root);
    }
}

/// Goes on with what a process that has ended was not through with. (A
/// command that is done doesn't wait for it, and there can be many files.)
pub(crate) fn go_on(folder: &Path) {
    if let Some(root) = root(folder)
        && std::fs::read(root.join(TURN)).is_ok_and(|b| b == BUSY.as_bytes())
    {
        look(root);
    }
}

/// `<root>/kernels` or `<root>/pipelines/<driver>`.
fn root(folder: &Path) -> Option<&Path> {
    let kept = |d: &&Path| d.ends_with("kernels") || d.ends_with("pipelines");
    folder.ancestors().find(kept)?.parent()
}

fn look(root: &Path) {
    let Some(limit) = limit(std::env::var("ULTRAFAST_KERNEL_CACHE_GB").ok().as_deref()) else {
        return;
    };
    let root = root.to_owned();
    let _ = std::thread::Builder::new()
        .name("ultrafast-cache".into())
        .spawn(move || {
            let turn = root.join(TURN);
            if my_turn(&turn) {
                sweep(&root, limit, &|| drop(std::fs::write(&turn, BUSY)));
                let _ = std::fs::write(&turn, "");
            }
        });
}

/// Says when somebody last looked.
const TURN: &str = ".kernels-kept";

/// What `turn` holds while somebody is at it.
const BUSY: &str = "busy";

/// Whether to look now: nobody did within the hour, or whoever began to has
/// ended before it was through (a command that is done doesn't wait for it).
fn my_turn(turn: &Path) -> bool {
    let age = std::fs::metadata(turn)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
    let busy = std::fs::read(turn).is_ok_and(|b| b == BUSY.as_bytes());
    let wait = if busy { Duration::from_secs(30) } else { HOUR };
    if age.is_some_and(|age| age < wait) {
        return false;
    }
    // (On a full disk it looks all the same.)
    !std::fs::write(turn, BUSY)
        .is_err_and(|e| matches!(e.kind(), ErrorKind::ReadOnlyFilesystem | ErrorKind::PermissionDenied))
}

/// What goes first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Goes {
    /// Pipelines in the form older versions keep them in, which this one
    /// keeps anew as it uses them. With NVIDIA's driver each takes 2 MB and is
    /// made anew in three milliseconds; a kernel takes 80 KB and 60 to 250.
    First,
    Then,
    /// It was used in the last [`RECENT`].
    Last,
}

/// A file [`sweep`] may remove.
struct Kept {
    goes: Goes,
    used: SystemTime,
    bytes: u64,
    path: PathBuf,
}

/// Removes what is too much ([`too_much`]). Touches only files that are named
/// as ultrafast names them.
pub(crate) fn sweep(root: &Path, limit: Limit, still_at_it: &dyn Fn()) {
    let mut all = Vec::new();
    list(&root.join("kernels"), &mut all);
    let drivers: Vec<PathBuf> = std::fs::read_dir(root.join("pipelines"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    for dir in &drivers {
        list(dir, &mut all);
        list(&dir.join("blocks"), &mut all);
    }
    let gone = too_much(all, limit);
    if gone.is_empty() {
        return;
    }
    for (i, old) in gone.iter().enumerate() {
        if i % 1000 == 999 {
            still_at_it();
        }
        // (Gone already, or in use on Windows: its room counts as free, or
        // another file would go for it.)
        let _ = std::fs::remove_file(&old.path);
    }
    // Folders of drivers nobody has any more (a folder in use stays, for it is
    // not empty).
    for dir in &drivers {
        let _ = std::fs::remove_dir(dir.join("blocks"));
        let _ = std::fs::remove_dir(dir);
    }
}

/// What has to go of `all`: beyond the usual limit what wasn't used recently,
/// and beyond the most that is kept the rest too, always what was used longest
/// ago first (but see [`Goes`]), until a quarter of that limit is free again.
fn too_much(mut all: Vec<Kept>, limit: Limit) -> Vec<Kept> {
    let mut taken: u64 = all.iter().map(|k| k.bytes).sum();
    if taken <= limit.usual {
        return Vec::new();
    }
    let recent: u64 = all.iter().filter(|k| k.goes == Goes::Last).map(|k| k.bytes).sum();
    all.sort_unstable_by_key(|k| (k.goes, k.used));
    let mut gone = 0;
    for k in &all {
        let limit = match k.goes {
            Goes::First | Goes::Then => limit.usual,
            Goes::Last if recent > limit.most => limit.most,
            Goes::Last => break,
        };
        if taken <= limit / 4 * 3 {
            break;
        }
        taken -= k.bytes;
        gone += 1;
    }
    all.truncate(gone);
    all
}

/// Adds what `dir` keeps to `all`, and removes what a process that was ended
/// left half written.
fn list(dir: &Path, all: &mut Vec<Kept>) {
    let from = all.len();
    let now = SystemTime::now();
    let mut anew = HashSet::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name();
        let Some((key, kind)) = name.to_str().and_then(|n| n.split_once('.')) else {
            continue;
        };
        if key.len() != 32 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let Ok(meta) = e.metadata() else { continue };
        let Ok(changed) = meta.modified() else { continue };
        if kind.starts_with("tmp") {
            if changed.elapsed().is_ok_and(|age| age > HOUR) {
                let _ = std::fs::remove_file(e.path());
            }
            continue;
        }
        // Its use is noted as its time of change ([`crate::pipelines`]), at
        // most once an hour, and so is that of the pipelines that need a
        // block: it must not go before them.
        let noted = if kind == "block" { changed + 2 * HOUR } else { changed };
        let recent = now.duration_since(noted).map_or(true, |age| age < RECENT);
        let goes = match kind {
            "bin" => Goes::First,
            "pipe" | "block" | "spv" | "metal" if recent => Goes::Last,
            "pipe" | "block" | "spv" | "metal" => Goes::Then,
            _ => continue,
        };
        let used = match (goes, kind) {
            // Older versions note nothing. The system may have when they read
            // it, but it also does when a backup reads all there is: good
            // enough only to say which goes first of what nobody noted lately.
            (Goes::First, _) | (Goes::Then, "spv" | "metal") => noted.max(meta.accessed().unwrap_or(noted)),
            _ => noted,
        };
        if kind == "pipe" {
            anew.insert(key.to_owned());
        }
        all.push(Kept {
            goes,
            used,
            // (On disk a file takes whole blocks.)
            bytes: meta.len().next_multiple_of(4096),
            path: e.path(),
        });
    }
    // What this version has kept anew already goes before all else.
    for k in &mut all[from..] {
        if k.path.extension().is_some_and(|x| x == "bin")
            && let Some(key) = k.path.file_stem().and_then(|s| s.to_str())
            && anew.contains(key)
        {
            k.used = SystemTime::UNIX_EPOCH;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipelines::tests::Folder;

    /// A file last used so many hours ago.
    fn put(f: &Folder, path: &str, bytes: usize, hours: u32) -> PathBuf {
        let path = f.0.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![1; bytes]).unwrap();
        let then = SystemTime::now() - hours * HOUR;
        let times = std::fs::FileTimes::new().set_modified(then).set_accessed(then);
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_times(times).unwrap();
        path
    }

    fn key(i: usize) -> String {
        format!("{i:032x}")
    }

    fn there(all: &[PathBuf]) -> Vec<bool> {
        all.iter().map(|p| p.exists()).collect()
    }

    #[test]
    fn what_was_used_longest_ago_goes_first() {
        let f = Folder::new("oldest");
        // Ten files of 100 KB (25 blocks on disk), of all kinds.
        let all: Vec<PathBuf> = (0..10)
            .map(|i| {
                let path = match i % 3 {
                    0 => format!("kernels/{}.spv", key(i)),
                    1 => format!("pipelines/x/{}.pipe", key(i)),
                    _ => format!("pipelines/y/blocks/{}.block", key(i)),
                };
                put(&f, &path, 100_000, 50 - i as u32)
            })
            .collect();
        let each = 100_000u64.next_multiple_of(4096);
        sweep(&f.0, Limit::of(10 * each), &|| ());
        assert_eq!(there(&all), [true; 10]);
        // Over the limit: down to three quarters of it.
        sweep(&f.0, Limit::of(8 * each), &|| ());
        assert_eq!(there(&all), [vec![false; 4], vec![true; 6]].concat());
    }

    #[test]
    fn what_was_used_this_week_stays_beyond_the_usual_limit() {
        let f = Folder::new("week");
        // Used from 14 days ago to today, one a day.
        let all: Vec<PathBuf> = (0..15)
            .map(|i| put(&f, &format!("kernels/{}.spv", key(i)), 100_000, 24 * (14 - i as u32)))
            .collect();
        let each = 100_000u64.next_multiple_of(4096);
        let stay = |n: usize| [vec![false; 15 - n], vec![true; n]].concat();
        let limit = |usual, most| Limit {
            usual: usual * each,
            most: most * each,
        };
        sweep(&f.0, limit(15, 15), &|| ());
        assert_eq!(there(&all), stay(15));
        sweep(&f.0, limit(12, 15), &|| ());
        assert_eq!(there(&all), stay(9));
        // Those of the last seven days, though it is more than usual.
        sweep(&f.0, limit(4, 7), &|| ());
        assert_eq!(there(&all), stay(7));
        // Until even they are more than is ever kept.
        sweep(&f.0, limit(2, 6), &|| ());
        assert_eq!(there(&all), stay(4));
    }

    /// What a version that never removed any leaves: many times the limit in
    /// pipelines of the last days, and the kernels they were made from.
    #[test]
    fn old_pipelines_go_before_kernels() {
        let f = Folder::new("bulky");
        let kernels = [100, 50, 3].map(|h| put(&f, &format!("kernels/{}.spv", key(h as usize)), 80_000, h));
        let old = put(&f, &format!("kernels/{}.spv", key(1000)), 80_000, 1000);
        let bulky: Vec<PathBuf> = (0..30)
            .map(|i| put(&f, &format!("pipelines/x/{}.bin", key(i)), 2_000_000, 60 - 2 * i as u32))
            .collect();
        let limit = Limit {
            usual: 8_000_000,
            most: 40_000_000,
        };
        sweep(&f.0, limit, &|| ());
        assert_eq!(there(&kernels), [true; 3]);
        assert!(old.exists(), "not even one nobody used for weeks");
        // The latest two, as three quarters of the usual limit have it.
        assert_eq!(there(&bulky), [vec![false; 28], vec![true; 2]].concat());
    }

    #[test]
    fn what_a_backup_read_was_not_used() {
        let f = Folder::new("backup");
        let hours = [900, 800, 700, 30, 20, 10];
        let all: Vec<PathBuf> = (0..6)
            .map(|i| put(&f, &format!("kernels/{}.spv", key(i)), 100_000, hours[i]))
            .collect();
        let read = |path: &Path| {
            let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            let times = std::fs::FileTimes::new().set_accessed(SystemTime::now());
            file.set_times(times).unwrap();
        };
        // It read the old ones only now: the system notes a second reading
        // within a day of the first as little as one of what was just written.
        all[..3].iter().for_each(|p| read(p));
        sweep(&f.0, Limit::of(420_000), &|| ());
        assert_eq!(there(&all), [false, false, false, true, true, true]);
        // An older version reads one of two nobody noted anything of.
        let f = Folder::new("read-by-older");
        let all = [900, 800].map(|h| put(&f, &format!("kernels/{}.spv", key(h as usize)), 100_000, h));
        read(&all[0]);
        sweep(&f.0, Limit::of(150_000), &|| ());
        assert_eq!(there(&all), [true, false]);
    }

    /// The busiest week seen on one computer (three days on which some 30,000
    /// kernels each were compiled for films and versions of ultrafast nobody
    /// drew twice), with 300 films beside it that are drawn every other day.
    #[test]
    fn films_that_are_worked_on_are_not_compiled_again_and_again() {
        const FILMS: usize = 300;
        const EACH: usize = 100;
        // (What is kept of a kernel, and of its pipeline.)
        const BYTES: u64 = 2 * 80 * 1024;
        let begin = SystemTime::UNIX_EPOCH + 24 * HOUR;
        // Times compiled again, and the most there ever was.
        let run = |limit: Limit| {
            let mut used: Vec<Option<SystemTime>> = vec![None; FILMS * EACH];
            let mut once: Vec<SystemTime> = Vec::new();
            let (mut again, mut most) = (0, 0);
            for hour in 0..14 * 24u32 {
                let now = begin + hour * HOUR;
                // Six films an hour or so: each every 48 hours.
                for film in (0..FILMS).filter(|f| f % 48 == hour as usize % 48) {
                    for k in &mut used[film * EACH..(film + 1) * EACH] {
                        again += usize::from(k.is_none() && hour >= 48);
                        *k = Some(now);
                    }
                }
                if (96..168).contains(&hour) {
                    once.extend([now; 1300]);
                }
                let kept = |used: SystemTime, path: String| Kept {
                    goes: if now.duration_since(used).unwrap() < RECENT {
                        Goes::Last
                    } else {
                        Goes::Then
                    },
                    used,
                    bytes: BYTES,
                    path: path.into(),
                };
                let films = used.iter().enumerate();
                let films = films.filter_map(|(i, u)| Some(kept((*u)?, format!("{i}"))));
                let all: Vec<Kept> = films.chain(once.iter().map(|u| kept(*u, "once".into()))).collect();
                most = all.iter().map(|k| k.bytes).sum::<u64>().max(most);
                let gone = too_much(all, limit);
                for k in &gone {
                    if let Ok(i) = k.path.to_str().unwrap().parse::<usize>() {
                        used[i] = None;
                    }
                }
                let of_once = gone.iter().filter(|k| k.path.as_os_str() == "once").count();
                once.sort_unstable();
                once.drain(..of_once);
            }
            let left = (used.iter().flatten().count() + once.len()) as u64 * BYTES;
            (again, most, left)
        };
        let (again, most, left) = run(LIMIT);
        assert_eq!(again, 0);
        assert!(most <= LIMIT.most, "{most}");
        // What was drawn once is gone again a week later.
        assert!(left < 6 << 30, "{left}");
        // As it was meant at first: the usual limit alone.
        let (again, ..) = run(Limit::of(LIMIT.usual));
        assert!(again > 50_000, "{again}");
    }

    #[test]
    fn the_limit_can_be_set() {
        let gb = |v| limit(Some(v)).map(|l| (l.usual >> 20, l.most >> 20));
        assert_eq!(gb("2.5"), Some((2560, 2560)));
        assert_eq!(gb(" 100 "), Some((102_400, 102_400)));
        assert_eq!(gb("0"), None);
        for other in ["", "-1", "much", "NaN", "inf"] {
            assert_eq!(gb(other), Some((4096, 20_480)), "{other}");
        }
        assert!(limit(None).is_some());
    }

    #[test]
    fn a_block_stays_as_long_as_what_needs_it() {
        let f = Folder::new("blocks");
        let block = put(&f, &format!("pipelines/x/blocks/{}.block", key(99)), 100_000, 12);
        let all: Vec<PathBuf> = (0..10)
            .map(|i| put(&f, &format!("pipelines/x/{}.pipe", key(i)), 100_000, 20 - i as u32))
            .collect();
        // Its use is noted up to an hour before that of a pipeline that needs
        // it: these two are what is left.
        sweep(&f.0, Limit::of(300_000), &|| ());
        assert_eq!(there(&all), [vec![false; 9], vec![true]].concat());
        assert!(block.exists());
    }

    #[test]
    fn what_was_kept_anew_goes_before_all_else_in_its_old_form() {
        let f = Folder::new("anew");
        let old = put(&f, &format!("pipelines/x/{}.bin", key(1)), 100_000, 0);
        let new = put(&f, &format!("pipelines/x/{}.pipe", key(1)), 100_000, 0);
        let other = put(&f, &format!("pipelines/x/{}.bin", key(2)), 100_000, 90);
        sweep(&f.0, Limit::of(280_000), &|| ());
        assert_eq!(there(&[old, new, other]), [false, true, true]);
    }

    #[test]
    fn a_driver_nobody_has_any_more_leaves_nothing() {
        let f = Folder::new("driver");
        put(&f, &format!("pipelines/old/{}.bin", key(1)), 900_000, 90);
        put(&f, &format!("pipelines/old/blocks/{}.block", key(1)), 900_000, 90);
        let now = put(&f, &format!("pipelines/new/{}.pipe", key(1)), 100_000, 0);
        sweep(&f.0, Limit::of(1_000_000), &|| ());
        assert!(!f.0.join("pipelines/old").exists());
        assert!(now.exists());
    }

    #[test]
    fn files_of_others_stay() {
        let f = Folder::new("others");
        let stay = [
            "kernels/notes.txt".to_string(),
            "kernels/film.spv".into(),
            format!("kernels/{}.mp4", key(1)),
            format!("pipelines/x/{}", key(2)),
            format!("fonts/{}.bin", key(3)),
            format!("{}.bin", key(4)),
            // Somebody may be writing it.
            format!("kernels/{}.tmp12-0", key(5)),
        ]
        .map(|p| put(&f, &p, 100_000, if p.contains("tmp") { 0 } else { 900 }));
        let left = put(&f, &format!("kernels/{}.tmp11-0", key(6)), 100_000, 2);
        let gone = put(&f, &format!("kernels/{}.spv", key(7)), 100_000, 2);
        sweep(&f.0, Limit::of(1000), &|| ());
        assert_eq!(there(&stay), [true; 7]);
        assert_eq!(there(&[left, gone]), [false; 2]);
    }

    #[test]
    fn what_was_begun_is_gone_on_with() {
        let f = Folder::new("begun");
        let old = put(&f, &format!("kernels/{}.spv", key(1)), 100_000, 50);
        let driver = f.0.join("pipelines/x");
        assert_eq!(root(&driver), Some(&*f.0));
        assert_eq!(root(&f.0.join("kernels")), Some(&*f.0));
        assert_eq!(root(&f.0), None);
        let looked = |f: &Folder| {
            (0..200).any(|_| {
                std::thread::sleep(Duration::from_millis(5));
                std::fs::read(f.0.join(TURN)).is_ok_and(|b| b.is_empty())
            })
        };
        // Nothing was begun.
        go_on(&driver);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!f.0.join(TURN).exists());
        // Somebody began, and ended a minute ago.
        std::fs::write(f.0.join(TURN), BUSY).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(f.0.join(TURN)).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
        go_on(&driver);
        assert!(looked(&f));
        assert!(old.exists(), "it is within the limit");
    }

    /// Somebody who wants everything kept can say so with such a file.
    #[test]
    fn a_note_nobody_may_write_leaves_everything() {
        let f = Folder::new("locked");
        let turn = f.0.join(TURN);
        std::fs::write(&turn, "").unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&turn).unwrap();
        file.set_modified(SystemTime::now() - 5 * HOUR).unwrap();
        let mut may = std::fs::metadata(&turn).unwrap().permissions();
        may.set_readonly(true);
        std::fs::set_permissions(&turn, may).unwrap();
        // (An administrator may write it all the same.)
        if std::fs::OpenOptions::new().write(true).open(&turn).is_err() {
            assert!(!my_turn(&turn));
        }
    }

    #[test]
    fn one_looks_and_the_others_need_not() {
        let f = Folder::new("turn");
        let turn = f.0.join(TURN);
        let ago = |seconds| {
            let file = std::fs::OpenOptions::new().write(true).open(&turn).unwrap();
            let then = SystemTime::now() - Duration::from_secs(seconds);
            file.set_modified(then).unwrap();
        };
        assert!(my_turn(&turn));
        // One is at it, or was ended before it was through.
        assert!(!my_turn(&turn));
        ago(60);
        assert!(my_turn(&turn));
        std::fs::write(&turn, "").unwrap();
        assert!(!my_turn(&turn));
        ago(60);
        assert!(!my_turn(&turn));
        ago(4000);
        assert!(my_turn(&turn));
    }
}
