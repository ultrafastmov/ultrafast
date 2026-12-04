//! Files that aren't whole yet. A program that has to stop at once, because
//! the computer's memory is nearly full, takes them away first: what it leaves
//! behind is whole.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

type Entry = (u64, PathBuf, fn(&Path));
static ALL: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

fn all() -> MutexGuard<'static, Vec<Entry>> {
    ALL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Something that isn't whole for as long as this is held. (Made before it
/// is: none is begun once the program is stopping.)
#[derive(Debug)]
pub struct Unfinished(u64);

impl Unfinished {
    pub fn file(path: &Path) -> Unfinished {
        Unfinished::of(path, remove)
    }

    /// A film, and the sound this program wrote beside it.
    pub fn film(path: &Path) -> Unfinished {
        Unfinished::of(path, |path| {
            remove(path);
            let mine = format!(".ultrafast-export-{}-", std::process::id());
            let dir = path
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                if f.file_name().to_string_lossy().starts_with(&mine) {
                    remove(&f.path());
                }
            }
        })
    }

    /// What `take_away` takes away.
    pub fn of(path: &Path, take_away: fn(&Path)) -> Unfinished {
        Unfinished::among(&mut all(), path, take_away)
    }

    fn among(all: &mut Vec<Entry>, path: &Path, take_away: fn(&Path)) -> Unfinished {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        all.push((n, path.to_path_buf(), take_away));
        Unfinished(n)
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        all().retain(|(n, ..)| *n != self.0);
    }
}

fn remove(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// Writes a file that replaces one someone has (a document): the program
/// doesn't stop before it is whole.
pub fn replace(path: &Path, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    let _all = all();
    std::fs::write(path, bytes)
}

/// Takes away all that isn't whole, then runs `last` (which ends the
/// program): nothing more is begun before it.
pub fn take_away_then<T>(last: impl FnOnce() -> T) -> T {
    let mut all = all();
    take_away(&mut all);
    last()
}

fn take_away(all: &mut Vec<Entry>) {
    for (_, path, take_away) in all.drain(..) {
        take_away(&path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_not_whole_is_taken_away_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("ultrafast-unfinished-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("parts")).unwrap();
        let file = |name: &str| dir.join(name);
        let sound = format!(".ultrafast-export-{}-0.wav", std::process::id());
        for name in [
            "half.png",
            "film.partial.mp4",
            &sound,
            ".ultrafast-export-1-0.wav",
            "whole.png",
            "parts/part1.mp4",
        ] {
            std::fs::write(file(name), "x").unwrap();
        }
        // (A list of its own: other tests' files stay.)
        let mut mine = Vec::new();
        let folder = |p: &Path| drop(std::fs::remove_dir_all(p));
        Unfinished::among(&mut mine, &file("half.png"), remove);
        Unfinished::among(&mut mine, &file("parts"), folder);
        // A film goes with its sound, which is named for this program.
        let film = Unfinished::film(&file("film.partial.mp4"));
        let listed = all().iter().position(|(n, ..)| *n == film.0).unwrap();
        mine.push(all().remove(listed));
        take_away(&mut mine);
        let left = [
            "half.png",
            "film.partial.mp4",
            &sound,
            ".ultrafast-export-1-0.wav",
            "whole.png",
            "parts",
        ];
        assert_eq!(left.map(|n| file(n).exists()), [false, false, false, true, true, false]);
        // What is whole is no longer listed.
        let one = Unfinished::file(&file("one.png"));
        let id = one.0;
        assert!(all().iter().any(|(n, ..)| *n == id));
        drop(one);
        assert!(!all().iter().any(|(n, ..)| *n == id));
        // A document that is being replaced is whole.
        replace(&file("film.json"), "{}").unwrap();
        assert_eq!(std::fs::read(file("film.json")).unwrap(), b"{}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
