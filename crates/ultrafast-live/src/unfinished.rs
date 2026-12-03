//! Files that aren't whole yet. A program that has to stop at once, because
//! the computer's memory is nearly full, takes them away first: what it leaves
//! behind is whole.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

enum What {
    /// And how it is taken away.
    Path(PathBuf, fn(&Path)),
    /// A program that writes one.
    Program(u32),
}

static ALL: Mutex<Vec<(u64, What)>> = Mutex::new(Vec::new());

fn all() -> MutexGuard<'static, Vec<(u64, What)>> {
    ALL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Something that isn't whole for as long as this is held. (Made before it
/// is: none is begun once the program is stopping.)
#[derive(Debug)]
pub struct Unfinished(u64);

impl Unfinished {
    pub fn file(path: &Path) -> Unfinished {
        Unfinished::of(path, |p| {
            let _ = std::fs::remove_file(p);
        })
    }

    /// What `take_away` takes away.
    pub fn of(path: &Path, take_away: fn(&Path)) -> Unfinished {
        Unfinished::among(&mut all(), What::Path(path.to_path_buf(), take_away))
    }

    fn among(all: &mut Vec<(u64, What)>, what: What) -> Unfinished {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        all.push((n, what));
        Unfinished(n)
    }
}

/// Starts a program that writes a file, which ends with this one if it has
/// to stop at once (on its own it would make a file of what it was given).
pub fn spawn(command: &mut Command) -> std::io::Result<(Child, Unfinished)> {
    spawn_among(&mut all(), command)
}

fn spawn_among(all: &mut Vec<(u64, What)>, command: &mut Command) -> std::io::Result<(Child, Unfinished)> {
    let child = command.spawn()?;
    let unfinished = Unfinished::among(all, What::Program(child.id()));
    Ok((child, unfinished))
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        all().retain(|(n, ..)| *n != self.0);
    }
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

fn take_away(all: &mut Vec<(u64, What)>) {
    let program = |w: &What| match w {
        What::Program(id) => Some(*id),
        What::Path(..) => None,
    };
    end(&all.iter().filter_map(|(_, w)| program(w)).collect::<Vec<_>>());
    for (_, what) in all.drain(..) {
        if let What::Path(path, take_away) = what {
            take_away(&path);
        }
    }
}

/// Ends programs this one started, and waits (not long) until they are gone.
#[cfg(unix)]
fn end(programs: &[u32]) {
    // SAFETY: signals and waits for this process's own children.
    let kill = |id: &u32| unsafe { libc::kill(*id as i32, libc::SIGKILL) };
    let gone = |id: &u32| unsafe { libc::waitpid(*id as i32, std::ptr::null_mut(), libc::WNOHANG) } != 0;
    programs.iter().for_each(|id| {
        kill(id);
    });
    for _ in 0..100 {
        if programs.iter().all(gone) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(not(unix))]
fn end(_: &[u32]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_not_whole_is_taken_away_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("ultrafast-unfinished-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("parts")).unwrap();
        let file = |name: &str| dir.join(name);
        for name in ["half.png", "whole.png", "parts/part1.mp4"] {
            std::fs::write(file(name), "x").unwrap();
        }
        // (A list of its own: other tests' files stay.)
        let mut mine = Vec::new();
        let gone = |p: &Path| drop(std::fs::remove_dir_all(p).or_else(|_| std::fs::remove_file(p)));
        for name in ["half.png", "parts"] {
            Unfinished::among(&mut mine, What::Path(file(name), gone));
        }
        // A program that would make a file once nothing is written to it.
        #[cfg(unix)]
        let (mut late, _late) = {
            let mut c = Command::new("sh");
            c.args(["-c", "cat > /dev/null; echo > \"$0\""]).arg(file("late.mp4"));
            spawn_among(&mut mine, c.stdin(std::process::Stdio::piped())).unwrap()
        };
        take_away(&mut mine);
        assert_eq!(["half.png", "whole.png", "parts"].map(|n| file(n).exists()), [false, true, false]);
        #[cfg(unix)]
        {
            drop(late.stdin.take());
            let _ = late.wait();
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!file("late.mp4").exists());
        }
        // What is whole is no longer listed.
        let one = Unfinished::file(&file("one.png"));
        let id = one.0;
        assert!(all().iter().any(|(n, _)| *n == id));
        drop(one);
        assert!(!all().iter().any(|(n, _)| *n == id));
        // A document that is being replaced is whole.
        replace(&file("film.json"), "{}").unwrap();
        assert_eq!(std::fs::read(file("film.json")).unwrap(), b"{}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
