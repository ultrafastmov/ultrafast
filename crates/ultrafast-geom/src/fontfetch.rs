//! Fonts by name from Google Fonts: a family a document names that is not
//! installed is downloaded once (TrueType, every weight and style it has)
//! into a per-user cache and used from there. `ULTRAFAST_OFFLINE=1` turns
//! downloading off; cached families still load.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Where downloaded fonts live: the platform cache directory
/// (`ULTRAFAST_FONT_CACHE_DIR` names another; `ULTRAFAST_CACHE_DIR` doesn't
/// count here, and who sets it would have every font downloaded again).
pub fn cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("ULTRAFAST_FONT_CACHE_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    if cfg!(windows)
        && let Some(local) = std::env::var_os("LOCALAPPDATA")
    {
        return PathBuf::from(local).join("ultrafast").join("fonts");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let base = if cfg!(target_os = "macos") {
        home.join("Library/Caches")
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache"))
    };
    base.join("ultrafast").join("fonts")
}

fn slug(family: &str) -> String {
    family
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

/// When the network last gave no answer for a family.
type Silent = Option<Instant>;

/// One at a time for each family: whoever wants one that is being downloaded
/// waits for it, and finds all of it.
fn alone<T>(family: &str, f: impl FnOnce(&mut Silent) -> T) -> T {
    static EACH: Mutex<BTreeMap<String, Arc<Mutex<Silent>>>> = Mutex::new(BTreeMap::new());
    let one = {
        let mut each = EACH.lock().unwrap_or_else(PoisonError::into_inner);
        each.entry(slug(family)).or_default().clone()
    };
    let mut silent = one.lock().unwrap_or_else(PoisonError::into_inner);
    f(&mut silent)
}

/// Writes `bytes` next to `path`, to be moved there ([`std::fs::rename`]) once
/// it is all there.
fn beside(path: &Path, bytes: &[u8]) -> std::io::Result<PathBuf> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let nth = NEXT.fetch_add(1, Ordering::Relaxed);
    let part = path.with_extension(format!("{}-{nth}.part", std::process::id()));
    std::fs::write(&part, bytes).map(|_| part)
}

/// Writes a file whole: whoever looks for it meanwhile, in this program or in
/// another, finds all of it or nothing.
pub fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let part = beside(path, bytes)?;
    std::fs::rename(&part, path).inspect_err(|_| drop(std::fs::remove_file(&part)))
}

enum Got {
    Body(Vec<u8>),
    /// The server answered no (an HTTP error).
    No,
    /// No answer at all: offline, or no curl.
    Offline,
}

fn get(url: &str) -> Got {
    get_within(url, 15)
}

fn get_within(url: &str, seconds: u32) -> Got {
    // The status code comes back after the body: curl's own exit code for an
    // HTTP error is not reliable (a 400 over HTTP/2 can exit 56, not 22).
    let Ok(o) = Command::new("curl")
        .args(["-sL", "--max-time", &seconds.to_string(), "-w", "\n%{http_code}", url])
        .output()
    else {
        return Got::Offline;
    };
    let mut body = o.stdout;
    let cut = body.iter().rposition(|&b| b == b'\n').unwrap_or(0);
    let code: u32 = std::str::from_utf8(&body[cut..])
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    body.truncate(cut);
    match code {
        200..=299 => Got::Body(body),
        // 000: no answer at all.
        0 => Got::Offline,
        _ => Got::No,
    }
}

/// Noto Color Emoji with bitmap strikes (CBDT: the build Linux
/// distributions ship and the render service draws with), for a machine
/// whose emoji font draws color another way (Windows' Segoe UI Emoji uses
/// COLR layers) or that has none. Downloaded once (10.7 MB) and checked
/// against its hash; empty when offline or the download fails.
pub fn fetch_emoji() -> Vec<PathBuf> {
    alone("noto-color-emoji", |_| emoji())
}

fn emoji() -> Vec<PathBuf> {
    const URL: &str = "https://github.com/googlefonts/noto-emoji/raw/v2.051/fonts/NotoColorEmoji.ttf";
    const SHA256: &str = "72a635cb3d2f3524c51620cdde406b217204e8a6a06c6a096ff8ed4b5fd6e27b";
    let dir = cache_dir().join("noto-color-emoji");
    let path = dir.join("NotoColorEmoji.ttf");
    if path.exists() {
        return vec![path];
    }
    if std::env::var_os("ULTRAFAST_OFFLINE").is_some() {
        return Vec::new();
    }
    // A failed download is not retried for a day.
    let marker = dir.join(".missing");
    if std::fs::metadata(&marker)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().map(|e| e.as_secs() < 86_400).unwrap_or(true))
    {
        return Vec::new();
    }
    let _ = std::fs::create_dir_all(&dir);
    let fetched = match get_within(URL, 120) {
        Got::Body(bytes) => {
            use sha2::Digest;
            let hash: String = sha2::Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            (hash == SHA256).then_some(bytes)
        }
        _ => None,
    };
    let Some(bytes) = fetched else {
        let _ = std::fs::write(&marker, b"");
        return Vec::new();
    };
    match write_whole(&path, &bytes) {
        Ok(()) => vec![path],
        Err(_) => Vec::new(),
    }
}

/// Font files of `family`, in the order of their names: from the cache, or
/// downloaded into it. Empty when the family is unknown or the network is off.
pub fn fetch(family: &str) -> Vec<PathBuf> {
    alone(family, |silent| fetch_alone(family, silent))
}

fn fetch_alone(family: &str, silent: &mut Silent) -> Vec<PathBuf> {
    let dir = cache_dir().join(slug(family));
    let mut have: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|r| {
            r.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "ttf" || x == "otf"))
                .collect()
        })
        .unwrap_or_default();
    have.sort();
    if !have.is_empty() || std::env::var_os("ULTRAFAST_OFFLINE").is_some() {
        return have;
    }
    // (Who asks next needn't wait for the same silence.)
    if silent.is_some_and(|t| t.elapsed() < Duration::from_secs(60)) {
        return Vec::new();
    }
    // A family Google does not have is remembered for a day.
    let marker = dir.join(".missing");
    if std::fs::metadata(&marker)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().map(|e| e.as_secs() < 86_400).unwrap_or(true))
    {
        return Vec::new();
    }
    let name = family.trim().replace(' ', "+");
    let mut css = None;
    // Google refuses a weight range wider than the family has, so walk
    // the common ranges (widest first) before falling back to statics:
    // a family that stops at 900 or starts at 400 still gets every weight.
    let mut tries = Vec::new();
    for ital in [true, false] {
        for hi in [900, 800, 700] {
            for lo in [100, 200, 300, 400] {
                tries.push(if ital {
                    format!("https://fonts.googleapis.com/css2?family={name}:ital,wght@0,{lo}..{hi};1,{lo}..{hi}")
                } else {
                    format!("https://fonts.googleapis.com/css2?family={name}:wght@{lo}..{hi}")
                });
            }
        }
    }
    // All at once (each refusal is a round trip): the widest that answers.
    let answers: Vec<Got> = std::thread::scope(|scope| {
        let jobs: Vec<_> = tries.iter().map(|u| scope.spawn(move || get(u))).collect();
        jobs.into_iter().map(|j| j.join().unwrap_or(Got::Offline)).collect()
    });
    if answers.iter().all(|a| matches!(a, Got::Offline)) {
        *silent = Some(Instant::now());
        return Vec::new();
    }
    for a in answers {
        if let Got::Body(b) = a {
            css = String::from_utf8(b).ok();
            break;
        }
    }
    // A static family (no weight axis) refuses ranges: ask for each weight
    // and style on its own and keep the ones it has (Poppins: 18 files).
    if css.is_none() {
        let bodies: Vec<String> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..2)
                .flat_map(|ital| (1..=9).map(move |w| (ital, w * 100)))
                .map(|(ital, w)| {
                    let u = format!("https://fonts.googleapis.com/css2?family={name}:ital,wght@{ital},{w}");
                    scope.spawn(move || match get(&u) {
                        Got::Body(b) => String::from_utf8(b).ok(),
                        _ => None,
                    })
                })
                .collect();
            jobs.into_iter().filter_map(|j| j.join().ok().flatten()).collect()
        });
        if !bodies.is_empty() {
            css = Some(bodies.join("\n"));
        }
    }
    if css.is_none() {
        for u in [
            format!("https://fonts.googleapis.com/css2?family={name}:ital,wght@0,400;0,700;1,400;1,700"),
            format!("https://fonts.googleapis.com/css2?family={name}:wght@400;700"),
            format!("https://fonts.googleapis.com/css2?family={name}"),
        ] {
            match get(&u) {
                Got::Body(b) => {
                    css = String::from_utf8(b).ok();
                    break;
                }
                Got::No => continue,
                Got::Offline => {
                    *silent = Some(Instant::now());
                    return Vec::new();
                }
            }
        }
    }
    let _ = std::fs::create_dir_all(&dir);
    let Some(css) = css else {
        let _ = std::fs::write(&marker, b"");
        return Vec::new();
    };
    let mut urls: Vec<String> = Vec::new();
    for part in css.split("url(").skip(1) {
        if let Some(u) = part.split(')').next()
            && (u.ends_with(".ttf") || u.ends_with(".otf"))
            && !urls.contains(&u.to_string())
        {
            urls.push(u.to_string());
        }
    }
    // Every weight and style at once, and in place together: a family that has
    // only some of them so far would be taken for all there is of it.
    let got: Vec<(PathBuf, PathBuf)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = urls
            .iter()
            .enumerate()
            .map(|(k, u)| {
                let dir = &dir;
                scope.spawn(move || {
                    let Got::Body(bytes) = get(u) else { return None };
                    let ext = if u.ends_with(".otf") { "otf" } else { "ttf" };
                    let p = dir.join(format!("{}-{k}.{ext}", slug(family)));
                    Some((beside(&p, &bytes).ok()?, p))
                })
            })
            .collect();
        jobs.into_iter().filter_map(|j| j.join().ok().flatten()).collect()
    });
    let mut out: Vec<PathBuf> = got
        .into_iter()
        .filter_map(|(part, p)| std::fs::rename(part, &p).ok().map(|_| p))
        .collect();
    out.sort();
    if !out.is_empty() {
        eprintln!(
            "ultrafast: font `{family}` downloaded from Google Fonts into {}",
            dir.display()
        );
    }
    out
}

/// Fetches the families not yet cached, several at once (a document naming
/// a few new families would otherwise wait for each in turn).
pub fn prefetch(families: &[String]) {
    // (Each asks for a dozen things at a time.)
    for some in families.chunks(8) {
        std::thread::scope(|scope| {
            for f in some {
                scope.spawn(move || {
                    let _ = fetch(f);
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Who asks for a family while another is getting it waits, and has it:
    /// they are never at it together. Another family waits for nobody.
    #[test]
    fn a_family_is_got_by_one_at_a_time() {
        let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for name in ["Test Family One", "test family one"].repeat(8) {
                let (inside, most) = (&inside, &most);
                s.spawn(move || {
                    alone(name, |_| {
                        most.fetch_max(inside.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(2));
                        inside.fetch_sub(1, Ordering::SeqCst);
                    })
                });
            }
        });
        assert_eq!(most.load(Ordering::SeqCst), 1);
        alone("Test Family One", |_| alone("Test Family Two", |_| {}));
    }

    /// Many who write the same file, and many who read it: nobody reads a part
    /// of it, and nothing else is left lying there.
    #[test]
    fn a_file_is_there_whole_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("ultrafast-whole-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, all) = (dir.join("a.png"), vec![7u8; 1 << 20]);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..20).for_each(|_| write_whole(&path, &all).unwrap_or_default()));
                s.spawn(|| {
                    for _ in 0..50 {
                        assert!(std::fs::read(&path).map_or(true, |b| b == all));
                    }
                });
            }
        });
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["a.png"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
