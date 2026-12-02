//! The commit `ultrafast --version` prints: the checkout's HEAD, or the one
//! `cargo package` recorded in a crate from crates.io. Blank when neither is
//! known (a source archive without .git): the version alone is printed.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    println!("cargo:rustc-env=ULTRAFAST_COMMIT={}", commit(&dir).unwrap_or_default());
}

fn commit(dir: &Path) -> Option<String> {
    from_package(dir).or_else(|| from_checkout(dir))
}

/// `.cargo_vcs_info.json`, which `cargo package` writes beside Cargo.toml:
/// `{"git": {"sha1": "…", "dirty": true}, …}`.
fn from_package(dir: &Path) -> Option<String> {
    let path = dir.join(".cargo_vcs_info.json");
    let text = std::fs::read_to_string(&path).ok()?;
    println!("cargo:rerun-if-changed={}", path.display());
    let sha: String = text
        .split("\"sha1\"")
        .nth(1)?
        .chars()
        .skip_while(|c| !c.is_ascii_hexdigit())
        .take_while(|c| c.is_ascii_hexdigit())
        .collect();
    let sha = short(&sha)?;
    let dirty = text
        .split("\"dirty\"")
        .nth(1)
        .is_some_and(|rest| rest.trim_start_matches([':', ' ', '\n']).starts_with("true"));
    Some(if dirty { format!("{sha}-dirty") } else { sha })
}

/// The checkout's HEAD, marked when its tracked files differ from it. Only in
/// this repository's own checkout: a crate unpacked inside another one
/// (`cargo vendor`) must not print that repository's commit.
fn from_checkout(dir: &Path) -> Option<String> {
    let root = dir.join("../..").canonicalize().ok()?;
    let top = git(&root, &["rev-parse", "--show-toplevel"])?;
    if Path::new(&top).canonicalize().ok()? != root {
        return None;
    }
    // Run again when the commit or the sources change.
    for path in ["HEAD", "logs/HEAD"]
        .iter()
        .filter_map(|p| git(&root, &["rev-parse", "--git-path", p]))
        .map(|p| root.join(p))
        .chain(["crates", "Cargo.toml", "Cargo.lock"].map(|p| root.join(p)))
        .filter(|p| p.exists())
    {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let sha = short(&git(&root, &["rev-parse", "HEAD"])?)?;
    let changed = git(&root, &["status", "--porcelain", "--untracked-files=no"])?;
    Some(if changed.is_empty() {
        sha
    } else {
        format!("{sha}-dirty")
    })
}

fn short(sha: &str) -> Option<String> {
    (sha.len() >= 9 && sha.bytes().all(|b| b.is_ascii_hexdigit())).then(|| sha[..9].to_owned())
}

/// What git prints, or None if it isn't there or says no.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
