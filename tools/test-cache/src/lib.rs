//! A cache folder of their own for ultrafast's tests, whoever runs them and
//! however: tests that drew with the cache of the person at the computer left
//! what they compiled in it, and once removed nearly all it held.
//!
//! Every test program names it, once, at its top:
//!
//! ```text
//! ultrafast_test_cache::own!(); // tests/*.rs
//! #[cfg(test)]
//! ultrafast_test_cache::own!(); // src/lib.rs, src/main.rs, src/bin/*.rs
//! ```
//!
//! From before `main` on, `ULTRAFAST_CACHE_DIR` is then `test-cache` in the
//! folder Cargo builds in, for it and for each program it starts, whatever it
//! was before. `ULTRAFAST_TEST_CACHE_DIR` names another folder.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Has a test program use a cache folder that is not the person's.
#[macro_export]
macro_rules! own {
    () => {
        #[used]
        #[cfg_attr(
            target_vendor = "apple",
            unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")
        )]
        #[cfg_attr(windows, unsafe(link_section = ".CRT$XCU"))]
        #[cfg_attr(
            not(any(target_vendor = "apple", windows)),
            unsafe(link_section = ".init_array")
        )]
        static OWN_CACHE: extern "C" fn() = $crate::before_main;
    };
}

#[doc(hidden)]
pub extern "C" fn before_main() {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    let own = var("ULTRAFAST_TEST_CACHE_DIR").map_or_else(folder, PathBuf::from);
    let fonts = own.join("fonts");
    let _ = std::fs::create_dir_all(&fonts);
    #[cfg(unix)]
    if let Some(real) = real(&var) {
        borrow(&real, &own);
    }
    // SAFETY: before `main` there is one thread.
    unsafe {
        std::env::set_var("ULTRAFAST_CACHE_DIR", &own);
        std::env::set_var("ULTRAFAST_FONT_CACHE_DIR", &fonts);
        std::env::remove_var("ULTRAFAST_SHARED_CACHE_DIR");
    }
}

/// `test-cache` in the folder Cargo builds in (`target`, or its `build-dir`),
/// above the one of a profile, which has Cargo's lock file.
fn folder() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let locked = |d: &&Path| [".cargo-lock", ".cargo-build-lock"].iter().any(|f| d.join(f).exists());
    let builds = exe.ancestors().find(locked).and_then(Path::parent);
    builds.map_or_else(
        || std::env::temp_dir().join("ultrafast-test-cache"),
        |d| d.join("test-cache"),
    )
}

/// The person's cache folder, as `ultrafast_geom::fontfetch::cache_dir` finds
/// it.
#[cfg(unix)]
fn real(var: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let home = PathBuf::from(var("HOME")?);
    let base = if cfg!(target_vendor = "apple") {
        home.join("Library/Caches")
    } else {
        var("XDG_CACHE_HOME").map_or_else(|| home.join(".cache"), PathBuf::from)
    };
    Some(base.join("ultrafast"))
}

/// Links what takes a download and is only ever read once it is there: Slang,
/// and the families of fonts that have files.
#[cfg(unix)]
fn borrow(real: &Path, own: &Path) {
    let folders = |dir: &Path| {
        let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
        all.map(|e| e.path()).filter(|p| p.is_dir()).collect::<Vec<_>>()
    };
    let link = |from: PathBuf, to: &Path| {
        if let Some(name) = from.file_name() {
            // (There already, most times.)
            let _ = std::os::unix::fs::symlink(&from, to.join(name));
        }
    };
    for dir in folders(real) {
        if dir
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("slang-"))
        {
            link(dir, own);
        }
    }
    for dir in folders(&real.join("fonts")) {
        let mut files = std::fs::read_dir(&dir).into_iter().flatten().flatten();
        if files.any(|f| f.path().extension().is_some_and(|x| x == "ttf" || x == "otf")) {
            link(dir, &own.join("fonts"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    own!();

    #[test]
    fn a_test_program_has_a_cache_of_its_own() {
        let dir = PathBuf::from(std::env::var_os("ULTRAFAST_CACHE_DIR").unwrap());
        assert!(dir.is_dir(), "{}", dir.display());
        #[cfg(unix)]
        if let Some(real) = real(&|k| std::env::var_os(k)) {
            assert!(!dir.starts_with(&real), "{}", dir.display());
            for name in [
                "kernels",
                "pipelines",
                "films",
                "jobs",
                "looks",
                "canvases",
                "faces",
                "fonts",
            ] {
                let there = std::fs::symlink_metadata(dir.join(name));
                assert!(!there.is_ok_and(|m| m.is_symlink()), "{name}");
            }
        }
        // A program it starts.
        #[cfg(unix)]
        {
            let mut sh = std::process::Command::new("sh");
            let o = sh.args(["-c", "printf %s \"$ULTRAFAST_CACHE_DIR\""]).output();
            assert_eq!(o.unwrap().stdout, dir.to_string_lossy().as_bytes());
        }
    }

    /// Fails for a test program that would draw with the person's cache.
    #[test]
    fn every_test_program_of_the_workspace_has_one() {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates");
        let rust = |dir: PathBuf| {
            let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
            let all = all.map(|e| e.path());
            all.filter(|p| p.extension().is_some_and(|x| x == "rs"))
                .collect::<Vec<_>>()
        };
        let (mut programs, mut without) = (0, Vec::new());
        for krate in std::fs::read_dir(crates).unwrap().flatten().map(|e| e.path()) {
            let mut roots = rust(krate.join("tests"));
            roots.extend(rust(krate.join("src/bin")));
            roots.extend(
                ["src/lib.rs", "src/main.rs"]
                    .map(|f| krate.join(f))
                    .into_iter()
                    .filter(|f| f.exists()),
            );
            for file in roots {
                programs += 1;
                let text = std::fs::read_to_string(&file).unwrap();
                if !text.lines().any(|l| l == "ultrafast_test_cache::own!();") {
                    without.push(file.display().to_string());
                }
            }
        }
        assert!(programs > 70, "{programs}");
        assert!(
            without.is_empty(),
            "these would use the cache of whoever runs them; each needs \
             `ultrafast_test_cache::own!();` at its top (after `#[cfg(test)]` in `src`):\n{}",
            without.join("\n")
        );
    }
}
