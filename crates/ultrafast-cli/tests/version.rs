//! `ultrafast --version` prints the version and the commit it was built from,
//! so two builds of one version can be told apart.

ultrafast_test_cache::own!();

use std::path::Path;
use std::process::Command;

fn run(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

#[test]
fn version_names_the_commit() {
    for flag in ["--version", "-V", "version"] {
        let line = run(env!("CARGO_BIN_EXE_ultrafast"), &[flag]).expect(flag);
        let rest = line
            .strip_prefix(concat!("ultrafast ", env!("CARGO_PKG_VERSION")))
            .unwrap_or_else(|| panic!("{line}"));
        // Nothing, or " (commit)", or " (commit-dirty)".
        let commit = rest
            .strip_prefix(" (")
            .and_then(|r| r.strip_suffix(')'))
            .unwrap_or_else(|| {
                assert!(rest.is_empty(), "{line}");
                ""
            });
        let sha = commit.strip_suffix("-dirty").unwrap_or(commit);
        if sha.is_empty() {
            continue;
        }
        assert!(sha.len() == 9 && sha.bytes().all(|b| b.is_ascii_hexdigit()), "{line}");

        // In this repository's checkout, it is HEAD.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let root = root.to_str().unwrap();
        if let Some(head) = run("git", &["-C", root, "rev-parse", "HEAD"]) {
            assert!(head.starts_with(sha), "{line}, HEAD is {head}");
        }
    }
}
