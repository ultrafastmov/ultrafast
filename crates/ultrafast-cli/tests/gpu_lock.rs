//! `ULTRAFAST_GPU_LOCK` with the `flock` command: a job under `flock` holds
//! the lock for the `uf` it starts, and other `uf`s wait for it.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DOC: &str = r##"{"version":1,"format":{"width":64,"height":36,"fps":30,"duration":1},"output":"a",
"nodes":{"a":{"op":"solid","params":{"color":"#ff0000"}}}}"##;

fn render(dir: &Path, out: &str) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ultrafast"));
    c.current_dir(dir)
        .args(["render", "doc.json", "--out", out])
        .env("ULTRAFAST_GPU_LOCK", dir.join("gpu.lock"));
    c
}

#[test]
fn uf_and_flock_take_turns() {
    if Command::new("flock").arg("--version").output().is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("ultrafast-gpu-lock-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("doc.json"), DOC).unwrap();

    // Alone, and started under flock (through a shell and timeout, as job
    // scripts do): no waiting.
    let o = render(&dir, "alone.png").output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("waiting"));
    let o = Command::new("flock")
        .current_dir(&dir)
        .args(["gpu.lock", "timeout", "30", "sh", "-c"])
        .arg(format!(
            "{} render doc.json --out under.png",
            env!("CARGO_BIN_EXE_ultrafast")
        ))
        .env("ULTRAFAST_GPU_LOCK", dir.join("gpu.lock"))
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(dir.join("under.png").exists());

    // Somebody else's flock: waited for.
    let mut other = Command::new("flock")
        .current_dir(&dir)
        .args(["gpu.lock", "sleep", "2"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(500));
    let t0 = Instant::now();
    // A check needs next to none of the GPU: it doesn't wait.
    let o = Command::new(env!("CARGO_BIN_EXE_ultrafast"))
        .current_dir(&dir)
        .args(["check", "doc.json"])
        .env("ULTRAFAST_GPU_LOCK", dir.join("gpu.lock"))
        .output()
        .unwrap();
    assert!(o.status.success());
    assert!(!String::from_utf8_lossy(&o.stderr).contains("waiting"));
    let o = render(&dir, "after.png").output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.success(), "{said}");
    assert!(
        said.contains("waiting for the GPU") && said.contains("got the GPU"),
        "{said}"
    );
    assert!(t0.elapsed() > Duration::from_millis(1000), "{:?}", t0.elapsed());
    other.wait().unwrap();

    // Without being asked to, nothing waits.
    let mut other = Command::new("flock")
        .current_dir(&dir)
        .args(["gpu.lock", "sleep", "5"])
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let o = render(&dir, "free.png")
        .env_remove("ULTRAFAST_GPU_LOCK")
        .output()
        .unwrap();
    assert!(o.status.success() && !String::from_utf8_lossy(&o.stderr).contains("waiting"));
    let _ = other.kill();
    let _ = other.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
