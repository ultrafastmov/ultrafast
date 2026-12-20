//! What a compiler holds is given back when it is dropped, one session at a
//! time. (In a file of its own: it looks at the memory of the whole process,
//! and at every session it ever ended.)

use std::sync::Mutex;
use ultrafast_shaderc::{Compiler, Target};

/// (Both tests look at, or make, a lot of memory: one after another.)
static ALONE: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
fn held() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:")).unwrap();
    line.trim().strip_suffix("kB").unwrap().trim().parse::<u64>().unwrap() << 10
}

/// What this platform's renderer compiles to.
fn target() -> Target {
    if cfg!(target_os = "macos") {
        Target::Metal
    } else {
        Target::Spirv
    }
}

/// Compiles something (which makes a session, some 150 MB) and is dropped.
fn one(n: usize) {
    let source = format!(
        "RWTexture2D<float4> OUT;\n[shader(\"compute\")][numthreads(8,8,1)]\nvoid k_test(uint3 gid: SV_DispatchThreadID) {{ OUT[gid.xy] = float4({n}); }}\n"
    );
    let mut c = Compiler::new().without_disk_cache();
    c.compile(&source, &["k_test"], target()).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn a_dropped_compiler_gives_back_its_session() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    // (The first loads the library, the next ones use what it freed.)
    one(0);
    one(1);
    let before = held();
    let sessions = 12;
    for n in 2..sessions + 2 {
        one(n);
    }
    let grew = held().saturating_sub(before) >> 20;
    // (They would be 1.5 GB or more if none was given back.)
    assert!(
        grew < 400,
        "{sessions} sessions held {grew} MiB more than the first two did"
    );
}

/// A renderer's compile threads end their sessions together as it is
/// dropped, and an export's workers drop theirs together, while others still
/// make and use sessions. Ended at once, sessions corrupted libslang's heap
/// and the process crashed as it ended (on macOS most). Each now ends alone.
#[test]
fn compilers_on_many_threads_end_one_at_a_time() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for round in 0..3 {
        std::thread::scope(|s| {
            for n in 0..12 {
                s.spawn(move || {
                    // (Some make sessions and compile while others end theirs.)
                    for k in 0..1 + n % 3 {
                        one(100 + round * 100 + n * 10 + k);
                    }
                });
            }
        });
    }
    assert!(
        ultrafast_shaderc::ends_alone(),
        "Slang sessions ended while others ended, were made or compiled"
    );
}
