//! What a compiler holds is given back when it is dropped. (In a file of its
//! own: it looks at the memory of the whole process.)
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::sync::Mutex;
use ultrafast_shaderc::{Compiler, Target};

/// (Both tests look at, or make, a lot of memory: one after another.)
static ALONE: Mutex<()> = Mutex::new(());

fn held() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:")).unwrap();
    line.trim().strip_suffix("kB").unwrap().trim().parse::<u64>().unwrap() << 10
}

/// Compiles something (which makes a session, some 150 MB) and is dropped.
fn one(n: usize) {
    let source = format!(
        "RWTexture2D<float4> OUT;\n[shader(\"compute\")][numthreads(8,8,1)]\nvoid k_test(uint3 gid: SV_DispatchThreadID) {{ OUT[gid.xy] = float4({n}); }}\n"
    );
    let mut c = Compiler::new().without_disk_cache();
    c.compile(&source, &["k_test"], Target::Spirv).unwrap();
}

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

#[test]
fn compilers_on_many_threads_end_at_once() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for round in 0..3 {
        std::thread::scope(|s| {
            for n in 0..6 {
                s.spawn(move || one(100 + round * 10 + n));
            }
        });
    }
}
