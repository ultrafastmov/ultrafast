//! What a compiled kernel (SPIR-V) says it needs, before a driver is asked to
//! compile and run it.

/// The memory each thread of the code keeps for itself, in bytes, with what
/// a function's variables take in every place it is called from (drivers put
/// the functions there). 0 for what isn't SPIR-V.
pub fn own_memory(code: &[u8]) -> u64 {
    let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    if words.first() != Some(&0x0723_0203) || words.len() < 5 {
        return 0;
    }
    let ids = (words[3] as usize).min(words.len());
    // By id: the bytes of a type, the value of a constant, what a pointer
    // points to (and in which memory).
    let (mut size, mut value) = (vec![0u64; ids], vec![None; ids]);
    let mut points = vec![(u32::MAX, 0u32); ids];
    let mut functions = Functions::default();
    let mut shared = 0u64;
    let mut i = 5;
    while i < words.len() {
        let (op, n) = (words[i] & 0xffff, (words[i] >> 16) as usize);
        let Some(args) = words.get(i + 1..i + n.max(1)) else {
            break;
        };
        i += n.max(1);
        let arg = |k: usize| args.get(k).copied().unwrap_or(0);
        let of = |size: &[u64], id: u32| size.get(id as usize).copied().unwrap_or(0);
        // The bytes of the type this defines.
        let bytes = match op {
            TYPE_BOOL => Some(4),
            TYPE_INT | TYPE_FLOAT => Some(arg(1) as u64 / 8),
            TYPE_VECTOR | TYPE_MATRIX => Some(of(&size, arg(1)).saturating_mul(arg(2) as u64)),
            TYPE_ARRAY => {
                // (One whose length is only known later is as large as can be.)
                let length = value.get(arg(2) as usize).copied().flatten().unwrap_or(u64::MAX);
                Some(of(&size, arg(1)).saturating_mul(length))
            }
            TYPE_STRUCT => Some(
                args.iter()
                    .skip(1)
                    .fold(0u64, |sum, &t| sum.saturating_add(of(&size, t))),
            ),
            TYPE_POINTER => {
                if let Some(p) = points.get_mut(arg(0) as usize) {
                    *p = (arg(1), arg(2));
                }
                Some(8)
            }
            CONSTANT | SPEC_CONSTANT => {
                if let Some(v) = value.get_mut(arg(1) as usize) {
                    *v = Some(arg(2) as u64 | (arg(3) as u64) << 32);
                }
                None
            }
            VARIABLE => {
                let (memory, t) = points.get(arg(0) as usize).copied().unwrap_or((u32::MAX, 0));
                match memory {
                    FUNCTION_MEMORY => functions.keeps(of(&size, t)),
                    PRIVATE | WORKGROUP => shared = shared.saturating_add(of(&size, t)),
                    _ => {}
                }
                None
            }
            FUNCTION => {
                functions.begins(arg(1));
                None
            }
            CALL => {
                functions.calls(arg(2));
                None
            }
            _ => None,
        };
        if let (Some(bytes), Some(s)) = (bytes, size.get_mut(arg(0) as usize)) {
            *s = bytes;
        }
    }
    shared.saturating_add(functions.most())
}

const TYPE_BOOL: u32 = 20;
const TYPE_INT: u32 = 21;
const TYPE_FLOAT: u32 = 22;
const TYPE_VECTOR: u32 = 23;
const TYPE_MATRIX: u32 = 24;
const TYPE_ARRAY: u32 = 28;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const SPEC_CONSTANT: u32 = 50;
const FUNCTION: u32 = 54;
const CALL: u32 = 57;
const VARIABLE: u32 = 59;
const WORKGROUP: u32 = 4;
const PRIVATE: u32 = 6;
const FUNCTION_MEMORY: u32 = 7;

/// The functions of the code in their order: their ids, what each keeps
/// itself, and whom it calls.
#[derive(Default)]
struct Functions {
    ids: Vec<u32>,
    own: Vec<u64>,
    calls: Vec<Vec<u32>>,
}

impl Functions {
    fn begins(&mut self, id: u32) {
        self.ids.push(id);
        self.own.push(0);
        self.calls.push(Vec::new());
    }

    fn keeps(&mut self, bytes: u64) {
        if let Some(own) = self.own.last_mut() {
            *own = own.saturating_add(bytes);
        }
    }

    fn calls(&mut self, id: u32) {
        if let Some(calls) = self.calls.last_mut() {
            calls.push(id);
        }
    }

    /// The most that one of them keeps, with all it calls.
    fn most(&self) -> u64 {
        let at: std::collections::HashMap<u32, usize> = self.ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        // (None: not known yet. A function is done after those it calls.)
        let mut done: Vec<Option<u64>> = vec![None; self.ids.len()];
        let mut begun = vec![false; self.ids.len()];
        for first in 0..self.ids.len() {
            let mut open = vec![first];
            while let Some(&f) = open.last() {
                if done[f].is_some() {
                    open.pop();
                    continue;
                }
                let called = || self.calls[f].iter().filter_map(|id| at.get(id).copied());
                if !begun[f] {
                    begun[f] = true;
                    open.extend(called().filter(|&c| done[c].is_none() && !begun[c]));
                    continue;
                }
                // (One that calls itself has no end.)
                done[f] = Some(called().fold(self.own[f], |sum, c| sum.saturating_add(done[c].unwrap_or(u64::MAX))));
                open.pop();
            }
        }
        done.into_iter().flatten().max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileError, Compiler, MOST_OWN, Stage, Target};

    fn source(code: &str, value: &str) -> String {
        format!(
            "WTexture2D<float4> OUT;\nStructuredBuffer<float> P;\n{code}\n[shader(\"compute\")][numthreads(8,8,1)]\nvoid k_test(uint3 gid: \
             SV_DispatchThreadID) {{ OUT.Store(gid.xy, float4({value})); }}\n"
        )
    }

    /// What the kernel keeps, whether or not it may be compiled.
    fn kernel(code: &str, value: &str) -> u64 {
        let code = Compiler::new()
            .without_disk_cache()
            .get(&source(code, value), &[("k_test", Stage::Compute)], Target::Spirv)
            .unwrap()
            .code;
        own_memory(&code)
    }

    #[test]
    fn a_kernel_says_how_much_each_of_its_threads_keeps() {
        assert!(kernel("", "P[0]") < 1000);
        let table = |n: usize| format!("static float a[{n}];\nfloat at(int i) {{ a[i] = P[0]; return a[i + 1]; }}");
        for n in [1000, 100_000, 100_000_000] {
            let own = kernel(&table(n), "at(gid.x) + at(gid.y)");
            assert!((4 * n as u64..4 * n as u64 + 4000).contains(&own), "{n}: {own}");
        }
        // One of a function's own, in every place it is called from.
        let own = kernel(
            "[noinline] float at(int i) { float a[5000]; for (int k = 0; k < 5000; k++) a[(k * 7 + i) % 5000] = P[k]; return a[i % 5000] + a[int(P[i]) % 5000]; }",
            "at(gid.x) + at(gid.y) + at(gid.x + gid.y)",
        );
        assert!((60_000..70_000).contains(&own), "{own}");
        // What the threads of a group share.
        let own = kernel("groupshared float a[30000];", "a[gid.x]");
        assert!((120_000..130_000).contains(&own), "{own}");
        // Only those within the limit are compiled.
        let mut compiler = Compiler::new().without_disk_cache();
        let mut compile =
            |n: u64| compiler.compile(&source(&table(n as usize), "at(gid.x)"), &["k_test"], Target::Spirv);
        assert!(compile(MOST_OWN / 4 - 1000).is_ok());
        let e = compile(MOST_OWN / 4 + 1000).unwrap_err();
        assert!(matches!(e, CompileError::TooLarge(_)), "{e}");
        let said = e.to_string();
        assert!(
            said.contains("KiB for each pixel") && said.contains("they may take 64 KiB"),
            "{said}"
        );
    }

    #[test]
    fn what_is_no_spirv_or_cut_off_asks_for_nothing_or_ends() {
        assert_eq!(own_memory(b""), 0);
        assert_eq!(own_memory(b"#include <metal_stdlib>"), 0);
        let code = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let head = [0x0723_0203, 0, 0, u32::MAX, 0];
        let torn = [&head[..], &[9 << 16 | TYPE_ARRAY, 1]].concat();
        assert_eq!(own_memory(&code(&torn)), 0);
        // An instruction of no length.
        assert_eq!(own_memory(&code(&[&head[..], &[0, 0]].concat())), 0);
        // A function that calls itself.
        let (begin, call) = ([5 << 16 | FUNCTION, 1, 2, 0, 1], [4 << 16 | CALL, 1, 3, 2]);
        let itself = [&head[..], &begin, &call].concat();
        assert_eq!(own_memory(&code(&itself)), u64::MAX);
    }
}
