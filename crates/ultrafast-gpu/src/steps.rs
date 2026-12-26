//! Which commands of a list can run side by side: each gets a step, which
//! comes after those of all that it has to wait for.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// What a command uses of a buffer or a picture (by its raw handle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Use {
    /// All of it, or nobody knows what.
    All(u64),
    /// The part that starts at this byte: two parts are one and the same, or
    /// have nothing in common.
    Part(u64, u64),
    /// Places that nothing used since [`Steps::again`] (written).
    New(u64),
}

/// The last steps something was written and read in (0: none so far).
#[derive(Debug, Clone, Copy, Default)]
struct Last {
    wrote: u32,
    read: u32,
}

impl Last {
    fn add(&mut self, step: u32, writes: bool) {
        let at = if writes { &mut self.wrote } else { &mut self.read };
        *at = step.max(*at);
    }

    /// What one that reads it waits for, or one that writes it.
    fn before(&self, writes: bool) -> u32 {
        if writes { self.wrote.max(self.read) } else { self.wrote }
    }
}

/// The last steps a buffer or picture was used in: as a whole, any part of it,
/// and new places in it.
#[derive(Debug, Clone, Copy, Default)]
struct Used {
    all: Last,
    parts: Last,
    new: u32,
}

/// For handles, which are different numbers already.
#[derive(Default)]
struct Quick(u64);

impl Hasher for Quick {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u64(*b as u64);
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type Known<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;

/// What the commands so far use, and when.
#[derive(Default)]
pub(crate) struct Steps {
    used: Known<u64, Used>,
    parts: Known<(u64, u64), Last>,
    /// The step of the command before, and what it writes with those before it
    /// that it was beside.
    last: u32,
    wrote: Vec<Use>,
}

impl Steps {
    /// The step of the next command, from 1 on: after all that wrote what it
    /// `reads`, and all that used what it `writes`. `beside`: it needs nothing
    /// of the command before, nor of those that one was beside.
    pub fn next(&mut self, reads: &[Use], writes: &[Use], beside: bool) -> u32 {
        if !beside {
            self.wrote.clear();
        }
        let mut before = 0;
        for (uses, writes) in [(reads, false), (writes, true)] {
            for u in uses {
                before = before.max(self.before(*u, writes));
            }
        }
        let step = match beside {
            true => self.last.max(before + 1),
            false => before + 1,
        };
        for (uses, writes) in [(reads, false), (writes, true)] {
            for u in uses {
                self.add(*u, step, writes);
            }
        }
        self.wrote.extend_from_slice(writes);
        self.last = step;
        step
    }

    /// The last step that one that uses this so has to wait for.
    fn before(&self, u: Use, writes: bool) -> u32 {
        let of = match u {
            Use::All(of) | Use::Part(of, _) | Use::New(of) => of,
        };
        // (What it shares with those it is beside, they waited for already.)
        if self.wrote.iter().any(|w| *w == u || *w == Use::All(of)) {
            return 0;
        }
        let Some(used) = self.used.get(&of) else { return 0 };
        match u {
            Use::All(_) => used.all.before(writes).max(used.parts.before(writes)).max(used.new),
            Use::Part(_, at) => {
                let part = self.parts.get(&(of, at)).map_or(0, |p| p.before(writes));
                used.all.before(writes).max(part).max(used.new)
            }
            Use::New(_) => used.all.wrote,
        }
    }

    fn add(&mut self, u: Use, step: u32, writes: bool) {
        match u {
            Use::All(of) => self.used.entry(of).or_default().all.add(step, writes),
            Use::Part(of, at) => {
                self.used.entry(of).or_default().parts.add(step, writes);
                self.parts.entry((of, at)).or_default().add(step, writes);
            }
            Use::New(of) => {
                let used = self.used.entry(of).or_default();
                used.new = step.max(used.new);
            }
        }
    }

    /// The places of this buffer or picture are given out anew: what uses any
    /// of them from here on comes after all that used it so far.
    pub fn again(&mut self, of: u64) {
        if let Some(u) = self.used.get_mut(&of) {
            u.all.wrote = u.all.before(true).max(u.parts.before(true)).max(u.new);
        }
    }

    /// Forgets all of them: what comes next is waited for on its own.
    pub fn forget(&mut self) {
        self.used.clear();
        self.parts.clear();
        self.wrote.clear();
        self.last = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Use::{All, New, Part};

    #[test]
    fn a_command_comes_after_what_it_needs() {
        let mut s = Steps::default();
        // Two are drawn side by side, and one of both.
        assert_eq!(s.next(&[], &[All(1)], false), 1);
        assert_eq!(s.next(&[], &[All(2)], false), 1);
        assert_eq!(s.next(&[All(1), All(2)], &[All(3)], false), 2);
        // Others may read them at that time, too; writing waits for those.
        assert_eq!(s.next(&[All(1)], &[All(4)], false), 2);
        assert_eq!(s.next(&[], &[All(1)], false), 3);
        assert_eq!(s.next(&[All(1)], &[], false), 4);
        // What was not read since is written after what wrote it.
        assert_eq!(s.next(&[], &[All(4)], false), 3);
        s.forget();
        assert_eq!(s.next(&[All(1)], &[], false), 1);
    }

    #[test]
    fn parts_of_a_buffer_are_used_side_by_side() {
        let mut s = Steps::default();
        assert_eq!(s.next(&[], &[Part(1, 0)], false), 1);
        assert_eq!(s.next(&[], &[Part(1, 256)], false), 1);
        assert_eq!(s.next(&[Part(1, 0)], &[Part(1, 512)], false), 2);
        assert_eq!(s.next(&[Part(1, 256)], &[], false), 2);
        // One that uses all of it waits for each, and each for that one.
        assert_eq!(s.next(&[All(1)], &[], false), 3);
        assert_eq!(s.next(&[Part(1, 0)], &[], false), 2);
        assert_eq!(s.next(&[], &[Part(1, 1024)], false), 4);
        assert_eq!(s.next(&[], &[All(1)], false), 5);
        assert_eq!(s.next(&[Part(1, 2048)], &[], false), 6);
    }

    #[test]
    fn new_places_wait_for_nothing() {
        let mut s = Steps::default();
        assert_eq!(s.next(&[], &[New(1)], false), 1);
        assert_eq!(s.next(&[All(1)], &[All(2)], false), 2);
        assert_eq!(s.next(&[All(2)], &[All(3)], false), 3);
        // More of them, though it is being read.
        assert_eq!(s.next(&[], &[New(1)], false), 1);
        assert_eq!(s.next(&[All(1)], &[], false), 2);
        // One that is put there late is waited for by those that read it.
        assert_eq!(s.next(&[All(3)], &[New(1)], false), 4);
        assert_eq!(s.next(&[All(1)], &[], false), 5);
        // Given out again: after all that read it.
        s.again(1);
        assert_eq!(s.next(&[], &[New(1)], false), 6);
        assert_eq!(s.next(&[All(1)], &[], false), 7);
        s.again(7);
        assert_eq!(s.next(&[], &[New(7)], false), 1);
    }

    #[test]
    fn those_beside_one_another_share_a_step() {
        let mut s = Steps::default();
        assert_eq!(s.next(&[], &[All(1)], false), 1);
        assert_eq!(s.next(&[All(1)], &[All(9), Part(8, 0)], false), 2);
        assert_eq!(s.next(&[All(1)], &[All(9), Part(8, 0)], true), 2);
        // One of them needs what comes later: so do those beside it.
        assert_eq!(s.next(&[All(1)], &[All(2)], false), 2);
        assert_eq!(s.next(&[All(2)], &[All(3)], false), 3);
        assert_eq!(s.next(&[], &[All(9)], false), 3);
        assert_eq!(s.next(&[All(3)], &[All(9)], true), 4);
        assert_eq!(s.next(&[], &[All(9)], true), 4);
        // It is not beside those before the one it follows.
        assert_eq!(s.next(&[All(9)], &[], false), 5);
        // What they only read, one of them must not write under others.
        assert_eq!(s.next(&[All(9)], &[All(5)], false), 5);
        assert_eq!(s.next(&[], &[All(9)], true), 6);
    }

    /// Whatever two commands use, the later one comes after the other if one
    /// of both writes what the other needs, and none comes later than it has
    /// to.
    #[test]
    fn no_two_get_in_each_others_way() {
        let mut seed = 7u64;
        let mut any = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..200 {
            let mut s = Steps::default();
            let mut all: Vec<(u32, Vec<Use>, Vec<Use>)> = Vec::new();
            for _ in 0..60 {
                let mut some = |n: u64| -> Vec<Use> {
                    let one = |any: &mut dyn FnMut(u64) -> u64| match any(3) {
                        0 => Part(any(4), any(3)),
                        _ => All(any(8)),
                    };
                    (0..any(n)).map(|_| one(&mut any)).collect()
                };
                let (reads, writes) = (some(4), some(3));
                let step = s.next(&reads, &writes, false);
                let meet = |a: &Use, b: &Use| match (a, b) {
                    (All(a), All(b) | Part(b, _)) | (Part(a, _), All(b)) => a == b,
                    (Part(a, x), Part(b, y)) => a == b && x == y,
                    _ => unreachable!(),
                };
                let both = |a: &[Use], b: &[Use]| a.iter().any(|a| b.iter().any(|b| meet(a, b)));
                let after = all
                    .iter()
                    .filter(|(_, r, w)| both(w, &reads) || both(w, &writes) || both(r, &writes))
                    .map(|(s, ..)| *s)
                    .max();
                assert_eq!(step, after.unwrap_or(0) + 1);
                all.push((step, reads, writes));
            }
        }
    }
}
