//! Work that other threads help with for a moment.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// How many threads run at once on this computer.
static CORES: LazyLock<usize> = LazyLock::new(|| std::thread::available_parallelism().map_or(4, |n| n.get()));

/// How many threads help others now, all of them together.
static HELPERS: AtomicUsize = AtomicUsize::new(0);

/// Threads that may help one that works.
struct Helpers(usize);

impl Helpers {
    /// `most`, or as many as there are cores for, whoever else is helped.
    fn up_to(most: usize) -> Helpers {
        let others = HELPERS.fetch_add(most, Relaxed);
        let some = most.min(CORES.saturating_sub(others));
        HELPERS.fetch_sub(most - some, Relaxed);
        Helpers(some)
    }
}

impl Drop for Helpers {
    fn drop(&mut self) {
        HELPERS.fetch_sub(self.0, Relaxed);
    }
}

/// How many others are worth it at most.
pub fn most() -> usize {
    (*CORES).min(8) - 1
}

/// `f` of each of `n` things, in their order. This thread and up to `helpers` others
/// each do `part` of those that are left at a time. (Some take far longer than others.)
pub fn each<T: Send>(n: usize, part: usize, helpers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let helpers = Helpers::up_to(helpers.min(n.div_ceil(part).saturating_sub(1)));
    if helpers.0 == 0 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut made = Vec::new();
        loop {
            let from = next.fetch_add(part, Relaxed);
            if from >= n {
                return made;
            }
            let some: Vec<T> = (from..(from + part).min(n)).map(&f).collect();
            made.push((from, some));
        }
    };
    let mut made = std::thread::scope(|s| {
        let others: Vec<_> = (0..helpers.0).map(|_| s.spawn(work)).collect();
        let mut made = work();
        for o in others {
            made.extend(o.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
        made
    });
    made.sort_unstable_by_key(|(from, _)| *from);
    made.into_iter().flat_map(|(_, some)| some).collect()
}

/// [`each`] of the outlines of a frame: cut by this thread alone when there are few.
pub fn each_outline<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let helpers = if n < 48 { 0 } else { most() };
    each(n, (n / 128).max(4), helpers, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_is_done_once_and_told_in_order() {
        for (n, part, helpers) in [(0, 1, 3), (1, 4, 3), (5, 1, 0), (100, 7, 3), (1000, 1, 64)] {
            let done: Vec<_> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            let got = each(n, part, helpers, |k| {
                done[k].fetch_add(1, Relaxed);
                k * 2
            });
            assert_eq!(got, (0..n).map(|k| k * 2).collect::<Vec<_>>());
            assert!(done.iter().all(|d| d.load(Relaxed) == 1));
        }
        // What some of them help with may need help, too.
        let got = each(8, 1, 7, |k| each_outline(200, |i| i * k).iter().sum::<usize>());
        assert_eq!(got, (0..8).map(|k| 19900 * k).collect::<Vec<_>>());
        assert!(Helpers::up_to(1000).0 <= *CORES);
    }
}
