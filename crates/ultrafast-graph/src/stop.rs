//! Work on a film may be told to stop: what it asks for would fill the
//! computer's memory.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static STOPPED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static HERE: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Work this thread does from here on also ends when `flag` is set: for a
/// program that draws several films at once and is done with one of them.
pub fn stop_here_by(flag: Option<Arc<AtomicBool>>) {
    HERE.with(|h| *h.borrow_mut() = flag);
}

/// Work on a film ends as soon as it can, with whatever error: who told it so
/// knows why. Until it may go on.
pub fn stop(so: bool) {
    STOPPED.store(so, Ordering::SeqCst);
}

/// Whether work on a film is to end. Asked by whatever makes a lot out of
/// little, again and again while it does.
pub fn stopped() -> bool {
    STOPPED.load(Ordering::Relaxed)
        || HERE.with(|h| h.borrow().as_ref().is_some_and(|f| f.load(Ordering::Relaxed)))
}
