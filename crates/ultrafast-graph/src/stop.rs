//! Work on a film may be told to stop: what it asks for would fill the
//! computer's memory.

use std::sync::atomic::{AtomicBool, Ordering};

static STOPPED: AtomicBool = AtomicBool::new(false);

/// Work on a film ends as soon as it can, with whatever error: who told it so
/// knows why. Until it may go on.
pub fn stop(so: bool) {
    STOPPED.store(so, Ordering::SeqCst);
}

/// Whether work on a film is to end. Asked by whatever makes a lot out of
/// little, again and again while it does.
pub fn stopped() -> bool {
    STOPPED.load(Ordering::Relaxed)
}
