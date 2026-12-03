//! What a finished film was made of: its pieces, and the key of what each
//! shows. The next export of the film takes those that still hold out of the
//! film itself, and renders the others, so that a change costs what it
//! changes and there is no second copy of anything.
//!
//! It is written down in ultrafast's cache, by the film's place, and holds
//! for as long as the film is the file that was written.

use crate::resume::stamp;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long what is said of a film is kept after it was last written.
const DAYS: u64 = 60;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The film as it was written (see [`stamp`]).
    film: (u64, u64),
    /// Its frames, on the output's own clock.
    pub frames: Range<u64>,
    /// Its pieces and their keys, in order.
    pub pieces: Vec<(Range<u64>, String)>,
}

fn place(film: &Path) -> Option<PathBuf> {
    let full = match (film.parent().map(std::fs::canonicalize), film.file_name()) {
        (Some(Ok(dir)), Some(name)) => dir.join(name),
        _ => std::path::absolute(film).ok()?,
    };
    let name = blake3::hash(full.to_string_lossy().as_bytes()).to_hex();
    Some(crate::cache_dir("films")?.join(format!("{}.json", &name[..24])))
}

/// What is known of the film at `film`, as it is there now.
pub fn read(film: &Path) -> Option<Record> {
    let now = stamp(film)?;
    let r: Record = serde_json::from_slice(&std::fs::read(place(film)?).ok()?).ok()?;
    (r.film == now).then_some(r)
}

/// Writes down that `film` is made of `pieces`. (Where that can't be, the
/// next export renders it whole.)
pub fn write(film: &Path, frames: Range<u64>, pieces: Vec<(Range<u64>, String)>) {
    let (Some(place), Some(stamp)) = (place(film), stamp(film)) else {
        return;
    };
    let record = Record {
        film: stamp,
        frames,
        pieces,
    };
    let Some(dir) = place.parent() else { return };
    let _ = std::fs::create_dir_all(dir);
    forget_old(dir);
    let new = place.with_extension("json.new");
    if let Ok(text) = serde_json::to_vec(&record)
        && std::fs::write(&new, text).is_ok()
    {
        let _ = std::fs::rename(&new, &place);
    }
}

/// What is said of `film` no longer counts.
pub fn forget(film: &Path) {
    if let Some(place) = place(film) {
        let _ = std::fs::remove_file(place);
    }
}

fn forget_old(dir: &Path) {
    for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let age = f
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok());
        if age.is_some_and(|a| a > Duration::from_secs(DAYS * 86_400)) {
            let _ = std::fs::remove_file(f.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_film_is_known_for_as_long_as_it_is_the_same() {
        let dir = std::env::temp_dir().join(format!("ultrafast-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let film = dir.join("film.mp4");
        std::fs::write(&film, "a film").unwrap();
        let pieces = vec![(100..220, "a".to_string()), (220..400, "b".to_string())];
        write(&film, 100..400, pieces.clone());
        // (Nowhere to write it down: nothing is known, and that is all.)
        if crate::cache_dir("films").is_some_and(|d| d.is_dir()) {
            let r = read(&film).unwrap();
            assert_eq!((r.frames, r.pieces), (100..400, pieces));
        }
        // Another film by the same name.
        std::fs::write(&film, "another film").unwrap();
        assert_eq!(read(&film), None);
        forget(&film);
        assert_eq!(read(&film), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
