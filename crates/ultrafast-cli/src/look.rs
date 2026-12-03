//! `ultrafast look`: what there is to see of a film before it is rendered,
//! and what is wrong with it (see `ultrafast_live::look`).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use ultrafast_live::look::{Ask, Motion, album_of, look};

/// The time after a `--motion` at `i`, if there is one.
pub fn motion(args: &[String], i: usize) -> Option<Motion> {
    args.get(i + 1)?.parse().ok()
}

fn numbers(text: &str, what: &str) -> Result<Vec<f64>> {
    text.split(',')
        .map(|v| v.trim().parse().with_context(|| format!("{what}: bad number `{v}`")))
        .collect()
}

pub fn run(
    path: &Path,
    args: &[String],
    flag: &dyn Fn(&str) -> Option<String>,
    has: &dyn Fn(&str) -> bool,
) -> Result<()> {
    let doc = crate::load(path)?;
    let part = flag("--part").map(|v| numbers(&v, "--part")).transpose()?;
    let part = part
        .map(|v| <[f64; 4]>::try_from(v).map_err(|_| anyhow::anyhow!("--part takes X,Y,W,H")))
        .transpose()?;
    let ask = Ask {
        shots: flag("--shot").map_or(Vec::new(), |v| v.split(',').map(|s| s.trim().to_string()).collect()),
        at: flag("--at").map_or(Ok(Vec::new()), |v| numbers(&v, "--at"))?,
        motion: args
            .iter()
            .position(|a| a == "--motion")
            .map(|i| motion(args, i).unwrap_or_default()),
        changed: has("--changed"),
        count: flag("--count")
            .map(|v| v.parse())
            .transpose()
            .context("--count takes a number")?,
        size: crate::still_size(flag, &doc)?,
        part,
    };
    let mut r = crate::renderer(path)?;
    let seen = look(&mut r, &doc, &ask, album_of(path).as_deref()).map_err(anyhow::Error::msg)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    println!("{name}: {}", seen.said.join("\n"));
    let out = flag("--out").map_or_else(|| path.with_extension("look.png"), PathBuf::from);
    for (i, s) in seen.sheets.iter().enumerate() {
        let file = nth(&out, i);
        ultrafast_live::write_png(&file, s.w, s.h, &s.rgba()).map_err(anyhow::Error::msg)?;
        println!("{} ({}x{})", std::path::absolute(&file)?.display(), s.w, s.h);
    }
    Ok(())
}

/// The file of sheet `i`: `film.look.png`, `film.look-2.png`, ...
fn nth(out: &Path, i: usize) -> PathBuf {
    if i == 0 {
        return out.to_path_buf();
    }
    let stem = out.file_stem().unwrap_or_default().to_string_lossy();
    let ext = out.extension().unwrap_or_default().to_string_lossy();
    out.with_file_name(format!("{stem}-{}.{ext}", i + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheets_are_numbered_from_the_second() {
        let out = Path::new("/p/film.look.png");
        assert_eq!(nth(out, 0), out);
        assert_eq!(nth(out, 1), Path::new("/p/film.look-2.png"));
    }

    #[test]
    fn motion_takes_a_time_or_none() {
        let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(motion(&args("look f.json --motion"), 2).is_none());
        assert!(motion(&args("look f.json --motion --shot B16"), 2).is_none());
        assert_eq!(
            motion(&args("look f.json --motion 1.5,0.5"), 2).unwrap().span,
            Some(0.5)
        );
    }
}
