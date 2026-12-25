//! `ultrafast pack`: the packs on this computer. Adding one checks it and
//! copies its drawings; nothing in a pack is ever run.

use anyhow::{Context, Result, bail};
use serde_json::json;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use ultrafast_graph::Document;
use ultrafast_graph::pack::{self, InUse, MANIFEST, Manifest, PARTS, Pack, SHEETS, Store};
use ultrafast_live::unfinished::{self, Unfinished};
use ultrafast_ops::packs;
use ultrafast_render::Renderer;

/// The extension of a pack in one file (a zip).
const FILE: &str = "ufpack";
/// The most a pack may weigh, packed and not, and the most files it may have.
const PACKED_BYTES: u64 = 256 << 20;
const PLAIN_BYTES: u64 = 512 << 20;
const FILES: usize = 10_000;
/// The longest one may take to come from the web.
const DOWNLOAD: std::time::Duration = std::time::Duration::from_secs(900);
/// How well the pictures of parts are kept, of 100.
const PICTURE: u8 = 90;

pub struct Args<'a> {
    pub pos: &'a [String],
    pub flag: &'a dyn Fn(&str) -> Option<String>,
    pub has: &'a dyn Fn(&str) -> bool,
}

pub fn run(a: &Args) -> Result<()> {
    let _packs = InUse::begin();
    let arg = |k: usize, what: &str| -> Result<&String> { a.pos.get(k + 2).with_context(|| format!("missing {what}")) };
    let out = (a.flag)("--out").map(PathBuf::from);
    match a.pos.get(1).map(String::as_str) {
        None | Some("list") => list((a.has)("--json")),
        Some("add") => {
            let p = add(arg(0, "a folder, a file or an https address")?, (a.has)("--replace"))?;
            println!(
                "{} {}: {} parts -> {}",
                p.name(),
                p.manifest.version,
                p.names().len(),
                p.dir.display()
            );
            println!("in a document: \"packs\": {{\"{}\": \"{}\"}}", p.name(), p.reference());
            Ok(())
        }
        Some("remove") => remove(arg(0, "a pack (name@version)")?),
        Some("check") => check(Path::new(arg(0, "a pack's folder")?)),
        Some("build") => {
            let dir = Path::new(arg(0, "a pack's folder")?);
            let (path, p) = build_to(dir, out)?;
            println!("{} {} -> {}", p.name(), p.reference(), path.display());
            Ok(())
        }
        Some("sheet") => {
            let p = find(arg(0, "a pack (its folder, or name@version)")?)?;
            let to = out.unwrap_or_else(|| p.dir.join(SHEETS));
            for path in sheet(&p, &to, (a.flag)("--only").as_deref())? {
                println!("{}", path.display());
            }
            Ok(())
        }
        Some("use") => use_in(
            Path::new(arg(0, "<doc.json>")?),
            arg(1, "a pack (name or name@version)")?,
        ),
        Some("freeze") => freeze(Path::new(arg(0, "<doc.json>")?), out),
        Some(o) => bail!("`pack {o}`: pack takes list, add, remove, check, build, sheet, use or freeze"),
    }
}

fn list(as_json: bool) -> Result<()> {
    let store = Store::beside(Path::new("."));
    let all = packs::installed(&store);
    if as_json {
        println!("{}", serde_json::to_string_pretty(&all)?);
        return Ok(());
    }
    println!("illustrated  comes with ultrafast: `uf ops --pack illustrated` lists its ops");
    for p in all.as_array().into_iter().flatten() {
        let text = |k: &str| p[k].as_str().unwrap_or("").to_string();
        match p["error"].as_str() {
            Some(e) => println!("{} {}  can't be read: {e}", text("pack"), text("version")),
            None => println!(
                "{} {}  {} parts, \"{}\"  {}",
                text("pack"),
                text("version"),
                p["parts"],
                text("reference"),
                text("title")
            ),
        }
    }
    Ok(())
}

/// `name` or `name@version`.
fn named(spec: &str) -> (&str, Option<&str>) {
    match spec.split_once('@') {
        Some((n, v)) => (n, Some(v)),
        None => (spec, None),
    }
}

/// A pack by its folder, or by name among those on this computer.
fn find(spec: &str) -> Result<Arc<Pack>> {
    if Path::new(spec).join(MANIFEST).is_file() {
        return Ok(Arc::new(Pack::open(Path::new(spec)).map_err(anyhow::Error::msg)?));
    }
    let (name, version) = named(spec);
    Store::beside(Path::new("."))
        .find(name, version)
        .map_err(anyhow::Error::msg)
}

/// A folder beside `at`, taken away when dropped.
struct Scratch(PathBuf, #[allow(dead_code)] Unfinished);

impl Scratch {
    fn new(at: &Path) -> Result<Scratch> {
        std::fs::create_dir_all(at).with_context(|| at.display().to_string())?;
        for k in 0..1000 {
            let dir = at.join(format!(".adding-{}-{k}", std::process::id()));
            if !dir.exists() {
                let unfinished = Unfinished::of(&dir, |d| {
                    let _ = std::fs::remove_dir_all(d);
                });
                if std::fs::create_dir(&dir).is_ok() {
                    return Ok(Scratch(dir, unfinished));
                }
            }
        }
        bail!("{}: no room for a folder in it", at.display())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Copies what packs have, and nothing else, from a folder to another: plain
/// files, by name. A link where packs have files is refused; what else is
/// there is left out, and named.
fn copy_pack(from: &Path, to: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = Vec::new();
    let mut left: Vec<String> = Vec::new();
    for (under, dir) in [
        ("", from.to_path_buf()),
        ("parts/", from.join(PARTS)),
        ("sheets/", from.join(SHEETS)),
    ] {
        if !under.is_empty() {
            match std::fs::symlink_metadata(&dir) {
                Ok(m) if m.is_dir() => {}
                Ok(m) if m.is_symlink() => bail!("{}: `{under}` is a link: packs hold plain files", from.display()),
                _ => continue,
            }
        }
        for f in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let f = f?;
            let name = format!("{under}{}", f.file_name().to_string_lossy());
            let kind = f.file_type()?;
            let part = !under.is_empty() || packs::holds(&name);
            if kind.is_symlink() && part {
                bail!("{}: `{name}` is a link: packs hold plain files", from.display());
            }
            if kind.is_file() && packs::holds(&name) {
                names.push(name);
            } else if !(kind.is_dir() && under.is_empty() && [PARTS, SHEETS].contains(&name.as_str())) {
                left.push(name);
            }
        }
    }
    left.sort();
    let mut total = 0;
    for name in &names {
        total += std::fs::metadata(from.join(name))?.len();
    }
    fits(from, names.len(), total)?;
    for name in names {
        let (src, dst) = (from.join(&name), to.join(&name));
        if let Some(d) = dst.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::copy(&src, &dst).with_context(|| src.display().to_string())?;
    }
    Ok(left)
}

/// Refuses what is more than a pack may be: a pack that is built can be
/// added.
fn fits(from: &Path, files: usize, bytes: u64) -> Result<()> {
    if files > FILES {
        bail!("{}: {files} files, and a pack has at most {FILES}", from.display());
    }
    if bytes > PLAIN_BYTES {
        bail!(
            "{}: {} MiB, and a pack has at most {} MiB",
            from.display(),
            bytes.div_ceil(1 << 20),
            PLAIN_BYTES >> 20
        );
    }
    Ok(())
}

/// Refuses a packed file that is larger than a pack may be.
fn fits_packed(from: &str, bytes: u64) -> Result<()> {
    if bytes > PACKED_BYTES {
        bail!(
            "{from}: more than {} MiB, the most a packed pack may have",
            PACKED_BYTES >> 20
        );
    }
    Ok(())
}

/// Says what is not part of a pack, and was left where it is.
fn say_left(left: &[String]) {
    if !left.is_empty() {
        let shown: Vec<String> = left.iter().take(8).map(|n| pack::rules::line_of(n)).collect();
        let more = match left.len() - shown.len() {
            0 => String::new(),
            n => format!(" and {n} more"),
        };
        eprintln!("left out, as packs have no such files: {}{more}", shown.join(", "));
    }
}

/// The folder of a pack among what was unpacked: at its top, or in the one
/// folder there (as a code host packs a repository).
fn top_of(dir: &Path) -> Result<PathBuf> {
    if dir.join(MANIFEST).is_file() {
        return Ok(dir.to_path_buf());
    }
    let inner: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|f| f.path())
        .filter(|p| p.join(MANIFEST).is_file())
        .collect();
    match inner.as_slice() {
        [one] => Ok(one.clone()),
        _ => bail!("no {MANIFEST} in it: it is not a pack"),
    }
}

fn download(url: &str, to: &Path) -> Result<()> {
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .https_only(true)
            .timeout_global(Some(DOWNLOAD))
            .build(),
    );
    let mut resp = agent.get(url).call().with_context(|| format!("downloading {url}"))?;
    let mut body = resp.body_mut().with_config().limit(PACKED_BYTES + 1).reader();
    let mut f = std::fs::File::create(to)?;
    let n = std::io::copy(&mut body, &mut f).with_context(|| format!("downloading {url}"))?;
    fits_packed(url, n)
}

fn unpack(file: &Path, to: &Path) -> Result<()> {
    fits_packed(&file.display().to_string(), std::fs::metadata(file)?.len())?;
    let limits = ultrafast_service::config::Limits {
        archive_entries: FILES,
        archive_bytes: PLAIN_BYTES,
        archive_ratio: 100,
        ..Default::default()
    };
    ultrafast_service::archive::unpack(file, to, &limits).with_context(|| file.display().to_string())?;
    Ok(())
}

/// Adds a pack to this computer's. One that is there already is left as it
/// is; another of the same version takes its place only when asked.
pub fn add(from: &str, replace: bool) -> Result<Pack> {
    let home = pack::home().context("no data folder for packs: set ULTRAFAST_DATA")?;
    add_to(&home, from, replace)
}

fn add_to(home: &Path, from: &str, replace: bool) -> Result<Pack> {
    let scratch = Scratch::new(home)?;
    let came = scratch.0.join("came");
    let src = if from.contains("://") {
        if !from.starts_with("https://") {
            bail!("{from}: packs come from https addresses, files and folders");
        }
        let file = scratch.0.join("file");
        download(from, &file)?;
        unpack(&file, &came)?;
        top_of(&came)?
    } else if Path::new(from).is_dir() {
        PathBuf::from(from)
    } else {
        unpack(Path::new(from), &came)?;
        top_of(&came)?
    };
    if !src.join(MANIFEST).is_file() {
        bail!("{}: no {MANIFEST} in it: it is not a pack", src.display());
    }
    let new = scratch.0.join("pack");
    say_left(&copy_pack(&src, &new)?);
    let p = settle(&new)?;
    let name = p.name().to_string();
    if ultrafast_render::schema::vocabulary()
        .as_array()
        .into_iter()
        .flatten()
        .any(|o| o["op"] == name.as_str())
    {
        bail!("`{name}` is the name of an op: a pack needs another");
    }
    let at = home.join(&name).join(&p.manifest.version);
    if at.exists() {
        let there = Pack::open(&at).map_err(anyhow::Error::msg);
        if let Ok(there) = there
            && there.reference() == p.reference()
        {
            return Ok(there);
        }
        if !replace {
            bail!(
                "there is another `{name}` {} on this computer, which documents may use: give this one a new version \
                 (or --replace that one)",
                p.manifest.version
            );
        }
        std::fs::rename(&at, scratch.0.join("old")).with_context(|| at.display().to_string())?;
    }
    if let Some(d) = at.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::rename(&new, &at).with_context(|| at.display().to_string())?;
    Pack::open(&at).map_err(anyhow::Error::msg)
}

/// The pack in `dir`, checked, and built if it was not.
fn settle(dir: &Path) -> Result<Pack> {
    let mut p = Pack::open(dir).map_err(anyhow::Error::msg)?;
    if !p.is_built() {
        build(dir)?;
        p = Pack::open(dir).map_err(anyhow::Error::msg)?;
    }
    let issues = packs::check(&p);
    let errors: Vec<String> = issues
        .iter()
        .filter(|i| i.severity == "error")
        .map(|i| format!("  {}: {}", i.node, i.message))
        .collect();
    if !errors.is_empty() {
        let more = errors.len().saturating_sub(12);
        let mut all: Vec<String> = errors.into_iter().take(12).collect();
        if more > 0 {
            all.push(format!("  and {more} more"));
        }
        bail!(
            "pack `{}` {} can't be used:\n{}",
            p.name(),
            p.manifest.version,
            all.join("\n")
        );
    }
    Ok(p)
}

/// Writes a pack's list of parts and its files' fingerprints.
fn build(dir: &Path) -> Result<()> {
    let path = dir.join(MANIFEST);
    let mut m: Manifest = serde_json::from_slice(&std::fs::read(&path)?).with_context(|| path.display().to_string())?;
    m.parts.clear();
    m.was.clear();
    m.files.clear();
    std::fs::write(&path, serde_json::to_string_pretty(&m)?)?;
    let p = Pack::open(dir).map_err(anyhow::Error::msg)?;
    for name in p.files() {
        let part = p.part(&name).map_err(anyhow::Error::msg)?;
        if !part.about.hidden {
            m.parts.insert(name.clone(), part.entry());
        }
        let file = format!("{PARTS}/{name}.json");
        m.files
            .insert(file.clone(), pack::sha256(&std::fs::read(dir.join(&file))?));
    }
    m.was = p.once_called();
    for f in std::fs::read_dir(dir)? {
        let name = f?.file_name().to_string_lossy().into_owned();
        if name != MANIFEST && packs::holds(&name) {
            m.files
                .insert(name.clone(), pack::sha256(&std::fs::read(dir.join(&name))?));
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&m)?)?;
    Ok(())
}

/// Builds the pack drawn in `dir` into one file (or, to a name with no
/// extension, a folder), leaving the drawing as it is.
fn build_to(dir: &Path, out: Option<PathBuf>) -> Result<(PathBuf, Pack)> {
    let drawn = Pack::open(dir).map_err(anyhow::Error::msg)?;
    let out = out.unwrap_or_else(|| PathBuf::from(format!("{}-{}.{FILE}", drawn.name(), drawn.manifest.version)));
    let beside = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let scratch = Scratch::new(beside)?;
    let new = scratch.0.join("pack");
    say_left(&copy_pack(dir, &new)?);
    build(&new)?;
    let p = settle(&new)?;
    if out.extension().is_none() {
        if out.exists() {
            bail!("{} is there already", out.display());
        }
        std::fs::rename(&new, &out).with_context(|| out.display().to_string())?;
        return Ok((out.clone(), Pack::open(&out).map_err(anyhow::Error::msg)?));
    }
    let file = scratch.0.join("file");
    zip_pack(&new, &file)?;
    fits_packed(&out.display().to_string(), std::fs::metadata(&file)?.len())?;
    std::fs::rename(&file, &out).with_context(|| out.display().to_string())?;
    Ok((out, p))
}

/// The files of a pack's folder as a zip: the same bytes for the same pack.
fn zip_pack(dir: &Path, to: &Path) -> Result<()> {
    let mut names = Vec::new();
    for under in ["", "parts/", "sheets/"] {
        for f in std::fs::read_dir(dir.join(under)).into_iter().flatten().flatten() {
            let name = format!("{under}{}", f.file_name().to_string_lossy());
            if packs::holds(&name) {
                names.push(name);
            }
        }
    }
    names.sort();
    let mut z = zip::ZipWriter::new(std::fs::File::create(to)?);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .compression_level(Some(9))
        .last_modified_time(zip::DateTime::default())
        .unix_permissions(0o644);
    for name in names {
        z.start_file(name.as_str(), options)?;
        let mut bytes = Vec::new();
        std::fs::File::open(dir.join(&name))?.read_to_end(&mut bytes)?;
        z.write_all(&bytes)?;
    }
    z.finish()?;
    Ok(())
}

fn remove(spec: &str) -> Result<()> {
    let home = pack::home().context("no data folder for packs: set ULTRAFAST_DATA")?;
    let (name, Some(version)) = named(spec) else {
        bail!("which version: {spec}@1.0.0 (`uf pack list` shows them)");
    };
    if !pack::is_name(name) || !pack::is_version(version) {
        bail!("`{spec}` is no pack: name@version");
    }
    let at = home.join(name).join(version);
    if !at.join(MANIFEST).is_file() {
        bail!("pack `{name}` {version} is not in {}", home.display());
    }
    std::fs::remove_dir_all(&at).with_context(|| at.display().to_string())?;
    let _ = std::fs::remove_dir(home.join(name));
    println!("{name} {version} is gone: documents that use it say so when they are checked");
    Ok(())
}

fn check(dir: &Path) -> Result<()> {
    let issues: Vec<_> = match Pack::open(dir).map(Arc::new) {
        Ok(p) => {
            let mut found: Vec<_> = packs::check(&p)
                .into_iter()
                .map(|i| json!({ "part": i.node, "severity": i.severity, "message": i.message }))
                .collect();
            let bad = |found: &[serde_json::Value], name: &str| {
                found.iter().any(|i| i["part"] == name && i["severity"] == "error")
            };
            for name in &p.names() {
                // (What it comes to when it is laid out, without drawing it.)
                let why = match bad(&found, name) {
                    true => None,
                    false => laid_out(&p, name).err(),
                };
                found.extend(why.map(|e| json!({ "part": name, "severity": "error", "message": e.to_string() })));
            }
            found
        }
        Err(e) => vec![json!({ "part": "", "severity": "error", "message": e })],
    };
    let ok = issues.iter().all(|i| i["severity"] != "error");
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({ "ok": ok, "issues": issues }))?
    );
    if !ok {
        crate::leave(1);
    }
    Ok(())
}

/// Names a pack in a document (the newest version, unless it says one).
fn use_in(path: &Path, spec: &str) -> Result<()> {
    let (name, version) = named(spec);
    let dir = path.parent().unwrap_or(Path::new("."));
    let store = Store::beside(dir);
    let p = store.find(name, version).map_err(anyhow::Error::msg)?;
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut doc = Document::from_json(&text)?;
    let before = doc.packs.insert(name.to_string(), p.reference());
    unfinished::replace(path, doc.to_json())?;
    match before {
        Some(b) if b != p.reference() => println!("{}: {name} {} (was {b})", path.display(), p.reference()),
        _ => println!("{}: {name} {}", path.display(), p.reference()),
    }
    Ok(())
}

/// Copies the parts a document uses into it.
fn freeze(path: &Path, out: Option<PathBuf>) -> Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut doc = Document::from_json(&text)?;
    doc.load_packs(Arc::new(Store::beside(dir)));
    let n = doc.freeze().map_err(anyhow::Error::msg)?;
    let out = out.unwrap_or_else(|| path.to_path_buf());
    unfinished::replace(&out, doc.to_json())?;
    println!("{n} parts are {}'s own now: it needs no pack", out.display());
    Ok(())
}

// Pictures of parts: pages of cells, each a part with its name under it.
const PAGE: usize = 1600;
const HIGHEST: usize = 1600;
const GAP: usize = 16;
const LABEL: usize = 32;
const HEAD: usize = 56;
/// A cell's rounded corners.
const CORNER: f64 = 10.0;
/// The frame a whole scene draws.
const FRAME: [f64; 2] = [1920.0, 1080.0];

/// How the parts of a group are laid out: cells of one size, in rows.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cells {
    columns: usize,
    size: [usize; 2],
}

impl Cells {
    /// Those that suit drawings as wide for their height as these.
    fn of(shapes: &mut [f64]) -> Cells {
        shapes.sort_by(f64::total_cmp);
        let (columns, high) = match shapes.get(shapes.len() / 2) {
            Some(s) if *s > 1.6 => (4, 9.0 / 16.0),
            Some(s) if *s < 0.7 => (8, 1.35),
            _ => (5, 0.74),
        };
        let w = (PAGE - GAP * (columns + 1)) / columns;
        Cells {
            columns,
            size: [w, (w as f64 * high) as usize],
        }
    }

    /// How many rows a page has.
    fn rows(&self) -> usize {
        (HIGHEST - HEAD - GAP) / (self.size[1] + LABEL)
    }
}

/// What a part draws: left, top, right, bottom.
fn bounds(part: &pack::Part) -> [f64; 4] {
    part.about.bounds.unwrap_or([0.0, 0.0, FRAME[0], FRAME[1]])
}

/// Whether a part draws a whole frame: a sky, a place.
fn is_scene(part: &pack::Part) -> bool {
    let [l, t, r, b] = bounds(part);
    l <= 0.0 && t <= 0.0 && r >= FRAME[0] && b >= FRAME[1] && r - l < 1.5 * FRAME[0]
}

type Parts = Vec<(String, Arc<pack::Part>)>;

/// Draws pictures of a pack's parts (or of those named in `only`): pages for
/// each group. Each picture is drawn by itself, so a large pack takes no
/// more of the graphics card than a small one.
fn sheet(p: &Arc<Pack>, to: &Path, only: Option<&str>) -> Result<Vec<PathBuf>> {
    let only: Option<Vec<&str>> = only.map(|o| o.split(',').map(str::trim).collect());
    // (Groups of one name, but for their punctuation, share their pages.)
    let mut pages: Vec<(String, Vec<(String, Parts)>)> = Vec::new();
    for (name, entry) in packs::entries(p) {
        if only.as_ref().is_some_and(|o| !o.contains(&name.as_str())) {
            continue;
        }
        let part = p.part(&name).map_err(anyhow::Error::msg)?;
        let file = match only {
            Some(_) => String::new(),
            None => pack::sheet_name(&entry.group, 1),
        };
        let k = match pages.iter().position(|(f, _)| *f == file) {
            Some(k) => k,
            None => {
                pages.push((file, Vec::new()));
                pages.len() - 1
            }
        };
        match pages[k].1.iter_mut().find(|(g, _)| *g == entry.group) {
            Some((_, parts)) => parts.push((name, part)),
            None => pages[k].1.push((entry.group, vec![(name, part)])),
        }
    }
    if pages.is_empty() {
        bail!("no parts to draw");
    }
    std::fs::create_dir_all(to).with_context(|| to.display().to_string())?;
    if only.is_none() {
        // (Pages of an earlier drawing.)
        for old in std::fs::read_dir(to)?.flatten() {
            let name = old.file_name().to_string_lossy().into_owned();
            if name.starts_with("sheet-") && [".png", ".jpg"].iter().any(|e| name.ends_with(e)) {
                let _ = std::fs::remove_file(old.path());
            }
        }
    }
    ultrafast_render::kernels::leave_threads();
    let mut r = Renderer::new_on_demand(ultrafast_gpu::Device::new()?)?;
    let mut out = Vec::new();
    for (_, groups) in &pages {
        for (k, page) in paged(groups).iter().enumerate() {
            let name = match only {
                Some(_) => format!("only-{}.png", k + 1),
                None => pack::sheet_name(&groups[0].0, k + 1),
            };
            let path = to.join(name);
            let (h, px) = draw(&mut r, p, page)?;
            match only {
                Some(_) => crate::write_png(&path, PAGE as u32, h as u32, &px)?,
                None => write_jpeg(&path, PAGE as u32, h as u32, &px)?,
            }
            out.push(path);
        }
    }
    Ok(out)
}

/// Writes a page of a pack's pictures, which weigh more than its drawings do
/// when nothing of them may be lost.
fn write_jpeg(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let _writing = Unfinished::file(path);
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, PICTURE)
        .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .with_context(|| path.display().to_string())?;
    file.flush()?;
    Ok(())
}

/// A page: groups, each under its name.
type Page<'a> = Vec<(Option<&'a str>, Cells, &'a [(String, Arc<pack::Part>)])>;

/// The pages that groups fill.
fn paged(groups: &[(String, Parts)]) -> Vec<Page<'_>> {
    let mut pages: Vec<Page> = vec![Vec::new()];
    let mut left = HIGHEST - GAP;
    for (group, parts) in groups {
        let mut shapes: Vec<f64> = parts
            .iter()
            .map(|(_, part)| {
                let [l, t, r, b] = bounds(part);
                (r - l) / (b - t).max(1.0)
            })
            .collect();
        let cells = Cells::of(&mut shapes);
        let row = cells.size[1] + LABEL;
        let mut head = Some(group.as_str()).filter(|g| !g.is_empty());
        let mut rest = parts.as_slice();
        while !rest.is_empty() {
            let mut rows = left.saturating_sub(HEAD) / row;
            if rows == 0 {
                pages.push(Vec::new());
                left = HIGHEST - GAP;
                rows = cells.rows();
            }
            let (here, more) = rest.split_at(rest.len().min(rows * cells.columns));
            pages.last_mut().unwrap().push((head.take(), cells, here));
            left = left.saturating_sub(HEAD + row * here.len().div_ceil(cells.columns));
            rest = more;
        }
    }
    pages
}

/// Draws a page: its height, and its pixels.
fn draw(r: &mut Renderer, p: &Arc<Pack>, page: &Page) -> Result<(usize, Vec<u8>)> {
    let mut words = Vec::new();
    let mut cells = Vec::new();
    let mut y = GAP;
    for (head, c, parts) in page {
        if let Some(h) = head {
            words.push((h.to_string(), 30, 700, GAP, y + 6));
            y += HEAD;
        }
        for row in parts.chunks(c.columns) {
            for (i, (name, part)) in row.iter().enumerate() {
                let x = GAP + i * (c.size[0] + GAP);
                // (Long names fit their cell.)
                let size = (c.size[0] as f64 / (0.6 * name.len() as f64)).min(20.0) as u32;
                words.push((name.clone(), size, 600, x + 3, y + c.size[1] + 4));
                cells.push((x, y, c.size, name, part));
            }
            y += c.size[1] + LABEL;
        }
    }
    let height = y + GAP / 2;
    r.set_output_size(None);
    let (mut px, _) = r.render_opaque_rgba8(&words_document(&words, height)?, 0.0)?;
    for (x, y, size, name, part) in cells {
        let doc = cell_document(p, name, part, size).with_context(|| format!("part `{name}`"))?;
        // Drawn twice as large, for clean edges.
        r.set_output_size(Some((2 * size[0] as u32, 2 * size[1] as u32)));
        let (cell, _) = r.render_opaque_rgba8(&doc, 0.0)?;
        for d in r.diagnostics() {
            eprintln!("warning: {name}: {}: {}", d.node, d.message);
        }
        paste(&mut px, [x, y], size, &cell);
    }
    Ok((height, px))
}

/// The names on a page, on its paper: text, size, weight and place.
fn words_document(words: &[(String, u32, u32, usize, usize)], height: usize) -> Result<Document> {
    let mut nodes = serde_json::Map::new();
    nodes.insert(
        "paper".into(),
        json!({ "op": "solid", "params": { "color": "#f7f4ee" } }),
    );
    let mut layers = vec!["paper".to_string()];
    for (k, (text, size, weight, x, y)) in words.iter().enumerate() {
        nodes.insert(
            format!("w{k}"),
            json!({ "op": "text", "params": { "text": text, "font": "ultrafast:sans", "size": size, "weight": weight,
                "markup": false, "color": "#2a2622", "position": [x, y] } }),
        );
        layers.push(format!("w{k}"));
    }
    nodes.insert("page".into(), json!({ "op": "over", "inputs": layers }));
    let format = json!({ "width": PAGE, "height": height, "fps": 30, "duration": 1 });
    let doc = json!({ "version": 1, "format": format, "nodes": nodes, "output": "page" });
    Ok(Document::from_json(&doc.to_string())?)
}

/// How large a part is drawn in a cell of a page: as large as all of it fits.
/// Of a rope, which would be a line there, and of ground wider than two films
/// and a half, the middle is shown, up to three times as large.
fn fitted([l, t, r, b]: [f64; 4], cell: [f64; 2]) -> f64 {
    let wide = (cell[0] - 20.0) / (r - l).max(0.01);
    let high = (cell[1] - 20.0) / (b - t).max(0.01);
    let all = wide.min(high).min(8.0);
    if wide >= 0.4 * high {
        return all;
    }
    let strip = (0.7 * high).min(3.0 * wide).max(all);
    match r - l > 2.5 * FRAME[0] {
        true => strip,
        // (A pen or a train is known by its whole, if it is this high.)
        false => strip.min(14.0 / (b - t).max(0.01)).max(all),
    }
}

/// One part, as its picture shows it.
fn cell_document(p: &Arc<Pack>, name: &str, part: &pack::Part, size: [usize; 2]) -> Result<Document> {
    let m = &p.manifest;
    let pic = &part.about.picture;
    let scene = is_scene(part);
    let format = match scene {
        true => FRAME,
        false => size.map(|n| n as f64),
    };
    let color = pic.background.as_ref().or(m.background.as_ref());
    let color = color.map(String::as_str).unwrap_or("#e8e2d6");
    let mut nodes = serde_json::Map::new();
    nodes.insert("paper".into(), json!({ "op": "solid", "params": { "color": color } }));
    nodes.insert(
        "part".into(),
        json!({ "op": format!("{}:{name}", p.name()), "params": pic.params, "timing": { "offset": -pic.at } }),
    );
    let mut components = serde_json::Map::new();
    let mut shown = "part";
    if let Some(stage) = &m.stage {
        components.insert("stage".into(), serde_json::to_value(stage)?);
        nodes.insert("stage".into(), json!({ "op": "stage", "inputs": { "part": shown } }));
        shown = "stage";
    }
    if !scene {
        let [l, t, r, b] = bounds(part);
        let fit = fitted(bounds(part), format);
        nodes.insert(
            "placed".into(),
            json!({ "op": "transform", "inputs": { "source": shown }, "params": {
                "anchor": [(l + r) / 2.0, (t + b) / 2.0], "position": [format[0] / 2.0, format[1] / 2.0], "scale": fit } }),
        );
        shown = "placed";
    }
    nodes.insert("cell".into(), json!({ "op": "over", "inputs": ["paper", shown] }));
    components.insert("cell".into(), json!({ "nodes": nodes, "output": "cell" }));
    let doc = json!({
        "version": 1,
        "format": { "width": format[0] as u32, "height": format[1] as u32, "fps": 30, "duration": 1 },
        "packs": { p.name(): m.version },
        "components": components,
        "nodes": { "cell": { "op": "cell" } },
        "output": "cell",
    });
    let mut doc = Document::from_json(&doc.to_string())?;
    // The very pack that is drawn, wherever it is, held to what any film
    // that uses it is.
    doc.load_packs(Arc::new(Store::only(p.clone())));
    if let Some(t) = doc.pack_troubles().iter().find(|t| t.error) {
        bail!("{}", t.message);
    }
    doc.borrow_all();
    Ok(doc)
}

/// How many nodes a part comes to when it is laid out by itself.
fn laid_out(p: &Arc<Pack>, name: &str) -> Result<usize> {
    let part = p.part(name).map_err(anyhow::Error::msg)?;
    let doc = cell_document(p, name, &part, [640, 480])?;
    Ok(ultrafast_render::laid_out_nodes(&doc, Path::new("."))?)
}

/// Puts a cell, drawn twice as large, on a page, its corners rounded.
fn paste(page: &mut [u8], at: [usize; 2], size: [usize; 2], cell: &[u8]) {
    let [w, h] = size;
    for y in 0..h {
        for x in 0..w {
            let out = 4 * ((at[1] + y) * PAGE + at[0] + x);
            let Some(to) = page.get_mut(out..out + 3) else { continue };
            let inside = rounded([x as f64 + 0.5, y as f64 + 0.5], [w as f64, h as f64]);
            for (c, v) in to.iter_mut().enumerate() {
                let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|(i, k)| {
                        cell.get(4 * ((2 * y + k) * 2 * w + 2 * x + i) + c)
                            .copied()
                            .unwrap_or(0) as u32
                    })
                    .sum();
                let new = sum as f64 / 4.0;
                *v = (*v as f64 + (new - *v as f64) * inside).round() as u8;
            }
        }
    }
}

/// How much of a pixel is inside a box with rounded corners.
fn rounded(p: [f64; 2], size: [f64; 2]) -> f64 {
    let corner = |k: usize| (CORNER - p[k]).max(p[k] - (size[k] - CORNER)).max(0.0);
    (CORNER + 0.5 - corner(0).hypot(corner(1))).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultrafast_graph::pack::Part;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("ultrafast-packcli-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }

        /// A pack being drawn, of one part in `color`.
        fn drawn(&self, at: &str, version: &str, color: &str) -> PathBuf {
            let d = self.0.join(at);
            std::fs::create_dir_all(d.join(PARTS)).unwrap();
            std::fs::write(
                d.join(MANIFEST),
                format!(
                    r#"{{"pack": 1, "name": "toys", "version": "{version}", "title": "Toys", "about": "x", "license": "CC0-1.0"}}"#
                ),
            )
            .unwrap();
            std::fs::write(
                d.join(PARTS).join("ball.json"),
                format!(
                    r##"{{"about": "a ball", "was": ["orb"], "bounds": [-10, -20, 10, 0],
                    "nodes": {{"x": {{"op": "solid", "params": {{"color": "{color}"}}}}}}, "output": "x"}}"##
                ),
            )
            .unwrap();
            d
        }

        fn zip(&self, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
            let path = self.0.join(name);
            let mut z = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
            for (n, data) in entries {
                z.start_file(*n, zip::write::SimpleFileOptions::default()).unwrap();
                z.write_all(data).unwrap();
            }
            z.finish().unwrap();
            path
        }

        /// Everything in a folder, by path.
        fn files(&self, at: &str) -> Vec<String> {
            fn walk(d: &Path, root: &Path, out: &mut Vec<String>) {
                for f in std::fs::read_dir(d).into_iter().flatten().flatten() {
                    match f.path().is_dir() {
                        true => walk(&f.path(), root, out),
                        false => out.push(f.path().strip_prefix(root).unwrap().to_string_lossy().into_owned()),
                    }
                }
            }
            let mut out = Vec::new();
            walk(&self.0.join(at), &self.0.join(at), &mut out);
            out.sort();
            out
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_pack_is_built_added_and_kept_as_it_was() {
        let d = Dir::new("add");
        let home = d.0.join("home");
        let src = d.drawn("src", "1.0.0", "#ff0000");
        // What packs don't have stays where it was.
        std::fs::write(src.join("draw.py"), "print()").unwrap();
        std::fs::write(src.join("LICENSE"), "free").unwrap();
        let (file, built) = build_to(&src, Some(d.0.join("toys.ufpack"))).unwrap();
        assert!(built.is_built());
        let (again, _) = build_to(&src, Some(d.0.join("again.ufpack"))).unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), std::fs::read(&again).unwrap());
        assert!(!Pack::open(&src).unwrap().is_built(), "the drawing is as it was");
        let p = add_to(&home, &file.to_string_lossy(), false).unwrap();
        assert_eq!(p.reference(), built.reference());
        // It knows its parts by what they were called before.
        assert_eq!(p.renamed("orb").as_deref(), Some("ball"));
        assert_eq!(p.part("orb").unwrap(), p.part("ball").unwrap());
        assert_eq!(
            d.files("home"),
            [
                "toys/1.0.0/LICENSE",
                "toys/1.0.0/pack.json",
                "toys/1.0.0/parts/ball.json"
            ]
        );
        // From its folder it is the same pack, and adding it again changes nothing.
        let q = add_to(&home, &src.to_string_lossy(), false).unwrap();
        assert_eq!(q.reference(), p.reference());
        // Another of the same version is not taken for it.
        d.drawn("src", "1.0.0", "#00ff00");
        let e = add_to(&home, &src.to_string_lossy(), false).unwrap_err().to_string();
        assert!(e.contains("there is another `toys` 1.0.0"), "{e}");
        assert_eq!(Pack::open(&home.join("toys/1.0.0")).unwrap().reference(), p.reference());
        let q = add_to(&home, &src.to_string_lossy(), true).unwrap();
        assert_ne!(q.reference(), p.reference());
        // A new version goes beside it.
        d.drawn("src", "1.1.0", "#00ff00");
        add_to(&home, &src.to_string_lossy(), false).unwrap();
        let store = Store::new(vec![home.clone()]);
        assert_eq!(store.versions("toys"), ["1.1.0", "1.0.0"]);
        assert!(d.files("home").iter().all(|f| !f.contains(".adding")));
        // A repository as a code host packs it: in one folder, with more in it.
        let part = std::fs::read(src.join("parts/ball.json")).unwrap();
        let manifest = std::fs::read(src.join(MANIFEST)).unwrap();
        let hosted = d.zip(
            "hosted.zip",
            &[
                ("toys-main/pack.json", &manifest),
                ("toys-main/parts/ball.json", &part),
                ("toys-main/.github/workflows/run.yml", b"steps"),
                ("toys-main/setup.py", b"import os"),
            ],
        );
        let home2 = d.0.join("home2");
        add_to(&home2, &hosted.to_string_lossy(), false).unwrap();
        assert_eq!(d.files("home2"), ["toys/1.1.0/pack.json", "toys/1.1.0/parts/ball.json"]);
    }

    #[test]
    fn a_pack_that_is_built_is_not_too_large_to_be_added() {
        let at = Path::new("toys");
        assert!(fits(at, FILES, PLAIN_BYTES).is_ok() && fits_packed("toys.ufpack", PACKED_BYTES).is_ok());
        let e = fits(at, FILES + 1, 0).unwrap_err().to_string();
        assert_eq!(e, "toys: 10001 files, and a pack has at most 10000");
        let e = fits(at, 1, PLAIN_BYTES + 1).unwrap_err().to_string();
        assert_eq!(e, "toys: 513 MiB, and a pack has at most 512 MiB");
        let e = fits_packed("toys.ufpack", PACKED_BYTES + 1).unwrap_err().to_string();
        assert!(e.contains("more than 256 MiB"), "{e}");
        // Thousands of parts go through a file and back.
        let d = Dir::new("many");
        let part = br#"{"about": "a dot", "nodes": {"x": {"op": "solid"}}, "output": "x"}"#;
        let manifest = br#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#;
        let names: Vec<String> = (0..4100).map(|k| format!("parts/dot{k}.json")).collect();
        let mut entries: Vec<(&str, &[u8])> = vec![("pack.json", manifest)];
        entries.extend(names.iter().map(|n| (n.as_str(), &part[..])));
        let file = d.zip("many.zip", &entries);
        unpack(&file, &d.0.join("many")).unwrap();
        assert_eq!(d.files("many").len(), 4101);
    }

    #[test]
    fn pictures_fit_what_they_show() {
        let part = |b: [f64; 4]| {
            let text =
                format!(r#"{{"about": "x", "bounds": {b:?}, "nodes": {{"x": {{"op": "solid"}}}}, "output": "x"}}"#);
            Arc::new(Part::parse(&text).unwrap())
        };
        let group = |name: &str, n: usize, b: [f64; 4]| -> (String, Parts) {
            (name.into(), (0..n).map(|k| (format!("{name}{k}"), part(b))).collect())
        };
        // People stand eight to a row, places four, and the rest five.
        assert_eq!(Cells::of(&mut [0.4, 0.5, 3.0]).columns, 8);
        assert_eq!(Cells::of(&mut [1.0, 1.2, 0.2]).columns, 5);
        assert_eq!(Cells::of(&mut [1.78]).columns, 4);
        for columns in [4, 5, 8] {
            let mut shapes = [[0.4, 1.0, 1.8][[8, 5, 4].iter().position(|c| *c == columns).unwrap()]];
            let c = Cells::of(&mut shapes);
            assert!(
                c.columns == columns && GAP + columns * (c.size[0] + GAP) <= PAGE,
                "{c:?}"
            );
        }
        assert!(is_scene(&part([0.0, 0.0, 1920.0, 1080.0])));
        assert!(!is_scene(&part([-2600.0, -40.0, 2600.0, 700.0])));
        // All of a pen, a train and a hill; of a rope and a ground, the middle.
        let drawn = |b: [f64; 4]| {
            let k = fitted(b, [300.0, 222.0]);
            ((b[2] - b[0]) * k, (b[3] - b[1]) * k)
        };
        for whole in [
            [0.0, 0.0, 29.0, 2.0],
            [-2100.0, -1090.0, 2100.0, 0.0],
            [-100.0, -90.0, 100.0, 0.0],
        ] {
            let (w, h) = drawn(whole);
            assert!(w < 280.1 && h < 202.1 && h > 14.0, "{whole:?}: {w} x {h}");
        }
        assert_eq!(drawn([0.0, -6.0, 360.0, 0.0]), (840.0, 14.0));
        let (w, h) = drawn([-2600.0, -40.0, 2600.0, 700.0]);
        assert!((w - 840.0).abs() < 0.1 && h > 100.0, "{w} x {h}");
        // Pages are no higher than they may be, and hold every part once.
        let groups = [
            group("a", 70, [0.0, 0.0, 10.0, 10.0]),
            group("b", 3, [0.0, 0.0, 10.0, 30.0]),
        ];
        let pages = paged(&groups);
        let mut seen = Vec::new();
        for page in &pages {
            let mut high = GAP;
            for (head, c, parts) in page {
                high += if head.is_some() { HEAD } else { 0 };
                high += parts.len().div_ceil(c.columns) * (c.size[1] + LABEL);
                seen.extend(parts.iter().map(|(n, _)| n.clone()));
            }
            assert!(high <= HIGHEST, "{high}");
        }
        assert_eq!(seen.len(), 73);
        assert!(pages.len() > 1 && seen.windows(2).all(|w| w[0] != w[1]));
        // The documents that draw them are whole.
        let d = Dir::new("cells");
        let p = Arc::new(Pack::open(&d.drawn("src", "1.0.0", "#ff0000")).unwrap());
        for part in [p.part("ball").unwrap(), part([0.0, 0.0, 1920.0, 1080.0])] {
            let doc = cell_document(&p, "ball", &part, [300, 222]).unwrap();
            // (Its words are none of the film's own.)
            assert_eq!(doc.own_words(), Some(Vec::new()));
            let size = if is_scene(&part) { (1920, 1080) } else { (300, 222) };
            assert_eq!((doc.format.width, doc.format.height), size);
            assert!(doc.components.contains_key("toys:ball"));
            assert!(doc.flatten().unwrap().missing.is_empty());
        }
        let words = [("a name".to_string(), 20, 600, 16, 30)];
        assert_eq!(words_document(&words, 400).unwrap().format.height, 400);
        // A cell's middle is shown whole, its corners round.
        assert_eq!(rounded([50.0, 50.0], [100.0, 100.0]), 1.0);
        assert_eq!(rounded([0.5, 50.0], [100.0, 100.0]), 1.0);
        assert_eq!(rounded([0.5, 0.5], [100.0, 100.0]), 0.0);
        let mut page = vec![200u8; 4 * PAGE * 40];
        let cell = vec![100u8; 4 * 80 * 60];
        paste(&mut page, [100, 5], [40, 30], &cell);
        let at = |x: usize, y: usize| page[4 * (y * PAGE + x)];
        assert_eq!((at(120, 20), at(99, 20), at(140, 20), at(100, 5)), (100, 200, 200, 200));
    }

    /// Packs that try to do harm: each is refused, and nothing is left behind.
    #[test]
    fn harmful_packs_are_refused_and_leave_nothing() {
        let d = Dir::new("harm");
        let home = d.0.join("home");
        std::fs::create_dir_all(&home).unwrap();
        let manifest = br#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#;
        let part = br#"{"about": "x", "nodes": {"x": {"op": "solid"}}, "output": "x"}"#;
        let refused = |name: &str, from: &Path, why: &str| {
            let e = format!("{:#}", add_to(&home, &from.to_string_lossy(), false).unwrap_err());
            assert!(e.contains(why), "{name}: {e}");
            assert_eq!(d.files("home"), Vec::<String>::new(), "{name}");
            assert!(!d.0.join("escaped.json").exists(), "{name}");
        };
        // Out of its folder, by name.
        let up = d.zip("up.zip", &[("pack.json", manifest), ("../../escaped.json", part)]);
        refused("a path upward", &up, "unsafe name");
        // (A path from the root is unpacked under the folder, where nothing
        // takes it.)
        let outside = d.0.join("escaped.json");
        let root = d.zip(
            "root.zip",
            &[("pack.json", manifest), (&outside.to_string_lossy(), part)],
        );
        refused("a path from the root", &root, "no parts");
        // Through a link.
        let path = d.0.join("link.zip");
        let mut z = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        z.start_file("pack.json", o).unwrap();
        z.write_all(manifest).unwrap();
        z.add_symlink("parts", "/home", o).unwrap();
        z.finish().unwrap();
        refused("a link", &path, "is a link");
        // Tiny packed, huge not.
        let bomb = d.zip(
            "bomb.zip",
            &[("pack.json", manifest), ("parts/a.json", &vec![b' '; 64 << 20])],
        );
        refused("a bomb", &bomb, "compression ratio");
        // A name or a version that is a path.
        for (name, version) in [
            ("../../evil", "1.0.0"),
            ("toys", "../../../evil"),
            ("TOYS", "1.0.0"),
            ("shader", "1.0.0"),
        ] {
            let m = format!(r#"{{"pack": 1, "name": "{name}", "version": "{version}"}}"#);
            let z = d.zip("name.zip", &[("pack.json", m.as_bytes()), ("parts/a.json", part)]);
            let why = match name {
                "shader" => "is the name of an op",
                "toys" => "is no version",
                _ => "can't name a pack",
            };
            refused(name, &z, why);
        }
        // Code, and files it would read.
        for (node, why) in [
            (
                r#"{"op": "shader", "params": {"code": "x"}}"#,
                "packs may not use `shader`",
            ),
            (
                r#"{"op": "image", "params": {"src": "/home/me/secret.png"}}"#,
                "names a file",
            ),
        ] {
            let p = format!(r#"{{"about": "x", "nodes": {{"x": {node}}}, "output": "x"}}"#);
            let z = d.zip("node.zip", &[("pack.json", manifest), ("parts/a.json", p.as_bytes())]);
            refused(node, &z, why);
        }
        // Changed after it was built: its files are not those it lists.
        let src = d.drawn("src", "1.0.0", "#ff0000");
        let (built, _) = build_to(&src, Some(d.0.join("folder"))).unwrap();
        std::fs::write(built.join("parts/ball.json"), part).unwrap();
        refused("changed", &built, "was changed on this computer");
        // Not a pack, and not a zip.
        refused("no pack", &d.zip("none.zip", &[("readme", b"hi")]), "it is not a pack");
        std::fs::write(d.0.join("text.ufpack"), "hello").unwrap();
        refused("no zip", &d.0.join("text.ufpack"), "text.ufpack");
        let e = add_to(&home, "http://example.com/x.ufpack", false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("https"), "{e}");
        #[cfg(unix)]
        {
            // A folder whose parts are links to what is not the pack's.
            let src = d.drawn("linked", "1.0.0", "#ff0000");
            std::fs::write(d.0.join("secret.json"), part).unwrap();
            std::fs::remove_file(src.join("parts/ball.json")).unwrap();
            std::os::unix::fs::symlink(d.0.join("secret.json"), src.join("parts/ball.json")).unwrap();
            refused("a linked part", &src, "is a link");
            let src = d.drawn("linked2", "1.0.0", "#ff0000");
            std::fs::rename(src.join("parts"), d.0.join("elsewhere")).unwrap();
            std::os::unix::fs::symlink(d.0.join("elsewhere"), src.join("parts")).unwrap();
            refused("linked parts", &src, "is a link");
            let src = d.drawn("linked3", "1.0.0", "#ff0000");
            std::os::unix::fs::symlink("/etc/passwd", src.join("LICENSE")).unwrap();
            refused("a linked license", &src, "is a link");
        }
    }
}
