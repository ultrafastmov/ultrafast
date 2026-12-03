//! `ultrafast pack`: the packs on this computer. Adding one checks it and
//! copies its drawings; nothing in a pack is ever run.

use anyhow::{Context, Result, bail};
use serde_json::json;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use ultrafast_graph::Document;
use ultrafast_graph::pack::{self, MANIFEST, Manifest, PARTS, Pack, SHEETS, Store};
use ultrafast_ops::packs;
use ultrafast_render::Renderer;

/// The extension of a pack in one file (a zip).
const FILE: &str = "ufpack";
/// The most a pack may weigh, packed and not.
const PACKED_BYTES: u64 = 128 << 20;
const PLAIN_BYTES: u64 = 512 << 20;

pub struct Args<'a> {
    pub pos: &'a [String],
    pub flag: &'a dyn Fn(&str) -> Option<String>,
    pub has: &'a dyn Fn(&str) -> bool,
}

pub fn run(a: &Args) -> Result<()> {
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
fn find(spec: &str) -> Result<std::sync::Arc<Pack>> {
    if Path::new(spec).join(MANIFEST).is_file() {
        return Ok(std::sync::Arc::new(
            Pack::open(Path::new(spec)).map_err(anyhow::Error::msg)?,
        ));
    }
    let (name, version) = named(spec);
    Store::beside(Path::new("."))
        .find(name, version)
        .map_err(anyhow::Error::msg)
}

/// A folder beside `at`, taken away when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(at: &Path) -> Result<Scratch> {
        std::fs::create_dir_all(at).with_context(|| at.display().to_string())?;
        for k in 0..1000 {
            let dir = at.join(format!(".adding-{}-{k}", std::process::id()));
            if std::fs::create_dir(&dir).is_ok() {
                return Ok(Scratch(dir));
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
/// files, by name.
fn copy_pack(from: &Path, to: &Path) -> Result<()> {
    let mut names: Vec<String> = Vec::new();
    for (under, dir) in [
        ("", from.to_path_buf()),
        ("parts/", from.join(PARTS)),
        ("sheets/", from.join(SHEETS)),
    ] {
        // (A folder that is a link is not the pack's.)
        if !under.is_empty() && !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        for f in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let f = f?;
            let name = format!("{under}{}", f.file_name().to_string_lossy());
            if f.file_type()?.is_file() && packs::holds(&name) {
                names.push(name);
            }
        }
    }
    let mut total = 0;
    for name in names {
        let (src, dst) = (from.join(&name), to.join(&name));
        total += std::fs::metadata(&src)?.len();
        if total > PLAIN_BYTES {
            bail!("{}: more than {PLAIN_BYTES} bytes", from.display());
        }
        if let Some(d) = dst.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::copy(&src, &dst).with_context(|| src.display().to_string())?;
    }
    Ok(())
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
            .timeout_global(Some(std::time::Duration::from_secs(300)))
            .build(),
    );
    let mut resp = agent.get(url).call().with_context(|| format!("downloading {url}"))?;
    let mut body = resp.body_mut().with_config().limit(PACKED_BYTES + 1).reader();
    let mut f = std::fs::File::create(to)?;
    let n = std::io::copy(&mut body, &mut f).with_context(|| format!("downloading {url}"))?;
    if n > PACKED_BYTES {
        bail!("{url}: more than {PACKED_BYTES} bytes");
    }
    Ok(())
}

fn unpack(file: &Path, to: &Path) -> Result<()> {
    if std::fs::metadata(file)?.len() > PACKED_BYTES {
        bail!("{}: more than {PACKED_BYTES} bytes", file.display());
    }
    let limits = ultrafast_service::config::Limits {
        archive_entries: 4000,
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
    copy_pack(&src, &new)?;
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
    copy_pack(dir, &new)?;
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
    let issues: Vec<_> = match Pack::open(dir) {
        Ok(p) => packs::check(&p)
            .into_iter()
            .map(|i| json!({ "part": i.node, "severity": i.severity, "message": i.message }))
            .collect(),
        Err(e) => vec![json!({ "part": "", "severity": "error", "message": e })],
    };
    let ok = issues.iter().all(|i| i["severity"] != "error");
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({ "ok": ok, "issues": issues }))?
    );
    if !ok {
        std::process::exit(1);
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
    std::fs::write(path, doc.to_json())?;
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
    doc.load_packs(std::sync::Arc::new(Store::beside(dir)));
    let n = doc.freeze().map_err(anyhow::Error::msg)?;
    let out = out.unwrap_or_else(|| path.to_path_buf());
    std::fs::write(&out, doc.to_json())?;
    println!("{n} parts are {}'s own now: it needs no pack", out.display());
    Ok(())
}

// Pictures of parts: a page of cells, each a part with its name under it.
const PAGE: f64 = 1600.0;
const COLUMNS: usize = 5;
const ROWS: usize = 6;
const CELL: [f64; 2] = [300.0, 220.0];
const GAP: f64 = 16.67;
const LABEL: f64 = 34.0;
const HEAD: f64 = 58.0;

/// A page: rows of cells, each group's under its heading.
enum Row {
    Head(String),
    Cells(Vec<(String, std::sync::Arc<pack::Part>)>),
}

/// Draws pictures of a pack's parts (or of those named in `only`).
fn sheet(p: &Pack, to: &Path, only: Option<&str>) -> Result<Vec<PathBuf>> {
    let only: Option<Vec<&str>> = only.map(|o| o.split(',').map(str::trim).collect());
    let mut groups: Vec<(String, Vec<(String, std::sync::Arc<pack::Part>)>)> = Vec::new();
    for (name, entry) in packs::entries(p) {
        if only.as_ref().is_some_and(|o| !o.contains(&name.as_str())) {
            continue;
        }
        let part = p.part(&name).map_err(anyhow::Error::msg)?;
        match groups.iter_mut().find(|(g, _)| *g == entry.group) {
            Some((_, parts)) => parts.push((name, part)),
            None => groups.push((entry.group, vec![(name, part)])),
        }
    }
    if groups.is_empty() {
        bail!("no parts to draw");
    }
    let mut pages: Vec<Vec<Row>> = vec![Vec::new()];
    let rows = |page: &[Row]| page.iter().filter(|r| matches!(r, Row::Cells(_))).count();
    for (group, parts) in groups {
        let need = parts.len().div_ceil(COLUMNS);
        if rows(pages.last().unwrap()) > 0 && rows(pages.last().unwrap()) + need > ROWS {
            pages.push(Vec::new());
        }
        let mut head = Some(group);
        for cells in parts.chunks(COLUMNS) {
            if rows(pages.last().unwrap()) == ROWS {
                pages.push(Vec::new());
            }
            let page = pages.last_mut().unwrap();
            if let Some(h) = head.take().filter(|h| !h.is_empty()) {
                page.push(Row::Head(h));
            }
            page.push(Row::Cells(cells.to_vec()));
        }
    }
    std::fs::create_dir_all(to).with_context(|| to.display().to_string())?;
    if only.is_none() {
        // (Pages of an earlier drawing that had more.)
        for old in std::fs::read_dir(to)?.flatten() {
            let name = old.file_name().to_string_lossy().into_owned();
            if name.starts_with("sheet-") && name.ends_with(".png") {
                let _ = std::fs::remove_file(old.path());
            }
        }
    }
    let mut r = Renderer::new_on_demand(ultrafast_gpu::Device::new()?)?;
    let mut out = Vec::new();
    for (k, page) in pages.iter().enumerate() {
        let doc = page_document(p, page)?;
        let (px, _) = r.render_opaque_rgba8(&doc, 0.0)?;
        for d in r.diagnostics() {
            eprintln!("warning: {}: {}", d.node, d.message);
        }
        let path = match &only {
            Some(_) => to.join(format!("only-{}.png", k + 1)),
            None => to.join(format!("sheet-{}.png", k + 1)),
        };
        crate::write_png(&path, doc.format.width, doc.format.height, &px)?;
        out.push(path);
    }
    Ok(out)
}

/// One page as a document.
fn page_document(p: &Pack, page: &[Row]) -> Result<Document> {
    let m = &p.manifest;
    let mut nodes = serde_json::Map::new();
    let mut components = serde_json::Map::new();
    let mut layers = vec![json!("paper")];
    nodes.insert(
        "paper".into(),
        json!({ "op": "solid", "params": { "color": "#f7f4ee" } }),
    );
    if let Some(stage) = &m.stage {
        components.insert("stage".into(), serde_json::to_value(stage)?);
    }
    let mut y = GAP;
    let mut k = 0;
    for row in page {
        match row {
            Row::Head(h) => {
                let id = format!("head{k}");
                k += 1;
                nodes.insert(
                    id.clone(),
                    json!({ "op": "text", "params": { "text": h, "font": "ultrafast:sans", "size": 30, "weight": 700,
                        "color": "#2a2622", "position": [GAP, y + 38.0] } }),
                );
                layers.push(json!(id));
                y += HEAD;
            }
            Row::Cells(cells) => {
                for (i, (name, part)) in cells.iter().enumerate() {
                    let x = GAP + i as f64 * (CELL[0] + GAP);
                    let pic = &part.about.picture;
                    let [l, t, r, b] = part.about.bounds.unwrap_or([0.0, 0.0, 1920.0, 1080.0]);
                    let fit = ((CELL[0] - 20.0) / (r - l).max(1.0)).min((CELL[1] - 20.0) / (b - t).max(1.0));
                    // (Wide scenes fill their cell.)
                    let whole = (r - l) >= 1200.0;
                    let fit = match whole {
                        true => (CELL[0] / (r - l)).max(CELL[1] / (b - t)),
                        false => fit.min(3.0),
                    };
                    let id = |what: &str| format!("{what}{k}");
                    let middle = [x + CELL[0] / 2.0, y + CELL[1] / 2.0];
                    let color = pic.background.as_ref().or(m.background.as_ref());
                    let color = color.map(String::as_str).unwrap_or("#e8e2d6");
                    nodes.insert(
                        id("card"),
                        json!({ "op": "shape", "params": { "kind": "rect", "center": middle, "size": CELL, "radius": 10,
                            "color": color } }),
                    );
                    nodes.insert(
                        id("part"),
                        json!({ "op": format!("{}:{name}", p.name()), "params": pic.params, "timing": { "offset": -pic.at } }),
                    );
                    let mut shown = id("part");
                    if m.stage.is_some() {
                        nodes.insert(id("stage"), json!({ "op": "stage", "inputs": { "part": shown } }));
                        shown = id("stage");
                    }
                    nodes.insert(
                        id("placed"),
                        json!({ "op": "transform", "inputs": { "source": shown }, "params": {
                            "anchor": [(l + r) / 2.0, (t + b) / 2.0], "position": middle, "scale": fit } }),
                    );
                    nodes.insert(
                        id("cut"),
                        json!({ "op": "crop", "inputs": { "source": id("placed") }, "params": {
                            "rect": [x, y, CELL[0], CELL[1]], "radius": 10 } }),
                    );
                    nodes.insert(
                        id("name"),
                        json!({ "op": "text", "params": { "text": name, "font": "ultrafast:sans", "size": 22, "weight": 600,
                            "color": "#2a2622", "position": [x + 4.0, y + CELL[1] + 26.0] } }),
                    );
                    for what in ["card", "cut", "name"] {
                        layers.push(json!(id(what)));
                    }
                    k += 1;
                }
                y += CELL[1] + LABEL + 6.0;
            }
        }
    }
    nodes.insert("page".into(), json!({ "op": "over", "inputs": layers }));
    let doc = json!({
        "version": 1,
        "format": { "width": PAGE as u32, "height": (y + GAP).ceil() as u32, "fps": 30, "duration": 1 },
        "packs": { p.name(): p.reference() },
        "components": components,
        "nodes": nodes,
        "output": "page",
    });
    let mut doc = Document::from_json(&doc.to_string())?;
    // The very pack that is drawn, wherever it is.
    for name in p.files() {
        let part = p.part(&name).map_err(anyhow::Error::msg)?;
        doc.components
            .insert(format!("{}:{name}", p.name()), part.component.clone());
    }
    doc.packs.clear();
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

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
                    r##"{{"about": "a ball", "bounds": [-10, -20, 10, 0],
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
        let root = d.zip("root.zip", &[("pack.json", manifest), (&outside.to_string_lossy(), part)]);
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
            (r#"{"op": "shader", "params": {"code": "x"}}"#, "runs its own code"),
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
            refused("a linked part", &src, "no parts");
        }
    }
}
