//! What the tools do given a renderer and a document, shared by the local
//! server (a session per document file) and the remote one (the service's
//! renderer, with the document's inputs already resolved).

use crate::rpc::{json_text, text};
use serde_json::{Value, json};
use ultrafast_graph::{Document, Edit};
use ultrafast_render::{Mode, Renderer};

/// Images larger than this as PNG go back as JPEG, so a sheet of busy
/// footage stays small enough for any client.
const PNG_LIMIT: usize = 1_500_000;

/// A tool result with one image and a caption.
pub fn image(w: u32, h: u32, rgba: &[u8], caption: String) -> Result<Value, String> {
    let (data, mime) = encode(w, h, rgba)?;
    Ok(json!({ "content": [
        { "type": "image", "data": base64(&data), "mimeType": mime },
        { "type": "text", "text": caption }
    ] }))
}

/// PNG, or JPEG when the PNG would be large.
pub fn encode(w: u32, h: u32, rgba: &[u8]) -> Result<(Vec<u8>, &'static str), String> {
    let mut png = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png, w, h);
        let (color, px) = ultrafast_live::png_pixels(rgba);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .and_then(|mut wr| wr.write_image_data(&px))
            .map_err(|e| e.to_string())?;
    }
    if png.len() <= PNG_LIMIT {
        return Ok((png, "image/png"));
    }
    // JPEG has no alpha: composite over black as the frame would show.
    let rgb: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|p| {
            let a = p[3] as u32;
            [0, 1, 2].map(|c| (p[c] as u32 * a / 255) as u8)
        })
        .collect();
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 88)
        .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok((jpg, "image/jpeg"))
}

pub fn base64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

/// Box-filter downscale so the longest side is at most `max`.
pub fn shrink(w: u32, h: u32, rgba: &[u8], max: u32) -> (u32, u32, Vec<u8>) {
    let k = (w.max(h) as f64 / max as f64).ceil().max(1.0) as u32;
    if k == 1 {
        return (w, h, rgba.to_vec());
    }
    let (tw, th) = (w / k, h / k);
    let mut out = vec![0u8; (tw * th * 4) as usize];
    for y in 0..th {
        for x in 0..tw {
            let mut acc = [0u32; 4];
            for yy in 0..k {
                for xx in 0..k {
                    let i = (((y * k + yy) * w + x * k + xx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += rgba[i + c] as u32;
                    }
                }
            }
            let o = ((y * tw + x) * 4) as usize;
            for c in 0..4 {
                out[o + c] = (acc[c] / (k * k)) as u8;
            }
        }
    }
    (tw, th, out)
}

/// A document from a tool argument: a JSON object, or a string holding one
/// (some clients send objects as strings).
pub fn parse_document(v: Option<&Value>) -> Result<Document, String> {
    let v = v.ok_or("missing `document`")?;
    let src = match v {
        Value::String(s) => s.clone(),
        Value::Object(_) => v.to_string(),
        _ => return Err("`document` must be an ultrafast document (a JSON object)".into()),
    };
    Document::from_json(&src).map_err(|e| format!("not an ultrafast document: {e}"))
}

/// The document argument as JSON, checked to parse.
/// The keys of a tool's arguments that are export settings.
pub const EXPORT_KEYS: &[&str] = &[
    "format",
    "codec",
    "quality",
    "crf",
    "bitrate",
    "max_bitrate",
    "prores_profile",
    "alpha",
    "size",
    "scale",
    "fps",
    "audio",
    "audio_codec",
    "audio_bitrate",
    "loops",
];

/// The export settings in a tool's arguments (the other keys ignored).
pub fn export_settings(args: &Value) -> Result<ultrafast_live::output::Settings, String> {
    let picked: serde_json::Map<String, Value> = EXPORT_KEYS
        .iter()
        .filter_map(|k| {
            args.get(*k)
                .filter(|v| !v.is_null())
                .map(|v| (k.to_string(), v.clone()))
        })
        .collect();
    ultrafast_live::output::Settings::from_json(&Value::Object(picked))
}

/// Export options from a tool's arguments: the settings and `from`/`to`.
pub fn export_options(args: &Value) -> Result<ultrafast_live::export::ExportOptions, String> {
    Ok(ultrafast_live::export::ExportOptions {
        settings: export_settings(args)?,
        start: args.get("from").and_then(Value::as_f64).unwrap_or(0.0),
        end: args.get("to").and_then(Value::as_f64),
        deadline: None,
        cancel: None,
        memory_wait: Default::default(),
        keep: Default::default(),
        tell: None,
    })
}

pub fn document_value(v: Option<&Value>) -> Result<Value, String> {
    let doc = parse_document(v)?;
    serde_json::from_str(&doc.to_json()).map_err(|e| e.to_string())
}

/// `ultrafast_ops`: with no `ops`, a one-line index of every op (name, input
/// ports, what it does) or of a `pack`'s; with `ops`, those ops' params in
/// full, as Markdown.
/// The index is about a seventh of the whole reference, so an agent reads
/// in full only the ops it uses.
pub fn ops(args: &Value) -> Value {
    let vocab = ultrafast_render::schema::vocabulary();
    match args.get("ops").and_then(Value::as_array) {
        Some(names) if !names.is_empty() => {
            let want: Vec<&str> = names.iter().filter_map(Value::as_str).collect();
            let (mut md, missing) = ops_detail(&vocab, &want);
            if !missing.is_empty() {
                md += &format!(
                    "\nNot ops: {}. `ultrafast_ops` with no arguments lists them all.\n",
                    missing.join(", ")
                );
            }
            text(md)
        }
        _ => {
            let pack = args.get("pack").and_then(Value::as_str).filter(|p| !p.is_empty());
            let index = match pack {
                Some(p) => ops_pack(&vocab, p, r#"ultrafast_ops {"ops": ["rain", "toon"]}"#),
                None => Ok(ops_index(
                    &vocab,
                    r#"ultrafast_ops {"ops": ["text", "block"]}"#,
                    r#"ultrafast_ops {"pack": "illustrated"}"#,
                )),
            };
            text(index.unwrap_or_else(|e| e))
        }
    }
}

/// The params of the ops named in `want`, in full, as Markdown (what
/// `ultrafast_ops` with `ops` and `uf ops text captions` return), and the
/// names that aren't ops.
pub fn ops_detail<'a>(vocab: &Value, want: &[&'a str]) -> (String, Vec<&'a str>) {
    let all: Vec<&Value> = vocab.as_array().into_iter().flatten().collect();
    let mut md = String::from("Params: `name`: type = default - what it does.\n");
    for op in all.iter().filter(|op| want.contains(&op["op"].as_str().unwrap_or(""))) {
        md += &op_markdown(op);
    }
    let missing = want
        .iter()
        .copied()
        .filter(|n| !all.iter().any(|op| op["op"] == *n))
        .collect();
    (md, missing)
}

/// Every op on one line: its name, input ports and what it does. `lookup`
/// is how to get an op's params (the tool call, or the command), `pack` how
/// to list the ops only some films use.
pub fn ops_index(vocab: &Value, lookup: &str, pack: &str) -> String {
    let mut md = format!(
        "# ultrafast ops\n\nEvery op, with its input ports and what it does. Before you write an op, \
         get its params with `{lookup}` (several at once).\n\n"
    );
    md += &index_lines(vocab, None);
    md += &format!("\n{}\n", pack_line(vocab, pack));
    md
}

/// The ops of the pack `name`, one a line. An unknown name is an error that
/// says which there are.
pub fn ops_pack(vocab: &Value, name: &str, lookup: &str) -> Result<String, String> {
    let lines = index_lines(vocab, Some(name));
    if lines.is_empty() {
        let known: std::collections::BTreeSet<&str> = ops_of(vocab).filter_map(|o| o["pack"].as_str()).collect();
        let known: Vec<&str> = known.into_iter().collect();
        return Err(format!("no pack `{name}` (there is: {})", known.join(", ")));
    }
    Ok(format!(
        "# ultrafast ops: the {name} pack\n\nOps for {name} films, on top of the main list. Get their params with \
         `{lookup}` (several at once).\n\n{lines}"
    ))
}

fn ops_of(vocab: &Value) -> impl Iterator<Item = &Value> {
    vocab.as_array().into_iter().flatten()
}

/// One line per op of a pack (None: of the main list).
fn index_lines(vocab: &Value, pack: Option<&str>) -> String {
    ops_of(vocab)
        .filter(|o| o["pack"].as_str() == pack)
        .map(|op| format!("- `{}`: {}\n", op_heading(op), op["summary"].as_str().unwrap_or("")))
        .collect()
}

/// The line that says what a pack adds and how to list it.
pub fn pack_line(vocab: &Value, how: &str) -> String {
    let names: Vec<&str> = ops_of(vocab)
        .filter(|o| o["pack"] == "illustrated")
        .filter_map(|o| o["op"].as_str())
        .collect();
    format!(
        "Illustrated films (flat drawn figures, lit scenes) have {} more ops: {}. `{how}` lists them.",
        names.len(),
        names.join(", ")
    )
}

/// `name(port, ...)`.
fn op_heading(op: &Value) -> String {
    let ports: Vec<&str> = op["ports"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p.as_str())
        .collect();
    format!(
        "{}{}",
        op["op"].as_str().unwrap_or(""),
        if ports.is_empty() {
            String::new()
        } else {
            format!("({})", ports.join(", "))
        }
    )
}

/// One op: a heading, what it does, and one line per param.
fn op_markdown(op: &Value) -> String {
    let mut md = format!("\n## {}\n{}\n", op_heading(op), op["summary"].as_str().unwrap_or(""));
    let params = op["params"].as_array().into_iter().flatten().map(|p| ("", p));
    // (Its items' params, after its own.)
    let items = op["items"].as_array().into_iter().flatten().map(|p| ("item ", p));
    for (of, p) in params.chain(items) {
        let default = p["default"].as_str().unwrap_or("");
        md += &format!(
            "- {of}`{}`: {}{}{}\n",
            p["name"].as_str().unwrap_or(""),
            p["type"].as_str().unwrap_or(""),
            if default.is_empty() {
                String::new()
            } else {
                format!(" = {default}")
            },
            match p["doc"].as_str().unwrap_or("") {
                "" => String::new(),
                d => format!(" - {d}"),
            }
        );
    }
    md
}

/// One line per op and per param: the whole reference (what
/// `uf ops --markdown` prints, docs/OPS.md).
pub fn ops_markdown(vocab: &Value) -> String {
    let mut md =
        String::from("# ultrafast ops\n\nEvery op, its input ports and its params (type = default: what it does).\n");
    for op in vocab.as_array().into_iter().flatten() {
        md += &op_markdown(op);
    }
    md
}

/// A template's document JSON.
pub fn template(args: &Value) -> Result<&'static str, String> {
    let name = args.get("template").and_then(Value::as_str).unwrap_or("");
    ultrafast_ops::templates::get(name).ok_or_else(|| {
        format!(
            "unknown template `{name}` ({})",
            ultrafast_ops::templates::NAMES.join(", ")
        )
    })
}

fn issues_json(doc: &Document) -> Vec<Value> {
    ultrafast_render::schema::check(doc)
        .into_iter()
        .map(|i| json!({ "node": i.node, "severity": i.severity, "message": i.message }))
        .collect()
}

/// Renders frame `t` exactly, leaving the renderer's mode as it was.
pub fn render_exact(r: &mut Renderer, doc: &Document, t: f64) -> Result<Vec<u8>, String> {
    let mode = r.mode();
    r.set_mode(Mode::Exact);
    let px = r.render_rgba8(doc, t).map(|(px, _)| px).map_err(|e| e.to_string());
    r.set_mode(mode);
    px
}

/// `ultrafast_check`: static problems, then what rendering the first frame
/// reports (shader compiles, missing files and fonts).
pub fn check(r: &mut Renderer, doc: &Document) -> Value {
    let mut issues = issues_json(doc);
    let missed = ultrafast_render::snap::misses(doc, r.base_dir());
    issues.extend(
        missed
            .into_iter()
            .map(|p| json!({ "node": p.node, "severity": p.severity(), "message": p.message })),
    );
    let mode = r.mode();
    r.set_mode(Mode::Exact);
    let mut drawn = Vec::new();
    if let Err(e) = r.try_small(doc) {
        drawn.push(json!({ "node": "", "severity": "error", "message": e.to_string() }));
    }
    r.set_mode(mode);
    for d in r.diagnostics() {
        drawn.push(json!({ "node": d.node, "severity": d.severity(), "message": d.message }));
    }
    for (node, message) in r.camera_notes(doc) {
        drawn.push(json!({ "node": node, "severity": "warning", "message": message }));
    }
    // (A name that is wrong was said before.)
    drawn.retain(|i| !issues.contains(i));
    issues.extend(drawn);
    json_text(&json!({ "issues": issues }))
}

/// Renders frame `t` exactly as a video without alpha shows it (flattened
/// over black), leaving the renderer's mode as it was.
pub fn render_shown(r: &mut Renderer, doc: &Document, t: f64) -> Result<Vec<u8>, String> {
    let mode = r.mode();
    r.set_mode(Mode::Exact);
    let px = r
        .render_opaque_rgba8(doc, t)
        .map(|(px, _)| px)
        .map_err(|e| e.to_string());
    r.set_mode(mode);
    px
}

/// Straight-alpha sRGB pixels composited (in linear light) over a grey
/// checkerboard of `cell` px squares: see-through areas show as such
/// whatever a client puts behind an image.
pub fn over_checkerboard(w: u32, rgba: &mut [u8], cell: u32) {
    let lin: Vec<f32> = (0..256u32)
        .map(|c| {
            let c = c as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    let cell = cell.max(1);
    let (dark, light) = (lin[0x5a], lin[0x8c]);
    for (i, p) in rgba.chunks_exact_mut(4).enumerate() {
        if p[3] == 255 {
            continue;
        }
        let (x, y) = (i as u32 % w, i as u32 / w);
        let g = if (x / cell + y / cell) % 2 == 0 { light } else { dark };
        let a = p[3] as f32 / 255.0;
        for c in 0..3 {
            p[c] = enc(lin[p[c] as usize] * a + g * (1.0 - a));
        }
        p[3] = 255;
    }
}

/// `ultrafast_frame`: the frame as the export shows it, black where the
/// document draws nothing; with `alpha`, its transparency as a checkerboard.
pub fn frame(r: &mut Renderer, doc: &Document, args: &Value) -> Result<Value, String> {
    let t = args.get("t").and_then(Value::as_f64).unwrap_or(0.0);
    let max = (args.get("max_size").and_then(Value::as_f64).unwrap_or(1024.0) as u32).clamp(64, 4096);
    let alpha = args.get("alpha").and_then(Value::as_bool).unwrap_or(false);
    let (w, h) = (doc.format.width, doc.format.height);
    let px = if alpha {
        let mut px = render_exact(r, doc, t)?;
        // Squares of 12 px as shown, whatever the image is shrunk by.
        let k = (w.max(h) as f64 / max as f64).ceil().max(1.0) as u32;
        over_checkerboard(w, &mut px, 12 * k);
        px
    } else {
        render_shown(r, doc, t)?
    };
    let (tw, th, small) = shrink(w, h, &px, max);
    let shown = if alpha {
        ", transparent areas as a grey checkerboard"
    } else {
        ""
    };
    image(tw, th, &small, format!("t={t}s, {w}x{h} (shown at {tw}x{th}{shown})"))
}

/// `ultrafast_sheet`.
pub fn sheet(r: &mut Renderer, doc: &Document, args: &Value) -> Result<Value, String> {
    let times: Vec<f64> = match args.get("times").and_then(Value::as_array) {
        Some(v) if !v.is_empty() => v.iter().filter_map(Value::as_f64).take(60).collect(),
        _ => {
            let n = args
                .get("count")
                .and_then(Value::as_f64)
                .unwrap_or(9.0)
                .clamp(1.0, 30.0) as usize;
            let d = doc.format.duration;
            (0..n).map(|i| d * (i as f64 + 0.5) / n as f64).collect()
        }
    };
    let fmt = doc.format;
    let cols = args
        .get("columns")
        .and_then(Value::as_f64)
        .map(|c| c as usize)
        .unwrap_or(if fmt.height > fmt.width { 5 } else { 3 })
        .clamp(1, times.len().max(1));
    let (w, h, rgba) = ultrafast_live::contact_sheet(r, doc, &times, cols)?;
    // Keep the sheet within what clients take as one image.
    let (w, h, rgba) = shrink(w, h, &rgba, 2400);
    let labels: Vec<String> = times.iter().map(|t| format!("{t:.2}")).collect();
    image(
        w,
        h,
        &rgba,
        format!("{} frames at {} s", times.len(), labels.join(", ")),
    )
}

/// `ultrafast_review`.
pub fn review(r: &mut Renderer, doc: &Document, args: &Value) -> Result<Value, String> {
    let opts = ultrafast_render::review::ReviewOptions {
        step: args.get("step").and_then(Value::as_f64).unwrap_or(0.1).max(0.02),
        safe: match args.get("safe").and_then(Value::as_str) {
            Some("social") => ultrafast_render::review::SafeArea::Social,
            _ => ultrafast_render::review::SafeArea::Margin(0.04),
        },
    };
    let mode = r.mode();
    r.set_mode(Mode::Exact);
    let rep = ultrafast_render::review::review(r, doc, &opts);
    r.set_mode(mode);
    let rep = rep.map_err(|e| e.to_string())?;
    Ok(json_text(&serde_json::to_value(&rep).map_err(|e| e.to_string())?))
}

/// `ultrafast_inspect`.
pub fn inspect(r: &mut Renderer, doc: &Document, args: &Value) -> Result<Value, String> {
    let t = args.get("t").and_then(Value::as_f64).unwrap_or(0.0);
    render_exact(r, doc, t)?;
    let items = r.visible(doc, t);
    Ok(json_text(&json!({ "t": t, "visible": items })))
}

/// `ultrafast_profile`.
pub fn profile(r: &mut Renderer, doc: &Document, args: &Value) -> Result<Value, String> {
    let frames = args
        .get("frames")
        .and_then(Value::as_f64)
        .unwrap_or(60.0)
        .clamp(1.0, 600.0) as u64;
    let from = args.get("from").and_then(Value::as_f64).unwrap_or(0.0);
    let rep = r.profile_frames(doc, frames, from).map_err(|e| e.to_string())?;
    Ok(json_text(&serde_json::to_value(&rep).map_err(|e| e.to_string())?))
}

/// `ultrafast_estimate`.
pub fn estimate(r: &mut Renderer, doc: &Document, args: &Value, name: &str) -> Result<Value, String> {
    let opts = ultrafast_live::estimate::Options {
        from: args.get("from").and_then(Value::as_f64),
        to: args.get("to").and_then(Value::as_f64),
        samples: args.get("samples").and_then(Value::as_u64).unwrap_or(32).clamp(1, 600) as u32,
        target: Some(export_settings(args)?.resolve(None, &doc.format)?),
        ..Default::default()
    };
    let est = ultrafast_live::estimate::estimate(r, doc, &opts)?;
    let mut out = json_text(&serde_json::to_value(&est).map_err(|e| e.to_string())?);
    out["content"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({ "type": "text", "text": est.text(name) }));
    Ok(out)
}

/// The rows of a batch: inline `rows`, or read from the `data` file
/// (relative paths resolve against `base`).
pub fn batch_rows(args: &Value, base: Option<&std::path::Path>) -> Result<Vec<ultrafast_ops::batch::Row>, String> {
    if let Some(rows) = args.get("rows").and_then(Value::as_array) {
        return rows
            .iter()
            .enumerate()
            .map(|(i, r)| r.as_object().cloned().ok_or(format!("row {} is not an object", i + 1)))
            .collect();
    }
    let data = args
        .get("data")
        .and_then(Value::as_str)
        .ok_or("give `rows` or a `data` file")?;
    let path = match base {
        Some(b) if std::path::Path::new(data).is_relative() => b.join(data),
        _ => std::path::PathBuf::from(data),
    };
    ultrafast_ops::batch::read_rows(&path)
}

/// Every row's document and output name, checked before anything renders.
pub fn batch_jobs(
    doc: &Document,
    rows: &[ultrafast_ops::batch::Row],
    pattern: &str,
) -> Result<Vec<(Document, String)>, String> {
    if rows.is_empty() {
        return Err("no rows".into());
    }
    let mut jobs: Vec<(Document, String)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let d = ultrafast_ops::batch::apply_row(doc, row).map_err(|e| format!("row {}: {e}", i + 1))?;
        let errors: Vec<String> = ultrafast_render::schema::check(&d)
            .into_iter()
            .filter(|i| i.severity == "error")
            .map(|i| format!("node `{}`: {}", i.node, i.message))
            .collect();
        if !errors.is_empty() {
            return Err(format!("row {}: {}", i + 1, errors.join("; ")));
        }
        let out = ultrafast_ops::batch::output_name(pattern, row, i);
        if jobs.iter().any(|(_, o)| *o == out) {
            return Err(format!(
                "row {}: writes {out} again (put {{row}} or a column in the pattern)",
                i + 1
            ));
        }
        jobs.push((d, out));
    }
    Ok(jobs)
}

/// Applies an edit batch. Returns the edited document and the report the
/// tool sends (change kind and problems on touched nodes).
pub fn edit(mut doc: Document, args: &Value) -> Result<(Document, Value), String> {
    let v = args.get("edits").cloned().unwrap_or(json!([]));
    let edits: Vec<Edit> = ultrafast_graph::parse_edits(&v)?;
    let change = doc.apply(&edits).map_err(|e| e.to_string())?;
    let mut issues = issues_json(&doc);
    // Keys the edits' nodes and timings don't have were dropped on the way in.
    for u in ultrafast_graph::unread_in_edits(&v) {
        issues.push(json!({ "node": u.node, "severity": "warning", "message": ultrafast_render::schema::unread_message(&doc, &u) }));
    }
    let report = json!({ "change": format!("{change:?}").to_lowercase(), "issues": issues });
    Ok((doc, report))
}

/// `ultrafast_beats` on a decoded file.
pub fn beats(path: &std::path::Path, args: &Value) -> Result<Value, String> {
    let pcm = ultrafast_media::audio::decode(path)
        .map_err(|e| e.to_string())?
        .ok_or("no audio in that file")?;
    let rep = ultrafast_media::beats::analyze(&pcm, args.get("band").and_then(Value::as_str).unwrap_or("all"));
    Ok(text(serde_json::to_string(&rep).map_err(|e| e.to_string())?))
}

/// The `text` node `ultrafast_measure` and `ultrafast_outline` work on.
pub fn text_node(args: &Value) -> Result<ultrafast_graph::Node, String> {
    let params = args.get("params").cloned().ok_or("missing `params`")?;
    serde_json::from_value(json!({ "op": "text", "params": params })).map_err(|e| e.to_string())
}

/// `ultrafast_measure` or `ultrafast_outline` (`outline` true).
pub fn measure(r: &mut Renderer, args: &Value, outline: bool) -> Result<Value, String> {
    let node = text_node(args)?;
    if outline {
        Ok(text(r.text_outline(&node).map_err(|e| e.to_string())?))
    } else {
        let m = r.measure_text(&node).map_err(|e| e.to_string())?;
        Ok(json_text(&serde_json::to_value(&m).map_err(|e| e.to_string())?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_images_stay_png_and_big_ones_become_jpeg() {
        let (_, mime) = encode(4, 4, &[200u8; 64]).unwrap();
        assert_eq!(mime, "image/png");
        // Noise does not compress: 1000x1000 RGBA of it is ~4 MB as PNG.
        let mut x = 1u32;
        let noise: Vec<u8> = (0..4_000_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 24) as u8 | 1
            })
            .collect();
        let (jpg, mime) = encode(1000, 1000, &noise).unwrap();
        assert_eq!(mime, "image/jpeg");
        assert!(jpg.len() < 2_000_000);
    }

    #[test]
    fn documents_parse_from_objects_and_strings() {
        let src = ultrafast_ops::templates::get("title").unwrap();
        let v: Value = serde_json::from_str(src).unwrap();
        assert!(parse_document(Some(&v)).is_ok());
        assert!(parse_document(Some(&Value::String(src.into()))).is_ok());
        assert!(parse_document(Some(&json!(3))).is_err());
        assert!(parse_document(None).is_err());
    }

    #[test]
    fn ops_lookup_names_unknown_ops() {
        let r = ops(&json!({ "ops": ["text", "nope"] }));
        let md = r["content"][0]["text"].as_str().unwrap();
        assert!(md.contains("## text\n"));
        assert!(md.contains("- `font`: "));
        assert!(!md.contains("## block"));
        assert!(md.contains("Not ops: nope."));
        // The detail itself leaves the wording of the unknown names to its
        // caller (the tool, or `uf ops`).
        let vocab = ultrafast_render::schema::vocabulary();
        let (md, missing) = ops_detail(&vocab, &["captions", "nope"]);
        assert!(md.contains("## captions") && !md.contains("Not ops"));
        assert_eq!(missing, ["nope"]);
    }

    #[test]
    fn ops_index_lists_every_op_on_one_line() {
        let vocab = ultrafast_render::schema::vocabulary();
        let listed = |o: &&Value| o["pack"].is_null();
        let n = vocab.as_array().unwrap().iter().filter(listed).count();
        assert!(n < vocab.as_array().unwrap().len());
        let r = ops(&json!({}));
        let md = r["content"][0]["text"].as_str().unwrap();
        assert_eq!(md.lines().filter(|l| l.starts_with("- `")).count(), n);
        assert!(md.contains("- `over(fg, bg)`: "));
        // No params: those come one op at a time.
        assert!(!md.contains("- `font`"));
        // Far smaller than the whole reference.
        assert!(md.len() * 4 < ops_markdown(&vocab).len());
        // It ends with the pack, whose ops are listed on their own.
        assert!(
            md.trim_end()
                .ends_with(r#"`ultrafast_ops {"pack": "illustrated"}` lists them."#)
        );
        let pack = ops(&json!({ "pack": "illustrated" }));
        let pack = pack["content"][0]["text"].as_str().unwrap();
        assert!(pack.contains("- `toon(source)`: ") && !pack.contains("- `over(fg, bg)`"));
        let lines = pack.lines().filter(|l| l.starts_with("- `")).count();
        assert_eq!(n + lines, vocab.as_array().unwrap().len());
        let none = ops(&json!({ "pack": "nope" }));
        assert!(
            none["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("there is: illustrated")
        );
        // Asking for every op gives the whole reference's sections.
        let names: Vec<Value> = vocab.as_array().unwrap().iter().map(|o| o["op"].clone()).collect();
        let n = names.len();
        let full = ops(&json!({ "ops": names }));
        let full = full["content"][0]["text"].as_str().unwrap();
        assert_eq!(full.matches("\n## ").count(), n);
    }

    #[test]
    fn batch_rows_become_checked_documents() {
        let doc = Document::from_json(ultrafast_ops::templates::get("title").unwrap()).unwrap();
        let args = json!({ "rows": [ { "name": "a", "title.text": "One" }, { "name": "b", "title.text": "Two" } ] });
        let rows = batch_rows(&args, None).unwrap();
        let jobs = batch_jobs(&doc, &rows, "out/{name}.mp4").unwrap();
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[1].1, "out/b.mp4");
        assert!(jobs[1].0.to_json().contains("Two"));
        // Two rows writing one file, and a misspelled param, are refused.
        assert!(batch_jobs(&doc, &rows, "same.mp4").is_err());
        let bad = batch_rows(&json!({ "rows": [ { "no_such_node.text": "x" } ] }), None).unwrap();
        assert!(batch_jobs(&doc, &bad, "{row}.mp4").is_err());
        let bad = batch_rows(&json!({ "rows": [ { "title.txet": "x" } ] }), None).unwrap();
        let e = batch_jobs(&doc, &bad, "{row}.mp4").unwrap_err();
        assert!(e.starts_with("row 1: `title.txet`:"), "{e}");
    }

    #[test]
    fn edits_name_the_keys_they_drop() {
        let doc = Document::from_json(ultrafast_ops::templates::get("title").unwrap()).unwrap();
        let add = json!({ "edits": [{ "edit": "add_layer", "id": "wash", "node": { "op": "solid", "params": { "color": "#ff0000" }, "timing": { "offset": 1, "duration": 2 } } }] });
        let (_, rep) = edit(doc, &add).unwrap_or_else(|e| panic!("{e}"));
        let issues = rep["issues"].as_array().unwrap();
        assert!(
            issues
                .iter()
                .any(|i| i["node"] == "wash" && i["message"].as_str().unwrap().contains("has no `duration`")),
            "{rep}"
        );
    }

    #[test]
    fn edits_apply_to_a_document() {
        let doc = Document::from_json(ultrafast_ops::templates::get("title").unwrap()).unwrap();
        let add = json!({ "edits": [{ "edit": "add_layer", "id": "wash", "node": { "op": "solid", "params": { "color": "#ff0000" } } }] });
        let (doc, rep) = edit(doc, &add).unwrap_or_else(|e| panic!("{e}"));
        assert!(rep["change"].is_string());
        assert!(doc.to_json().contains("wash"));
        assert!(
            edit(
                doc,
                &json!({ "edits": [{ "edit": "remove_node", "id": "no-such-node" }] })
            )
            .is_err()
        );
    }
}
