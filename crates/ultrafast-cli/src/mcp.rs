//! `ultrafast mcp`: ultrafast as a Model Context Protocol server over stdio,
//! so an agent can drive it as tools (write a document, check it, look at
//! frames and contact sheets as images, edit it, export it). Documents are
//! files on this machine; the tool definitions and what they do with a
//! renderer are in `ultrafast_mcp`, shared with the remote server.
//!
//! JSON-RPC 2.0, one message per line on stdin/stdout. Anything else
//! written to stdout while serving goes to stderr instead. The server also
//! serves the ultrafast skill (`ultrafast_mcp::skills`) unless
//! `ULTRAFAST_MCP_SKILL=0`, which the plugins that ship the skill set.

use crate::jobs::{self, State};
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use ultrafast_graph::Document;
use ultrafast_graph::pack::{self, Store};
use ultrafast_live::{Session, memory};
use ultrafast_mcp::core;
use ultrafast_mcp::rpc::{Info, Roots, Toolbox, json_text, text};

/// What other films with packs may keep while one is worked on, so that they
/// are quickly drawn again. (If it goes over for that, it is tried without.)
const WARM: u64 = 2 << 30;
/// So much of it makes no difference.
const A_BIT: u64 = 64 << 20;

struct Local {
    sessions: HashMap<PathBuf, Session>,
    /// Those that worked with packs, the last one last.
    packed: Vec<PathBuf>,
    roots: Roots,
    skills: bool,
}

/// The arguments of each tool that are file paths, absolute or relative to
/// the project folder. (`ultrafast_batch`'s `out` and `data` are relative
/// to the document's folder instead.)
fn path_keys(tool: &str) -> &'static [&'static str] {
    match tool {
        "ultrafast_new" | "ultrafast_check" | "ultrafast_frame" | "ultrafast_look" | "ultrafast_sheet"
        | "ultrafast_review" | "ultrafast_inspect" | "ultrafast_profile" | "ultrafast_estimate" | "ultrafast_batch"
        | "ultrafast_edit" | "ultrafast_beats" => &["path"],
        "ultrafast_export" => &["path", "out"],
        "ultrafast_decompose" => &["video", "out_dir"],
        "ultrafast_match_font" => &["path", "video"],
        "ultrafast_ocr" => &["video", "draft"],
        "ultrafast_voiceover" => &["wav", "words"],
        "ultrafast_import_svg" => &["path", "into"],
        "ultrafast_measure" | "ultrafast_outline" => &["base"],
        _ => &[],
    }
}

/// Whether `dir` is the folder of the plugin this server came with: a
/// client that runs plugin servers in their own folder (Antigravity CLI)
/// says so in PLUGIN_ROOT, Claude Code in CLAUDE_PLUGIN_ROOT.
fn plugin_folder(dir: &Path) -> bool {
    let Ok(dir) = std::fs::canonicalize(dir) else {
        return false;
    };
    ["PLUGIN_ROOT", "CLAUDE_PLUGIN_ROOT"].iter().any(|v| {
        std::env::var_os(v)
            .and_then(|root| std::fs::canonicalize(root).ok())
            .is_some_and(|root| root == dir)
    })
}

impl Local {
    /// The folder relative paths resolve against: the client's first root
    /// (that is a folder here); without one, the folder this server runs
    /// in, unless that is its plugin's own folder, which holds none of the
    /// agent's work (rather than write there, the call fails and says to use
    /// an absolute path).
    fn base(&self, rel: &Path) -> Result<PathBuf, String> {
        if let Some(root) = self.roots.known.iter().flatten().find(|r| r.is_dir()) {
            return Ok(root.clone());
        }
        let cwd = std::env::current_dir().map_err(|e| format!("the working folder: {e}"))?;
        if !plugin_folder(&cwd) {
            return Ok(cwd);
        }
        // The folder the client was started in, as a hint.
        let started = std::env::var_os("PWD")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute() && p.is_dir() && !plugin_folder(p));
        let mut e = format!(
            "`{}` is a relative path, and this server runs in its plugin's folder ({}), not in your project: use an absolute path",
            rel.display(),
            cwd.display()
        );
        if let Some(dir) = started {
            e += &format!(", e.g. {}", dir.join(rel).display());
        }
        Err(e)
    }

    /// A path argument made absolute (see [`Local::base`]).
    fn resolve(&self, p: &str) -> Result<PathBuf, String> {
        let p = Path::new(p);
        if p.is_absolute() {
            return Ok(p.to_path_buf());
        }
        Ok(self.base(p)?.join(p))
    }

    /// The packs of a document in `dir`, or of the project folder.
    fn packs(&self, dir: Option<&Path>) -> Arc<Store> {
        let dir = match dir {
            Some(d) => d.to_path_buf(),
            None => self.base(Path::new(".")).unwrap_or_else(|_| PathBuf::from(".")),
        };
        Arc::new(Store::beside(&dir))
    }

    /// The `path` argument, made absolute.
    fn path(&self, a: &Value) -> Result<PathBuf, String> {
        self.resolve(arg(a, "path")?)
    }

    /// An optional path argument, made absolute.
    fn opt_path(&self, a: &Value, k: &str) -> Result<Option<PathBuf>, String> {
        a.get(k).and_then(Value::as_str).map(|p| self.resolve(p)).transpose()
    }

    fn session(&mut self, path: &Path) -> Result<&mut Session, String> {
        let key = std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // What other films with packs keep would count as this one's: those
        // that were longest not worked on go first (they are read anew when
        // they are asked for).
        while memory::more_is_kept_than(WARM)
            && let Some(i) = self.packed.iter().position(|p| *p != key)
        {
            let film = self.packed.remove(i);
            memory::let_go(|| drop(self.sessions.remove(&film)));
        }
        if !self.sessions.contains_key(&key) {
            let s = Session::load(&key)?;
            self.sessions.insert(key.clone(), s);
        }
        let s = self.sessions.get_mut(&key).unwrap();
        // Pick up edits made to the file by anyone. (Work on it is work with
        // packs if it uses any, before the edits or after.)
        s.doc.work_on();
        let packs = s.doc.holds_packs();
        s.poll_file();
        s.doc.work_on();
        if packs || s.doc.holds_packs() {
            self.packed.retain(|p| *p != key);
            self.packed.push(key);
        }
        Ok(s)
    }

    /// The call is over: its film is worked on no longer. Why it was told to
    /// stop, if it was; then all that films with packs took is let go.
    fn rest(&mut self) -> Option<String> {
        let too_much = ultrafast_gpu::halted();
        // (The films stay; none is worked on.)
        pack::rest();
        if too_much.is_some() {
            let films = std::mem::take(&mut self.packed);
            memory::let_go_of_all(|| films.iter().for_each(|f| drop(self.sessions.remove(f))));
        }
        too_much
    }

    /// Runs `f` with the session's renderer and document.
    fn with(
        &mut self,
        a: &Value,
        f: impl FnOnce(&mut ultrafast_render::Renderer, &Document, &Value) -> Result<Value, String>,
    ) -> Result<Value, String> {
        let p = self.path(a)?;
        let s = self.session(&p)?;
        f(&mut s.renderer, &s.doc, a)
    }
}

fn arg<'a>(a: &'a Value, k: &str) -> Result<&'a str, String> {
    a.get(k).and_then(Value::as_str).ok_or(format!("missing `{k}`"))
}

impl Toolbox for Local {
    fn tools(&self) -> Value {
        ultrafast_mcp::tools::local()
    }

    fn roots(&mut self) -> Option<&mut Roots> {
        Some(&mut self.roots)
    }

    fn skills(&self) -> bool {
        self.skills
    }

    fn needs_roots(&self, name: &str, a: &Value) -> bool {
        path_keys(name).iter().any(|k| {
            a.get(*k)
                .and_then(Value::as_str)
                .is_some_and(|p| Path::new(p).is_relative())
        })
    }

    fn call(&mut self, name: &str, a: &Value) -> Result<Value, String> {
        let kept = memory::theirs() > A_BIT;
        let mut done = self.run(name, a);
        let mut too_much = self.rest();
        // Some of it was earlier films', or this one's before it was edited:
        // once more, with all there is to a film. (A check says it as a
        // problem of the film.)
        if too_much.is_some() && kept && (done.is_err() || name == "ultrafast_check") {
            done = self.run(name, a);
            too_much = self.rest();
        }
        let mut out = match too_much {
            None => done?,
            Some(why) => done.map_err(|_| why)?,
        };
        // A driver that renders on the CPU makes every render many times
        // slower. The server's stderr reaches the client's log, not the
        // agent: say it in the results of the tools that render.
        let renders = [
            "ultrafast_frame",
            "ultrafast_look",
            "ultrafast_sheet",
            "ultrafast_review",
            "ultrafast_export",
            "ultrafast_batch",
        ];
        if renders.contains(&name)
            && let Some(s) = self.sessions.values().next()
            && s.renderer.device().is_cpu()
            && let Some(content) = out.get_mut("content").and_then(Value::as_array_mut)
        {
            let note = ultrafast_gpu::cpu_device_warning(&s.renderer.device().name());
            content.push(json!({ "type": "text", "text": format!("warning: {note}") }));
        }
        Ok(out)
    }
}

/// The command an `ultrafast_export` call is.
fn export_command(a: &Value, doc: &Path, out: &Path) -> Vec<String> {
    let command = match a.get("preview") {
        Some(Value::Bool(true)) => "preview",
        _ => "export",
    };
    let mut args: Vec<String> = [command, &doc.to_string_lossy(), &out.to_string_lossy()]
        .map(String::from)
        .to_vec();
    for key in core::EXPORT_KEYS.iter().chain(&["from", "to"]) {
        let flag = format!("--{}", key.replace('_', "-"));
        match a.get(*key) {
            None | Some(Value::Null) => {}
            Some(Value::Bool(on)) => match (*key, on) {
                ("audio", false) => args.push("--no-audio".into()),
                ("alpha", true) => args.push(flag),
                _ => {}
            },
            Some(Value::String(s)) => args.extend([flag, s.clone()]),
            Some(v) => args.extend([flag, v.to_string()]),
        }
    }
    args
}

impl Local {
    /// Exports in a process of its own, so that a film that takes long holds
    /// up neither the agent nor the server: returns when it is done, or
    /// after a while with how far it is. Called again, it goes on waiting.
    fn export(&mut self, a: &Value) -> Result<Value, String> {
        let out = self.resolve(arg(a, "out")?)?;
        let p = self.path(a)?;
        let whole = |e: anyhow::Error| format!("{e:#}");
        let command = export_command(a, &p, &out);
        let last = jobs::last_to(&out).map(|job| (job.wait(Duration::ZERO, |_| ()), job));
        let running = matches!(&last, Some((State::Running(_), _)));
        if a.get("stop") == Some(&Value::Bool(true)) {
            let Some((_, job)) = last.filter(|_| running) else {
                return Ok(text(format!("no export is writing {}", out.display())));
            };
            let state = job.stop().map_err(whole)?;
            return Ok(text(job.report(&state).0));
        }
        let wait = a
            .get("wait")
            .and_then(Value::as_f64)
            .unwrap_or(jobs::WAIT.as_secs_f64());
        let wait = Duration::from_secs_f64(wait.clamp(0.0, 3600.0));
        let mut note = None;
        let job = match last {
            Some((state, job)) if running && !job.runs(&command) => {
                return Err(format!(
                    "{} is being written with other settings. Wait for it, or stop it (`stop: true`).\n{}",
                    out.display(),
                    job.report_with(&state, "").0
                ));
            }
            // (One that ended between two calls is what the second asks for.)
            Some((_, job)) if running || (job.runs(&command) && !job.is_told()) => {
                note = job.is_older_than(&p).then_some(
                    "The document has changed since this export started: call this again when it is done (or stopped) to export what is there now.",
                );
                job
            }
            _ => {
                // Every combination is checked before anything renders.
                let doc = ultrafast_live::read_doc(&p)?;
                core::export_settings(a)?.resolve(Some(&out), &doc.format)?;
                // The GPU is for the export now.
                let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                if let Some(s) = self.sessions.get_mut(&key) {
                    s.renderer.release_gpu();
                }
                jobs::start(&command, &[p.clone(), out.clone()], Some(&out)).map_err(whole)?
            }
        };
        let state = job.wait(wait, |_| ());
        let more = "Still rendering: call this again, with the same arguments, to go on waiting; `stop: true` stops it \
                    and keeps its frames.";
        let (mut said, code) = job.report_with(&state, more);
        if let Some(note) = note {
            said = format!("{said}\n{note}");
        }
        match code {
            0 | jobs::STILL_RUNNING => Ok(text(said)),
            _ => Err(said),
        }
    }

    /// Looks at the document `a` names, as `ask` asks to.
    fn look(&mut self, a: &Value, ask: &Value) -> Result<Value, String> {
        let p = self.path(a)?;
        let s = self.session(&p)?;
        let ask = ultrafast_mcp::look::ask(ask, &s.doc)?;
        let album = ultrafast_live::look::album_of(&p);
        ultrafast_mcp::look::call(&mut s.renderer, &s.doc, &ask, album.as_deref())
    }

    fn run(&mut self, name: &str, a: &Value) -> Result<Value, String> {
        match name {
            "ultrafast_ops" => Ok(core::ops(a, &self.packs(None))),
            "ultrafast_new" => {
                let p = self.path(a)?;
                let src = core::template(a)?;
                if p.exists() {
                    return Err(format!("{} exists; not overwriting", p.display()));
                }
                std::fs::write(&p, src).map_err(|e| format!("{}: {e}", p.display()))?;
                Ok(text(format!("wrote {}", p.display())))
            }
            "ultrafast_check" => self.with(a, |r, d, _| Ok(core::check(r, d))),
            "ultrafast_frame" => self.with(a, |r, d, a| {
                let frame = core::frame(r, d, a)?;
                memory::finish_frame();
                ultrafast_gpu::halted().map_or(Ok(frame), Err)
            }),
            "ultrafast_look" => self.look(a, a),
            "ultrafast_sheet" => self.with(a, core::sheet),
            "ultrafast_review" => self.with(a, core::review),
            "ultrafast_inspect" => self.with(a, core::inspect),
            "ultrafast_profile" => self.with(a, core::profile),
            "ultrafast_estimate" => {
                let p = self.path(a)?;
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.with(a, |r, d, a| core::estimate(r, d, a, &name))
            }
            "ultrafast_batch" => {
                let p = self.path(a)?;
                let dir = p.parent().unwrap_or(Path::new(".")).to_path_buf();
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or("film".into());
                let pattern = a
                    .get("out")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or(format!("{stem}-{{row}}.mp4"));
                let rows = core::batch_rows(a, Some(&dir))?;
                let opts = core::export_options(a)?;
                let s = self.session(&p)?;
                let jobs = core::batch_jobs(&s.doc, &rows, &pattern)?;
                for (i, (d, out)) in jobs.iter().enumerate() {
                    opts.settings
                        .resolve(Some(Path::new(out)), &d.format)
                        .map_err(|e| format!("row {}: {e}", i + 1))?;
                }
                let mut done = Vec::new();
                for (i, (d, out)) in jobs.iter().enumerate() {
                    let out = if Path::new(out).is_relative() {
                        dir.join(out)
                    } else {
                        PathBuf::from(out)
                    };
                    if let Some(parent) = out.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
                    }
                    let rep = ultrafast_live::export::export_video(&mut s.renderer, d, &out, opts, |_, _| {})
                        .map_err(|e| format!("row {}: {e}", i + 1))?;
                    done.push(json!({ "row": i + 1, "out": out, "frames": rep.frames, "seconds": rep.seconds }));
                }
                Ok(json_text(&json!({ "videos": done })))
            }
            "ultrafast_edit" => {
                let p = self.path(a)?;
                let src = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let mut doc = Document::from_json(&src).map_err(|e| e.to_string())?;
                doc.load_packs(self.packs(p.parent()));
                let (doc, report) = core::edit(doc, a)?;
                std::fs::write(&p, doc.to_json()).map_err(|e| e.to_string())?;
                let mut out = json_text(&report);
                let seen = match a.get("look") {
                    Some(Value::Bool(true)) => self.look(a, &json!({ "changed": true })),
                    Some(look @ Value::Object(_)) => self.look(a, look),
                    _ => return Ok(out),
                };
                // (The edit is made, whatever there is to see of it.)
                let seen = seen.unwrap_or_else(|e| text(format!("It can't be drawn: {e}")));
                if let (Some(all), Some(seen)) = (out["content"].as_array_mut(), seen["content"].as_array()) {
                    all.extend(seen.iter().cloned());
                }
                Ok(out)
            }
            "ultrafast_export" => self.export(a),
            "ultrafast_decompose" => {
                let video = self.resolve(arg(a, "video")?)?;
                let dir = self.resolve(arg(a, "out_dir")?)?;
                let mut opts = ultrafast_recon::layers::LayerOptions::default();
                if let Some(t) = a.get("threshold").and_then(Value::as_f64) {
                    opts.threshold = t as f32;
                }
                if let Some(c) = a.get("colors").and_then(Value::as_u64) {
                    opts.max_colors = c as usize;
                }
                let device = ultrafast_gpu::Device::new().map_err(|e| e.to_string())?;
                let (_, r) = ultrafast_recon::layers::decompose(&device, &video, &dir, &opts, |_| {})?;
                // The summary: where it went, how close it is, what text came back.
                let shots: Vec<Value> = r["shots"]
                    .as_array()
                    .map(|v| {
                        v.iter()
                            .map(|sh| {
                                let layers = sh["layers"].as_array().cloned().unwrap_or_default();
                                json!({
                                    "shot": sh["shot"], "start": sh["start"], "end": sh["end"],
                                    "elements": sh["elements"], "layers": layers.len(),
                                    "text": layers.iter().filter(|l| l.get("text").is_some()).collect::<Vec<_>>(),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(json_text(&json!({
                    "document": r["document"], "mean_psnr": r["mean_psnr"], "min_psnr": r["min_psnr"],
                    "worst": r["worst"], "shots": shots,
                })))
            }
            "ultrafast_match_font" => {
                let p = self.path(a)?;
                let video = self.resolve(arg(a, "video")?)?;
                let node = arg(a, "node")?;
                let t = a.get("t").and_then(Value::as_f64).ok_or("missing `t`")?;
                let mut opts = ultrafast_recon::fonts::MatchOptions::default();
                if let Some(f) = a.get("font").and_then(Value::as_str) {
                    let mut parts = f.split(':');
                    let font = parts.next().unwrap_or("").to_string();
                    let weight = parts.next().and_then(|w| w.parse().ok()).unwrap_or(400);
                    opts.only = Some((font, weight, parts.next() == Some("italic")));
                }
                if let Some(v) = a.get("ink").and_then(Value::as_array) {
                    let v: Vec<f64> = v.iter().filter_map(Value::as_f64).collect();
                    if v.len() != 4 {
                        return Err("`ink` is [x0, y0, x1, y1]".into());
                    }
                    opts.ink = Some([v[0], v[1], v[2], v[3]]);
                }
                let base = p.parent().unwrap_or(Path::new(".")).to_path_buf();
                let s = self.session(&p)?;
                let doc = s.doc.clone();
                let device = ultrafast_gpu::Device::new().map_err(|e| e.to_string())?;
                let (matched, report) =
                    ultrafast_recon::fonts::match_font(&device, &doc, &base, &video, node, t, &opts)?;
                std::fs::write(&p, matched.to_json()).map_err(|e| e.to_string())?;
                Ok(json_text(&report))
            }
            "ultrafast_ocr" => {
                let video = self.resolve(arg(a, "video")?)?;
                let out = self.opt_path(a, "draft")?;
                let t = a.get("t").and_then(Value::as_f64).unwrap_or(0.0);
                let (report, draft) = crate::ocr_impl(&video, t).map_err(|e| e.to_string())?;
                if let Some(out) = out {
                    std::fs::write(&out, draft).map_err(|e| format!("{}: {e}", out.display()))?;
                }
                Ok(json_text(&report))
            }
            "ultrafast_beats" => core::beats(&self.path(a)?, a),
            "ultrafast_voiceover" => {
                let (wav, words) = (self.resolve(arg(a, "wav")?)?, self.resolve(arg(a, "words")?)?);
                let out = crate::voiceover(
                    arg(a, "text")?,
                    &wav,
                    &words,
                    a.get("voice").and_then(Value::as_str),
                    a.get("rate").and_then(Value::as_f64).map(|r| r.to_string()).as_deref(),
                )
                .map_err(|e| e.to_string())?;
                Ok(text(out))
            }
            "ultrafast_import_svg" => {
                let p = self.path(a)?;
                let into = self.opt_path(a, "into")?;
                let data = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let fit = a.get("size").and_then(Value::as_array).and_then(|v| match v.len() {
                    0 => None,
                    1 => v[0].as_f64().map(|x| [x, x]),
                    _ => Some([v[0].as_f64()?, v[1].as_f64()?]),
                });
                let imp = ultrafast_render::svg::import(&data, p.parent(), fit)?;
                match into {
                    Some(doc_path) => {
                        let name = a
                            .get("name")
                            .and_then(Value::as_str)
                            .map(String::from)
                            .or_else(|| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
                            .unwrap_or_else(|| "svg".into());
                        let s =
                            std::fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?;
                        let mut doc = Document::from_json(&s).map_err(|e| e.to_string())?;
                        doc.components.insert(name.clone(), imp.component);
                        std::fs::write(&doc_path, doc.to_json()).map_err(|e| e.to_string())?;
                        Ok(json_text(
                            &json!({ "component": name, "size": imp.size, "warnings": imp.warnings }),
                        ))
                    }
                    None => Ok(json_text(
                        &json!({ "component": imp.component, "size": imp.size, "warnings": imp.warnings }),
                    )),
                }
            }
            "ultrafast_measure" | "ultrafast_outline" => {
                // Font files named by relative path are found from `base`,
                // or the project folder.
                let base = match self.opt_path(a, "base")? {
                    Some(b) => b,
                    None => self.base(Path::new(".")).unwrap_or_else(|_| PathBuf::from(".")),
                };
                let device = ultrafast_gpu::Device::new().map_err(|e| e.to_string())?;
                let mut r = ultrafast_render::Renderer::new(device).map_err(|e| e.to_string())?;
                r.set_base_dir(&base);
                core::measure(&mut r, a, name == "ultrafast_outline")
            }
            o => Err(format!("unknown tool `{o}`")),
        }
    }
}

pub fn serve() -> Result<()> {
    let mut server = Local {
        sessions: HashMap::new(),
        packed: Vec::new(),
        roots: Roots::default(),
        skills: ultrafast_mcp::skills::wanted(),
    };
    let info = Info::new(ultrafast_mcp::tools::instructions(false));
    memory::end_film(ultrafast_mcp::rpc::fail_running);
    ultrafast_mcp::rpc::serve_stdio(&mut server, &info)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the export tool is asked for, as the command line asks for it.
    #[test]
    fn an_export_call_is_a_command() {
        let a = json!({ "path": "f.json", "out": "f.mp4", "size": "4k", "crf": 16, "audio": false, "alpha": false,
            "max_bitrate": "12M", "from": 1.5, "wait": 5, "codec": null });
        assert_eq!(
            export_command(&a, Path::new("/p/f.json"), Path::new("/p/f.mp4")).join(" "),
            "export /p/f.json /p/f.mp4 --crf 16 --max-bitrate 12M --size 4k --no-audio --from 1.5"
        );
        let a = json!({ "preview": true });
        assert_eq!(
            export_command(&a, Path::new("a"), Path::new("b.mp4")).join(" "),
            "preview a b.mp4"
        );
        let a = json!({ "alpha": true, "audio": true, "codec": "prores" });
        assert_eq!(
            export_command(&a, Path::new("a"), Path::new("b.mov")).join(" "),
            "export a b.mov --codec prores --alpha"
        );
    }

    /// Every argument that names a file is resolved against the project
    /// folder, and only those are.
    #[test]
    fn path_keys_match_the_tool_schemas() {
        let files = [
            "path", "out", "video", "out_dir", "wav", "words", "draft", "into", "base",
        ];
        for t in ultrafast_mcp::tools::local().as_array().unwrap() {
            let name = t["name"].as_str().unwrap();
            let props = t["inputSchema"]["properties"].as_object().unwrap();
            let keys = path_keys(name);
            for k in keys {
                assert!(props.contains_key(*k), "{name}: no `{k}`");
            }
            for k in props.keys().filter(|k| files.contains(&k.as_str())) {
                // ultrafast_batch's `out` is a pattern in the document's folder.
                let own = name == "ultrafast_batch" && k == "out";
                assert!(keys.contains(&k.as_str()) || own, "{name}: `{k}` is not resolved");
            }
        }
        assert!(path_keys("not_a_tool").is_empty());
    }
}
