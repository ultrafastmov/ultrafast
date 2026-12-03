//! The JSON-RPC 2.0 side of MCP, independent of transport: one message in,
//! at most one message out. [`serve_stdio`] runs it over stdin/stdout, one
//! message per line, for `uf mcp`; [`crate::http`] runs it over Streamable
//! HTTP. Besides the tools, a server serves the ultrafast skill
//! ([`crate::skills`]) unless its [`Toolbox`] says not to.

use crate::skills;
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// Protocol versions this server speaks, newest first. `2026-07-28` is the
/// stateless era (every request carries its version in `_meta`; no
/// `initialize`); the others start with `initialize`.
pub const VERSIONS: &[&str] = &["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// The stateless versions: requests carry `_meta` and there is no
/// `initialize`.
pub const STATELESS: &[&str] = &["2026-07-28"];

/// The `initialize` versions, newest first.
pub const LEGACY: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CAPS: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

/// How long clients may cache the tool list and the server's description:
/// they change only with a new release.
const TTL_MS: u64 = 3_600_000;

/// The protocol version a request names in its `_meta`, if it is a
/// stateless-era request.
pub fn stateless_version(msg: &Value) -> Option<&str> {
    msg.get("params")?.get("_meta")?.get(META_VERSION)?.as_str()
}

/// What a server instance offers: its tool list and how to call one.
pub trait Toolbox {
    /// The tool definitions (`tools/list`).
    fn tools(&self) -> Value;
    /// Runs a tool. `Ok` is a `tools/call` result (`content`, ...); `Err` is
    /// reported to the agent as a failed call (`isError`) with that text.
    fn call(&mut self, name: &str, args: &Value) -> Result<Value, String>;
    /// The client's roots, for a toolbox whose tools take file paths; `None`
    /// (the default) and the server never asks the client for them.
    fn roots(&mut self) -> Option<&mut Roots> {
        None
    }
    /// Whether this call names a path only the client's roots can place (a
    /// relative one). Asked only while the roots are unknown.
    fn needs_roots(&self, _name: &str, _args: &Value) -> bool {
        false
    }
    /// Whether the server also serves the ultrafast skill: its files as
    /// `skill://ultrafast/...` resources, and its `skills/list` entry for
    /// hosts that load skills from MCP servers ([`crate::skills`]). On
    /// unless turned off (by a plugin that ships the skill itself).
    fn skills(&self) -> bool {
        true
    }
}

/// The folders the client works in (MCP roots), which relative paths in
/// tool arguments resolve against. A client started a server somewhere
/// else than its project (Antigravity CLI runs a plugin's server in the
/// plugin's folder) still knows its project: it lists it as a root. In the
/// `initialize` era the server asks once the session is up; in the
/// stateless era it asks during the tool call that needs them (an
/// `input_required` result, which the client answers by calling again).
#[derive(Debug, Default)]
pub struct Roots {
    /// The client said it can list them (its `roots` capability).
    pub offered: bool,
    /// The folders, once the client has listed them (empty: it has none,
    /// or wouldn't say).
    pub known: Option<Vec<PathBuf>>,
    /// The session started with `initialize`: the server asks with a
    /// request of its own.
    legacy: bool,
    /// Requests for them so far (each request's id is numbered).
    asked: u32,
}

/// The `inputRequests` key, and the request state, of a stateless call
/// that waits on the roots.
const ROOTS_KEY: &str = "roots";
const ROOTS_STATE: &str = "ultrafast-roots";
/// Ids of the server's own `roots/list` requests start with this.
const ROOTS_ID: &str = "ultrafast-roots-";

/// A local path for a `file://` URI (`None` for other schemes and hosts).
pub fn path_from_uri(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    // Only this machine: no host, or localhost.
    let path = if rest.starts_with('/') {
        rest
    } else {
        rest.strip_prefix("localhost")?
    };
    let mut bytes = Vec::with_capacity(path.len());
    let mut it = path.bytes();
    while let Some(b) = it.next() {
        if b == b'%' {
            let hex = [it.next()?, it.next()?];
            bytes.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            bytes.push(b);
        }
    }
    let s = String::from_utf8(bytes).ok()?;
    // file:///C:/Users/... on Windows.
    let s = match s.as_bytes() {
        [b'/', d, b':', ..] if cfg!(windows) && d.is_ascii_alphabetic() => s[1..].to_string(),
        _ => s,
    };
    (!s.is_empty()).then(|| PathBuf::from(s))
}

/// The local folders in a `roots/list` result, in order.
fn listed_roots(result: Option<&Value>) -> Vec<PathBuf> {
    result
        .and_then(|r| r.get("roots"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|r| r.get("uri").and_then(Value::as_str).and_then(path_from_uri))
        .collect()
}

/// The server's own `roots/list` request, if the client offers roots in an
/// `initialize` session.
fn ask_for_roots(tb: &mut dyn Toolbox) -> Option<Reply> {
    let r = tb.roots()?;
    if !(r.offered && r.legacy) {
        return None;
    }
    r.asked += 1;
    Some(Reply {
        message: json!({ "jsonrpc": "2.0", "id": format!("{ROOTS_ID}{}", r.asked), "method": "roots/list" }),
        status: 200,
    })
}

/// A notification from the client: what the server says back, if anything
/// (its own request for the roots, once the session is up or they change).
fn notification(method: &str, tb: &mut dyn Toolbox) -> Option<Reply> {
    match method {
        "notifications/initialized" => ask_for_roots(tb),
        "notifications/roots/list_changed" => {
            // Asked again when next needed (stateless) or right away.
            tb.roots()?.known = None;
            ask_for_roots(tb)
        }
        _ => None,
    }
}

/// A response to the server's own request: the roots it asked for.
fn response(msg: &Value, tb: &mut dyn Toolbox) {
    let ours = msg
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id.starts_with(ROOTS_ID));
    if let (true, Some(r)) = (ours, tb.roots()) {
        // An error (no roots after all) leaves them empty: not asked again.
        r.known = Some(listed_roots(msg.get("result")));
    }
}

/// The server's name and the instructions sent at `initialize`.
pub struct Info {
    pub name: &'static str,
    pub title: &'static str,
    pub version: &'static str,
    pub instructions: String,
}

impl Info {
    pub fn new(instructions: impl Into<String>) -> Self {
        Self {
            name: "ultrafast",
            title: "ultrafast",
            version: env!("CARGO_PKG_VERSION"),
            instructions: instructions.into(),
        }
    }
}

/// The protocol version to answer `initialize` with.
pub fn negotiate(requested: Option<&str>) -> &'static str {
    requested
        .and_then(|r| LEGACY.iter().find(|v| **v == r).copied())
        .unwrap_or(LEGACY[0])
}

/// A tool result with one text block.
pub fn text(s: impl Into<String>) -> Value {
    json!({ "content": [{ "type": "text", "text": s.into() }] })
}

/// A tool result with JSON as pretty text.
pub fn json_text(v: &Value) -> Value {
    text(serde_json::to_string_pretty(v).unwrap_or_default())
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

/// A reply and the HTTP status it goes back with (200 but for the
/// stateless era's errors: 400 for malformed or unsupported requests, 404
/// for unknown methods).
#[derive(Debug)]
pub struct Reply {
    pub message: Value,
    pub status: u16,
}

/// Handles one JSON-RPC message (or a batch). Returns the reply, or `None`
/// for notifications and responses, which get none.
pub fn handle(msg: &Value, tb: &mut dyn Toolbox, info: &Info) -> Option<Reply> {
    if let Some(batch) = msg.as_array() {
        let out: Vec<Value> = batch
            .iter()
            .filter_map(|m| handle(m, tb, info))
            .map(|r| r.message)
            .collect();
        return (!out.is_empty()).then(|| Reply {
            message: Value::Array(out),
            status: 200,
        });
    }
    let Some(method) = msg.get("method").and_then(Value::as_str) else {
        // A response to the server's own request.
        response(msg, tb);
        return None;
    };
    let Some(id) = msg.get("id").cloned() else {
        return notification(method, tb);
    };
    let params = msg.get("params").cloned().unwrap_or(json!({}));
    let meta = params.get("_meta");
    if meta.and_then(|m| m.get(META_VERSION)).is_some() || method == "server/discover" {
        return Some(stateless(id, method, &params, tb, info));
    }
    let result = match method {
        "initialize" => {
            if let Some(r) = tb.roots() {
                r.offered = params.get("capabilities").and_then(|c| c.get("roots")).is_some();
                r.legacy = true;
            }
            Ok(json!({
                "protocolVersion": negotiate(params.get("protocolVersion").and_then(Value::as_str)),
                "capabilities": capabilities(tb, json!({ "listChanged": false })),
                "serverInfo": server_info(info),
                "instructions": instructions(tb, info),
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tb.tools() })),
        "tools/call" => call(&params, tb).map_err(|(c, m, _)| (c, m)),
        "resources/list" => Ok(json!({ "resources": resources(tb) })),
        // These protocols' code for a resource that isn't there.
        "resources/read" => read(&params, tb, -32002),
        "skills/list" if tb.skills() => Ok(json!({ "skills": skills::list() })),
        "skills/get" if tb.skills() => skill(&params),
        // Not offered, but some clients ask anyway: answer with nothing
        // rather than an error they log.
        "resources/templates/list" => Ok(json!({ "resourceTemplates": [] })),
        "prompts/list" => Ok(json!({ "prompts": [] })),
        "logging/setLevel" => Ok(json!({})),
        m => Err((-32601, format!("unknown method `{m}`"))),
    };
    Some(Reply {
        message: match result {
            Ok(v) => json!({ "jsonrpc": "2.0", "id": id, "result": v }),
            Err((code, message)) => error(id, code, message),
        },
        status: 200,
    })
}

fn server_info(info: &Info) -> Value {
    json!({ "name": info.name, "title": info.title, "version": info.version, "websiteUrl": "https://ultrafast.mov" })
}

/// What the server offers: its tools (`tools` is their capability), and
/// the skill as resources and through the skills extension.
fn capabilities(tb: &dyn Toolbox, tools: Value) -> Value {
    let mut caps = json!({ "tools": tools });
    if tb.skills() {
        caps["resources"] = json!({});
        caps["extensions"] = json!({ skills::EXTENSION: {} });
    }
    caps
}

/// The server's instructions, ending with where to read the skill when it
/// serves it.
fn instructions(tb: &dyn Toolbox, info: &Info) -> String {
    if tb.skills() {
        format!("{} {}", info.instructions, skills::POINTER)
    } else {
        info.instructions.clone()
    }
}

/// The `resources/list` entries: the skill's files, if it serves them.
fn resources(tb: &dyn Toolbox) -> Vec<Value> {
    if tb.skills() { skills::resources() } else { Vec::new() }
}

/// `resources/read`: a file of the skill, or error `missing`.
fn read(params: &Value, tb: &dyn Toolbox, missing: i64) -> Result<Value, (i64, String)> {
    let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
    match skills::read(uri).filter(|_| tb.skills()) {
        Some(contents) => Ok(json!({ "contents": [contents] })),
        None => Err((missing, format!("Resource not found: {uri}"))),
    }
}

/// `skills/get`: the skill's entry, by the URI of its SKILL.md.
fn skill(params: &Value) -> Result<Value, (i64, String)> {
    let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
    match skills::get(uri) {
        Some(skill) => Ok(json!({ "skill": skill })),
        None => Err((-32602, format!("No skill is served at {uri}"))),
    }
}

/// `tools/call`: the result, or a protocol error (code, message, data).
fn call(params: &Value, tb: &mut dyn Toolbox) -> Result<Value, (i64, String, Option<Value>)> {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let known = tb
        .tools()
        .as_array()
        .is_some_and(|t| t.iter().any(|t| t["name"] == name));
    if !known {
        return Err((-32602, format!("unknown tool `{name}`"), None));
    }
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    Ok(match tb.call(name, &args) {
        Ok(v) => v,
        Err(e) => json!({ "content": [{ "type": "text", "text": e }], "isError": true }),
    })
}

/// A stateless call that names a path only the client's roots can place,
/// while they're unknown: the `input_required` result that asks for them
/// (the client then calls again with them in `inputResponses`). Takes the
/// roots in when the call brings them.
fn wait_for_roots(params: &Value, meta: Option<&Value>, tb: &mut dyn Toolbox) -> Option<Value> {
    let r = tb.roots()?;
    r.legacy = false;
    r.offered = meta
        .and_then(|m| m.get(META_CAPS))
        .and_then(|c| c.get("roots"))
        .is_some();
    if let Some(listed) = params.get("inputResponses").and_then(|i| i.get(ROOTS_KEY)) {
        r.known = Some(listed_roots(Some(listed)));
    } else if params.get("requestState").and_then(Value::as_str) == Some(ROOTS_STATE) {
        // Asked, and called again without them: there are none to be had.
        r.known = Some(Vec::new());
    }
    if !r.offered || r.known.is_some() {
        return None;
    }
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    tb.needs_roots(name, &args).then(|| {
        json!({
            "resultType": "input_required",
            "inputRequests": { ROOTS_KEY: { "method": "roots/list" } },
            "requestState": ROOTS_STATE,
        })
    })
}

/// A stateless-era request (2026-07-28): its version and capabilities in
/// `_meta`, nothing carried over from earlier requests but the client's
/// roots (a local server serves one client, and keeps them once asked).
fn stateless(id: Value, method: &str, params: &Value, tb: &mut dyn Toolbox, info: &Info) -> Reply {
    let fail = |code: i64, message: String, data: Option<Value>| {
        let mut e = error(id.clone(), code, message);
        if let Some(d) = data {
            e["error"]["data"] = d;
        }
        Reply {
            message: e,
            status: if code == -32601 { 404 } else { 400 },
        }
    };
    let meta = params.get("_meta");
    let Some(version) = meta.and_then(|m| m.get(META_VERSION)).and_then(Value::as_str) else {
        return fail(-32602, format!("`{method}` needs _meta.{META_VERSION}"), None);
    };
    if !STATELESS.contains(&version) {
        return fail(
            -32022,
            "Unsupported protocol version".into(),
            Some(json!({ "supported": VERSIONS, "requested": version })),
        );
    }
    if meta.and_then(|m| m.get(META_CAPS)).is_none() {
        return fail(-32602, format!("`{method}` needs _meta.{META_CAPS}"), None);
    }
    // Built in with the binary: cached as long as the tool list.
    let cached = |r: Result<Value, (i64, String)>| {
        r.map(|mut v| {
            v["ttlMs"] = json!(TTL_MS);
            v["cacheScope"] = json!("public");
            v
        })
        .map_err(|(code, message)| (code, message, None))
    };
    let result = match method {
        "server/discover" => Ok(json!({
            "supportedVersions": VERSIONS,
            "capabilities": capabilities(tb, json!({})),
            "instructions": instructions(tb, info),
            "ttlMs": TTL_MS,
            "cacheScope": "public",
        })),
        "tools/list" => Ok(json!({ "tools": tb.tools(), "ttlMs": TTL_MS, "cacheScope": "public" })),
        "tools/call" => match wait_for_roots(params, meta, tb) {
            Some(ask) => Ok(ask),
            None => call(params, tb),
        },
        "resources/list" => cached(Ok(json!({ "resources": resources(tb) }))),
        "resources/read" => cached(read(params, tb, -32602)),
        "skills/list" if tb.skills() => cached(Ok(json!({ "skills": skills::list() }))),
        "skills/get" if tb.skills() => cached(skill(params)),
        "resources/templates/list" => Ok(json!({ "resourceTemplates": [], "ttlMs": TTL_MS, "cacheScope": "public" })),
        "prompts/list" => Ok(json!({ "prompts": [], "ttlMs": TTL_MS, "cacheScope": "public" })),
        m => Err((-32601, format!("unknown method `{m}`"), None)),
    };
    match result {
        Ok(mut v) => {
            if v.get("resultType").is_none() {
                v["resultType"] = json!("complete");
            }
            v["_meta"] = json!({ META_SERVER: server_info(info) });
            Reply {
                message: json!({ "jsonrpc": "2.0", "id": id, "result": v }),
                status: 200,
            }
        }
        Err((code, message, data)) => fail(code, message, data),
    }
}

/// Serves MCP over stdin/stdout until stdin closes. On Unix, anything else
/// the process writes to stdout (a child process, a stray print) is sent to
/// stderr instead, so it can never corrupt the protocol stream.
pub fn serve_stdio(tb: &mut dyn Toolbox, info: &Info) -> std::io::Result<()> {
    let mut out = protocol_stdout()?;
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                #[cfg(unix)]
                let _running = Running::begin(&msg, &out);
                handle(&msg, tb, info).map(|r| r.message)
            }
            Err(e) => Some(error(Value::Null, -32700, e.to_string())),
        };
        if let Some(r) = reply {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// The request being answered over stdio, and where its answer goes.
#[cfg(unix)]
static RUNNING: std::sync::Mutex<Option<(Value, std::fs::File)>> = std::sync::Mutex::new(None);

#[cfg(unix)]
struct Running;

#[cfg(unix)]
impl Running {
    fn begin(msg: &Value, out: &std::fs::File) -> Running {
        if let (Some(id), Ok(out), Ok(mut running)) = (msg.get("id"), out.try_clone(), RUNNING.lock()) {
            *running = Some((id.clone(), out));
        }
        Running
    }
}

#[cfg(unix)]
impl Drop for Running {
    fn drop(&mut self) {
        if let Ok(mut running) = RUNNING.lock() {
            *running = None;
        }
    }
}

/// Answers the request being worked on over stdio, if there is one, with an
/// error: for a program that has to end at once.
pub fn fail_running(message: &str) {
    #[cfg(unix)]
    if let Ok(mut running) = RUNNING.lock()
        && let Some((id, mut out)) = running.take()
    {
        let _ = writeln!(out, "{}", error(id, -32603, message.to_string()));
    }
    #[cfg(not(unix))]
    let _ = message;
}

#[cfg(unix)]
fn protocol_stdout() -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd;
    // SAFETY: dup and dup2 on the process's own standard descriptors.
    unsafe {
        let fd = libc_dup(1);
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if libc_dup2(2, 1) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(std::fs::File::from_raw_fd(fd))
    }
}

#[cfg(unix)]
unsafe extern "C" {
    #[link_name = "dup"]
    fn libc_dup(fd: i32) -> i32;
    #[link_name = "dup2"]
    fn libc_dup2(old: i32, new: i32) -> i32;
}

#[cfg(not(unix))]
fn protocol_stdout() -> std::io::Result<std::io::Stdout> {
    Ok(std::io::stdout())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;
    impl Toolbox for Echo {
        fn tools(&self) -> Value {
            json!([{ "name": "echo", "inputSchema": { "type": "object" } }])
        }
        fn call(&mut self, _: &str, args: &Value) -> Result<Value, String> {
            match args.get("fail") {
                Some(_) => Err("failed".into()),
                None => Ok(text(args.to_string())),
            }
        }
    }

    fn info() -> Info {
        Info::new("test")
    }

    #[test]
    fn initialize_negotiates_the_version() {
        let r = handle(
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}),
            &mut Echo,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
        let r = handle(
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}),
            &mut Echo,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(r["result"]["protocolVersion"], LEGACY[0]);
    }

    #[test]
    fn notifications_get_no_reply() {
        assert!(
            handle(
                &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
                &mut Echo,
                &info()
            )
            .is_none()
        );
    }

    #[test]
    fn tool_errors_and_unknown_tools() {
        let r = handle(
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"fail":1}}}),
            &mut Echo,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(r["result"]["isError"], true);
        let r = handle(
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nope"}}),
            &mut Echo,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(r["error"]["code"], -32602);
    }

    /// A toolbox whose `path` argument is placed by the client's roots.
    #[derive(Default)]
    struct Files {
        roots: Roots,
    }
    impl Toolbox for Files {
        fn tools(&self) -> Value {
            json!([{ "name": "open", "inputSchema": { "type": "object" } }])
        }
        fn call(&mut self, _: &str, args: &Value) -> Result<Value, String> {
            let p = args["path"].as_str().unwrap_or("");
            let root = self.roots.known.as_ref().and_then(|r| r.first()).cloned();
            Ok(text(match root {
                Some(r) if std::path::Path::new(p).is_relative() => r.join(p).display().to_string(),
                _ => p.to_string(),
            }))
        }
        fn roots(&mut self) -> Option<&mut Roots> {
            Some(&mut self.roots)
        }
        fn needs_roots(&self, _: &str, args: &Value) -> bool {
            args["path"]
                .as_str()
                .is_some_and(|p| std::path::Path::new(p).is_relative())
        }
    }

    #[test]
    fn file_uris_become_paths() {
        assert_eq!(
            path_from_uri("file:///home/u/my%20film"),
            Some(PathBuf::from("/home/u/my film"))
        );
        assert_eq!(path_from_uri("file://localhost/srv/x"), Some(PathBuf::from("/srv/x")));
        assert_eq!(path_from_uri("file://elsewhere/srv/x"), None);
        assert_eq!(path_from_uri("https://example.com/x"), None);
        assert_eq!(path_from_uri("file:///bad%zz"), None);
    }

    #[test]
    fn initialize_sessions_ask_for_roots_once_up() {
        let mut tb = Files::default();
        let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize",
            "params":{"protocolVersion":"2025-11-25","capabilities":{"roots":{"listChanged":true}}}});
        handle(&init, &mut tb, &info()).unwrap();
        let ask = handle(
            &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            &mut tb,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(ask["method"], "roots/list");
        // The client's answer is taken in, and gets no reply.
        let answer = json!({"jsonrpc":"2.0","id":ask["id"],"result":{"roots":[{"uri":"file:///work/film"}]}});
        assert!(handle(&answer, &mut tb, &info()).is_none());
        let r = handle(
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"open","arguments":{"path":"a.json"}}}),
            &mut tb,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(r["result"]["content"][0]["text"], "/work/film/a.json");
        // A change: asked again right away.
        let again = handle(
            &json!({"jsonrpc":"2.0","method":"notifications/roots/list_changed"}),
            &mut tb,
            &info(),
        )
        .unwrap()
        .message;
        assert_eq!(again["method"], "roots/list");
        assert_ne!(again["id"], ask["id"]);
        assert!(tb.roots.known.is_none());
        // A client without roots is never asked.
        let mut tb = Files::default();
        let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}});
        handle(&init, &mut tb, &info()).unwrap();
        assert!(
            handle(
                &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
                &mut tb,
                &info()
            )
            .is_none()
        );
        // Nor is one whose toolbox takes no paths.
        let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"roots":{}}}});
        handle(&init, &mut Echo, &info()).unwrap();
        assert!(
            handle(
                &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
                &mut Echo,
                &info()
            )
            .is_none()
        );
    }

    #[test]
    fn stateless_calls_ask_for_roots_when_a_path_is_relative() {
        let call = |path: &str, caps: Value, extra: Value| {
            let mut m = json!({ "jsonrpc": "2.0", "id": "c", "method": "tools/call",
                "params": { "name": "open", "arguments": { "path": path } } });
            m["params"]["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": caps,
            });
            for (k, v) in extra.as_object().unwrap() {
                m["params"][k] = v.clone();
            }
            m
        };
        let roots = json!({ "roots": { "listChanged": true } });
        // An absolute path needs nothing.
        let mut tb = Files::default();
        let r = handle(&call("/abs/a.json", roots.clone(), json!({})), &mut tb, &info()).unwrap();
        assert_eq!(r.message["result"]["resultType"], "complete");
        assert_eq!(r.message["result"]["content"][0]["text"], "/abs/a.json");
        // A relative one: the roots first, then the call again with them.
        let r = handle(&call("a.json", roots.clone(), json!({})), &mut tb, &info()).unwrap();
        let res = &r.message["result"];
        assert_eq!(res["resultType"], "input_required");
        assert_eq!(res["inputRequests"]["roots"]["method"], "roots/list");
        let state = res["requestState"].clone();
        let again = json!({ "inputResponses": { "roots": { "roots": [{ "uri": "file:///work/film" }] } },
                            "requestState": state });
        let r = handle(&call("a.json", roots.clone(), again), &mut tb, &info()).unwrap();
        assert_eq!(r.message["result"]["resultType"], "complete");
        assert_eq!(r.message["result"]["content"][0]["text"], "/work/film/a.json");
        // Kept for later calls.
        let r = handle(&call("b.json", roots.clone(), json!({})), &mut tb, &info()).unwrap();
        assert_eq!(r.message["result"]["content"][0]["text"], "/work/film/b.json");
        // A client without roots: the call runs as it is.
        let mut tb = Files::default();
        let r = handle(&call("a.json", json!({}), json!({})), &mut tb, &info()).unwrap();
        assert_eq!(r.message["result"]["content"][0]["text"], "a.json");
        // Called again without them: not asked a second time.
        let mut tb = Files::default();
        let r = handle(&call("a.json", roots.clone(), json!({})), &mut tb, &info()).unwrap();
        let state = r.message["result"]["requestState"].clone();
        let r = handle(
            &call("a.json", roots, json!({ "requestState": state })),
            &mut tb,
            &info(),
        )
        .unwrap();
        assert_eq!(r.message["result"]["resultType"], "complete");
        assert_eq!(r.message["result"]["content"][0]["text"], "a.json");
    }

    fn modern(method: &str, params: Value) -> Value {
        let mut p = params;
        p["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        });
        json!({ "jsonrpc": "2.0", "id": "x", "method": method, "params": p })
    }

    #[test]
    fn the_stateless_era() {
        let r = handle(&modern("server/discover", json!({})), &mut Echo, &info()).unwrap();
        assert_eq!(r.status, 200);
        let res = &r.message["result"];
        assert_eq!(res["resultType"], "complete");
        assert_eq!(res["supportedVersions"][0], "2026-07-28");
        assert!(res["ttlMs"].is_u64() && res["cacheScope"] == "public");
        let r = handle(&modern("tools/list", json!({})), &mut Echo, &info()).unwrap();
        assert_eq!(r.message["result"]["tools"][0]["name"], "echo");
        assert!(r.message["result"]["ttlMs"].is_u64());
        let r = handle(
            &modern("tools/call", json!({ "name": "echo", "arguments": {} })),
            &mut Echo,
            &info(),
        )
        .unwrap();
        assert_eq!(r.message["result"]["resultType"], "complete");
        // Unknown methods are 404; an unsupported version names what is.
        let r = handle(&modern("initialize", json!({})), &mut Echo, &info()).unwrap();
        assert_eq!((r.status, r.message["error"]["code"].as_i64()), (404, Some(-32601)));
        let mut old = modern("tools/list", json!({}));
        old["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = json!("2027-01-01");
        let r = handle(&old, &mut Echo, &info()).unwrap();
        assert_eq!((r.status, r.message["error"]["code"].as_i64()), (400, Some(-32022)));
        assert_eq!(r.message["error"]["data"]["requested"], "2027-01-01");
        // Missing capabilities are malformed.
        let mut bare = modern("tools/list", json!({}));
        bare["params"]["_meta"]
            .as_object_mut()
            .unwrap()
            .remove("io.modelcontextprotocol/clientCapabilities");
        assert_eq!(
            handle(&bare, &mut Echo, &info()).unwrap().message["error"]["code"],
            -32602
        );
    }

    /// A server that doesn't serve the skill.
    struct NoSkill;
    impl Toolbox for NoSkill {
        fn tools(&self) -> Value {
            Echo.tools()
        }
        fn call(&mut self, name: &str, args: &Value) -> Result<Value, String> {
            Echo.call(name, args)
        }
        fn skills(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_skill_over_the_stateless_era() {
        let ask =
            |tb: &mut dyn Toolbox, method: &str, params: Value| handle(&modern(method, params), tb, &info()).unwrap();
        let r = ask(&mut Echo, "server/discover", json!({}));
        let res = &r.message["result"];
        assert_eq!(res["capabilities"]["resources"], json!({}));
        assert_eq!(
            res["capabilities"]["extensions"]["io.modelcontextprotocol/skills"],
            json!({})
        );
        assert!(res["instructions"].as_str().unwrap().ends_with(skills::POINTER));
        let r = ask(&mut Echo, "skills/list", json!({}));
        let res = &r.message["result"];
        assert_eq!(res["resultType"], "complete");
        assert!(res["ttlMs"].is_u64() && res["cacheScope"] == "public");
        assert_eq!(res["skills"][0]["uri"], "skill://ultrafast/SKILL.md");
        assert_eq!(res["skills"][0]["frontmatter"]["name"], "ultrafast");
        let entry = res["skills"][0].clone();
        let r = ask(&mut Echo, "skills/get", json!({ "uri": "skill://ultrafast/SKILL.md" }));
        assert_eq!(r.message["result"]["skill"], entry);
        assert!(r.message["result"]["ttlMs"].is_u64());
        let r = ask(&mut Echo, "skills/get", json!({ "uri": "skill://nope/SKILL.md" }));
        assert_eq!((r.status, r.message["error"]["code"].as_i64()), (400, Some(-32602)));
        // Every file the entry lists reads back as the size it gives.
        let r = ask(&mut Echo, "resources/list", json!({}));
        let listed = r.message["result"]["resources"].as_array().unwrap().clone();
        assert_eq!(listed.len(), entry["resources"].as_array().unwrap().len());
        for (file, res) in entry["resources"].as_array().unwrap().iter().zip(&listed) {
            assert_eq!(file["uri"], res["uri"]);
            let r = ask(&mut Echo, "resources/read", json!({ "uri": file["uri"] }));
            let result = &r.message["result"];
            assert_eq!(result["resultType"], "complete");
            assert!(result["ttlMs"].is_u64());
            let c = &result["contents"][0];
            assert_eq!(c["uri"], file["uri"]);
            assert_eq!(c["mimeType"], res["mimeType"]);
            assert_eq!(c["text"].as_str().unwrap().len() as u64, file["size"].as_u64().unwrap());
        }
        let r = ask(
            &mut Echo,
            "resources/read",
            json!({ "uri": "skill://ultrafast/missing.md" }),
        );
        assert_eq!((r.status, r.message["error"]["code"].as_i64()), (400, Some(-32602)));
        // Turned off: none of it, and unknown methods for the extension's.
        let r = ask(&mut NoSkill, "server/discover", json!({}));
        let res = &r.message["result"];
        assert_eq!(res["capabilities"], json!({ "tools": {} }));
        assert_eq!(res["instructions"], "test");
        let r = ask(&mut NoSkill, "resources/list", json!({}));
        assert_eq!(r.message["result"]["resources"], json!([]));
        let r = ask(
            &mut NoSkill,
            "resources/read",
            json!({ "uri": "skill://ultrafast/SKILL.md" }),
        );
        assert_eq!(r.message["error"]["code"], -32602);
        for m in ["skills/list", "skills/get"] {
            let r = ask(&mut NoSkill, m, json!({ "uri": "skill://ultrafast/SKILL.md" }));
            assert_eq!((r.status, r.message["error"]["code"].as_i64()), (404, Some(-32601)));
        }
    }

    #[test]
    fn the_skill_over_initialize_sessions() {
        let ask = |tb: &mut dyn Toolbox, method: &str, params: Value| {
            handle(
                &json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }),
                tb,
                &info(),
            )
            .unwrap()
            .message
        };
        let init = json!({ "protocolVersion": "2025-11-25", "capabilities": {} });
        let r = ask(&mut Echo, "initialize", init.clone());
        let caps = &r["result"]["capabilities"];
        assert_eq!(caps["tools"]["listChanged"], false);
        assert_eq!(caps["resources"], json!({}));
        assert_eq!(caps["extensions"]["io.modelcontextprotocol/skills"], json!({}));
        assert!(r["result"]["instructions"].as_str().unwrap().ends_with(skills::POINTER));
        let r = ask(&mut Echo, "resources/list", json!({}));
        assert_eq!(r["result"]["resources"][0]["uri"], "skill://ultrafast/SKILL.md");
        assert!(r["result"].get("ttlMs").is_none());
        let r = ask(
            &mut Echo,
            "resources/read",
            json!({ "uri": "skill://ultrafast/SKILL.md" }),
        );
        assert!(
            r["result"]["contents"][0]["text"]
                .as_str()
                .unwrap()
                .starts_with("---\nname: ultrafast\n")
        );
        let r = ask(
            &mut Echo,
            "resources/read",
            json!({ "uri": "skill://ultrafast/missing.md" }),
        );
        assert_eq!(r["error"]["code"], -32002);
        let r = ask(&mut Echo, "skills/list", json!({}));
        assert_eq!(r["result"]["skills"][0]["uri"], "skill://ultrafast/SKILL.md");
        let r = ask(&mut Echo, "skills/get", json!({ "uri": "skill://ultrafast/SKILL.md" }));
        assert_eq!(r["result"]["skill"]["uri"], "skill://ultrafast/SKILL.md");
        // Turned off.
        let r = ask(&mut NoSkill, "initialize", init);
        assert_eq!(
            r["result"]["capabilities"],
            json!({ "tools": { "listChanged": false } })
        );
        assert_eq!(r["result"]["instructions"], "test");
        assert_eq!(
            ask(&mut NoSkill, "resources/list", json!({}))["result"]["resources"],
            json!([])
        );
        assert_eq!(ask(&mut NoSkill, "skills/list", json!({}))["error"]["code"], -32601);
    }
}
