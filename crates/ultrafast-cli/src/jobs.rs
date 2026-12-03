//! Jobs: commands that run on their own, so nobody has to sit and wait for
//! them. `--background` starts a command apart from this terminal and
//! returns at once; `uf wait` says how far a job is and returns when it is
//! done, or after a while; `uf stop` stops one; `uf jobs` lists them. An
//! export that takes longer than a moment is one too, wherever it runs, so
//! that its progress can be seen from anywhere.
//!
//! A job is a folder in ultrafast's cache: what was run (`job.json`), how
//! far it is (`progress.json`), what it said (`log.txt`, in the background)
//! and how it ended (`ended.json`). Its process holds a lock there for as
//! long as it runs, so a job that was killed is seen to be gone.
//!
//! In the background a keeper (this program again, doing next to nothing)
//! stands by the command. It records how the command ended, and starts an
//! export that crashed again, which goes on from the frames it had.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{File, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The exit code of `uf wait` while the job still runs (sysexits' "try
/// again").
pub const STILL_RUNNING: i32 = 75;

/// How long `uf wait` waits at most unless it is asked to: an agent's saved
/// history lasts five minutes, and this leaves it time to think.
pub const WAIT: Duration = Duration::from_secs(200);

/// Jobs remembered after they end, and for how long.
const REMEMBERED: usize = 100;
const DAYS: u64 = 7;

/// How often a crashed export is started again, as long as it gets further
/// each time.
const AGAIN: u32 = 5;

/// What was run.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct What {
    args: Vec<String>,
    /// The folder it runs in.
    dir: PathBuf,
    /// The files it was given, in full: a job can be asked for by one.
    files: Vec<PathBuf>,
    /// The file it writes: no two jobs write the same one at once.
    output: Option<PathBuf>,
    /// When it started (seconds since 1970).
    started: u64,
    background: bool,
}

/// How far a job is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    /// Frames done, of how many.
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    /// Frames a second, lately.
    #[serde(default)]
    pub rate: f64,
    /// What it is doing while it makes no frames (waiting for the GPU).
    #[serde(default)]
    pub note: String,
}

impl Progress {
    /// `12840/32400 frames, 61 a second, 5 min 20 s left`.
    pub fn text(&self) -> String {
        if self.total == 0 {
            return self.note.clone();
        }
        let mut s = format!("{}/{} frames", self.done, self.total);
        if self.rate > 0.0 && self.done < self.total {
            let left = (self.total - self.done) as f64 / self.rate;
            let rate = match self.rate {
                r if r < 9.95 => format!("{r:.1}"),
                r => format!("{r:.0}"),
            };
            s += &format!(", {rate} a second, {} left", spoken(left));
        }
        if !self.note.is_empty() {
            s += &format!(" ({})", self.note);
        }
        s
    }
}

/// How a job ended.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ended {
    /// Its exit code, if it got to say one.
    pub code: Option<i32>,
    /// The signal that ended it.
    #[serde(default)]
    pub signal: Option<i32>,
    /// When (seconds since 1970).
    pub at: u64,
}

impl Ended {
    fn of(status: ExitStatus) -> Ended {
        Ended {
            code: status.code(),
            signal: signal_of(status),
            at: now(),
        }
    }

    /// The exit code to pass on.
    pub fn exit(&self) -> i32 {
        self.code.unwrap_or(128 + self.signal.unwrap_or(1))
    }
}

/// How a job stands.
#[derive(Debug, Clone)]
pub enum State {
    Running(Progress),
    Ended(Ended),
    /// Gone without a word: killed, or the computer stopped.
    Gone(Progress),
}

/// A job's folder, and what was run.
#[derive(Debug, Clone)]
pub struct Job {
    pub number: u64,
    folder: PathBuf,
    what: What,
}

impl Job {
    fn create(args: &[String], files: Vec<PathBuf>, output: Option<PathBuf>, background: bool) -> Result<Job> {
        let root = root().context("there is no cache folder to keep a job in (set ULTRAFAST_CACHE_DIR)")?;
        std::fs::create_dir_all(&root).with_context(|| root.display().to_string())?;
        tidy();
        let what = What {
            args: args.to_vec(),
            dir: std::env::current_dir().context("the working folder")?,
            files,
            output,
            started: now(),
            background,
        };
        let mut number = numbers(&root).max().unwrap_or(0) + 1;
        let folder = loop {
            let folder = root.join(number.to_string());
            match std::fs::create_dir(&folder) {
                Ok(()) => break folder,
                // (Another was started just now.)
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => number += 1,
                Err(e) => return Err(e).with_context(|| folder.display().to_string()),
            }
        };
        write_json(&folder.join("job.json"), &what)?;
        Ok(Job { number, folder, what })
    }

    fn open(folder: &Path) -> Option<Job> {
        Some(Job {
            number: folder.file_name()?.to_str()?.parse().ok()?,
            folder: folder.to_path_buf(),
            what: read_json(&folder.join("job.json"))?,
        })
    }

    /// Holds the job: it counts as running while the file stays open.
    fn hold(&self) -> Option<File> {
        let f = File::create(self.folder.join("lock")).ok()?;
        match f.try_lock() {
            Ok(()) | Err(TryLockError::Error(_)) => Some(f),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn held(&self) -> bool {
        match File::open(self.folder.join("lock")).map(|f| f.try_lock_shared()) {
            Ok(Ok(())) => false,
            Ok(Err(TryLockError::WouldBlock)) => true,
            // A file system without locks: as far as its files say.
            Ok(Err(TryLockError::Error(_))) => true,
            // Nothing holds it yet.
            Err(_) => now().saturating_sub(self.what.started) < 5,
        }
    }

    pub fn state(&self) -> State {
        // (Held first: it ends, and then lets go.)
        let held = self.held();
        match read_json::<Ended>(&self.folder.join("ended.json")) {
            Some(e) => State::Ended(e),
            None if held => State::Running(self.progress()),
            None => match read_json::<Ended>(&self.folder.join("ended.json")) {
                Some(e) => State::Ended(e),
                None => State::Gone(self.progress()),
            },
        }
    }

    fn progress(&self) -> Progress {
        read_json(&self.folder.join("progress.json")).unwrap_or_default()
    }

    /// Waits until it has ended, `most` at most; `tick` is told how far it
    /// is on the way.
    pub fn wait(&self, most: Duration, mut tick: impl FnMut(&Progress)) -> State {
        let t0 = Instant::now();
        loop {
            match self.state() {
                State::Running(p) if t0.elapsed() < most => tick(&p),
                state => return state,
            }
            std::thread::sleep(Duration::from_millis(200).min(most));
        }
    }

    /// Somebody has been told how it ended.
    fn mark_told(&self) {
        let _ = File::create(self.folder.join("told"));
    }

    pub fn is_told(&self) -> bool {
        self.folder.join("told").exists()
    }

    /// Whether it runs the command `args`.
    pub fn runs(&self, args: &[String]) -> bool {
        self.what.args == args
    }

    /// Whether `file` was written since it started.
    pub fn is_older_than(&self, file: &Path) -> bool {
        let written = std::fs::metadata(file).and_then(|m| m.modified()).ok();
        written
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .is_some_and(|t| t.as_secs() > self.what.started)
    }

    /// What it said (in the background), but for how far it was on the way.
    pub fn said(&self) -> Vec<String> {
        let log = std::fs::read(self.folder.join("log.txt")).unwrap_or_default();
        String::from_utf8_lossy(&log)
            .lines()
            .filter(|l| !is_progress(l))
            .map(str::to_string)
            .collect()
    }

    /// The command, short: the file names without their folders.
    fn command(&self) -> String {
        let short = |a: &String| match Path::new(a).file_name() {
            Some(n) if a.contains('/') && !a.contains(' ') => n.to_string_lossy().into_owned(),
            _ => a.clone(),
        };
        let mut s = self.what.args.iter().map(short).collect::<Vec<_>>().join(" ");
        if s.chars().count() > 90 {
            s = s.chars().take(89).collect::<String>() + "…";
        }
        s
    }

    /// What it writes, or else what it runs.
    fn name(&self) -> String {
        let out = self.what.output.as_ref().and_then(|o| o.file_name());
        out.map_or_else(|| self.command(), |n| n.to_string_lossy().into_owned())
    }

    fn is_export(&self) -> bool {
        self.what.args.first().is_some_and(|a| a == "export" || a == "preview")
    }

    /// How it stands in a few lines, and the exit code that says so.
    pub fn report(&self, state: &State) -> (String, i32) {
        let n = self.number;
        let keeps = if self.is_export() { " and keeps its frames" } else { "" };
        self.report_with(
            state,
            &format!("Still running: `uf wait {n}` goes on waiting, `uf stop {n}` stops it{keeps}."),
        )
    }

    /// [`Job::report`], with what to do about one that still runs.
    pub fn report_with(&self, state: &State, more: &str) -> (String, i32) {
        let ran = |until: u64| spoken(until.saturating_sub(self.what.started) as f64);
        let n = self.number;
        match state {
            State::Running(p) => {
                let far = match p.text() {
                    t if t.is_empty() => format!("running for {}", ran(now())),
                    t => t,
                };
                (format!("job {n}, {}: {far}\n{more}", self.name()), STILL_RUNNING)
            }
            State::Ended(e) => {
                self.mark_told();
                let mut said = self.said();
                said.retain(|l| !is_timing(l));
                let most = if e.exit() == 0 { 40 } else { 20 };
                if said.len() > most {
                    let left = said.len() - most;
                    said.drain(..left);
                }
                let how = match (e.code, e.signal) {
                    (Some(0), _) => format!("done in {}", ran(e.at)),
                    // (Ended by Ctrl-C, a closed terminal or pipe, or `uf stop`.)
                    (Some(129 | 130 | 141 | 143), _) | (None, None) => format!("stopped after {}", ran(e.at)),
                    (Some(c), _) => format!("failed after {} (exit code {c})", ran(e.at)),
                    (None, Some(s)) => format!("ended by signal {s} after {}", ran(e.at)),
                };
                said.insert(0, format!("job {n}, {}: {how}", self.name()));
                if e.exit() != 0 && self.is_export() {
                    said.push("The same command goes on from the frames it has.".into());
                }
                (said.join("\n"), e.exit())
            }
            State::Gone(p) => {
                self.mark_told();
                let far = match p.text() {
                    t if t.is_empty() => String::new(),
                    t => format!(", at {t}"),
                };
                let mut s = format!(
                    "job {n}, {}: gone without a word{far} (killed, or the computer stopped)",
                    self.name()
                );
                if self.is_export() {
                    s += "\nThe same command goes on from the frames it has.";
                }
                (s, 1)
            }
        }
    }

    /// Asks it to stop, and waits a little until it has.
    pub fn stop(&self) -> Result<State> {
        if let State::Running(_) = self.state() {
            let process: u32 = std::fs::read_to_string(self.folder.join("process"))
                .ok()
                .and_then(|p| p.trim().parse().ok())
                .context("it is only just starting: try again")?;
            end_process(process)?;
        }
        Ok(self.wait(Duration::from_secs(15), |_| ()))
    }
}

/// The folder jobs are kept in.
fn root() -> Option<PathBuf> {
    ultrafast_live::cache_dir("jobs")
}

fn numbers(root: &Path) -> impl Iterator<Item = u64> + use<> {
    std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|f| f.file_name().to_str()?.parse().ok())
}

/// Every job remembered, the newest first.
pub fn all() -> Vec<Job> {
    let Some(root) = root() else { return Vec::new() };
    let mut numbers: Vec<u64> = numbers(&root).collect();
    numbers.sort_unstable_by_key(|n| std::cmp::Reverse(*n));
    numbers
        .iter()
        .filter_map(|n| Job::open(&root.join(n.to_string())))
        .collect()
}

/// Forgets old jobs.
fn tidy() {
    for (i, job) in all().into_iter().enumerate() {
        let old = i >= REMEMBERED || now().saturating_sub(job.what.started) > DAYS * 86_400;
        if old && !matches!(job.state(), State::Running(_)) {
            let _ = std::fs::remove_dir_all(&job.folder);
        }
    }
}

/// The job `what` asks for: by its number, or by a file it was given.
pub fn find(what: &str) -> Result<Job> {
    let jobs = all();
    if let Ok(n) = what.parse::<u64>()
        && let Some(job) = jobs.iter().find(|j| j.number == n)
    {
        return Ok(job.clone());
    }
    let path = full(Path::new(what));
    let by = |j: &&Job| j.what.output.as_ref() == Some(&path);
    let found = jobs.iter().find(by);
    match found.or_else(|| jobs.iter().find(|j| j.what.files.contains(&path))) {
        Some(job) => Ok(job.clone()),
        None => bail!("no job {what} (`uf jobs` lists them)"),
    }
}

/// The job meant when none is named: the newest that runs, else the newest.
fn latest() -> Result<Job> {
    let jobs = all();
    let running = jobs.iter().find(|j| matches!(j.state(), State::Running(_)));
    running
        .or(jobs.first())
        .cloned()
        .context("there are no jobs (`--background` on a command that renders starts one)")
}

/// A path as jobs know it: absolute, its folder without links.
pub fn full(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    match (abs.parent().map(std::fs::canonicalize), abs.file_name()) {
        (Some(Ok(dir)), Some(name)) => dir.join(name),
        _ => abs,
    }
}

/// Starts the command `args` on its own.
pub fn start(args: &[String], files: &[PathBuf], output: Option<&Path>) -> Result<Job> {
    let output = output.map(full);
    if let Some(out) = &output {
        alone(out)?;
    }
    let job = Job::create(args, files.iter().map(|f| full(f)).collect(), output, true)?;
    let mut c = Command::new(std::env::current_exe().context("this program")?);
    c.arg("keep-job")
        .arg(&job.folder)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // Out of this terminal's and this shell's reach.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: async-signal-safe.
        unsafe {
            c.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        c.creation_flags(0x8 | 0x200);
    }
    let mut keeper = c.spawn().context("cannot start the job")?;
    // (Nobody else takes note of its end in a server that lives on.)
    std::thread::spawn(move || {
        let _ = keeper.wait();
    });
    Ok(job)
}

/// The last job that wrote `out`, or is writing it.
pub fn last_to(out: &Path) -> Option<Job> {
    let out = full(out);
    all().into_iter().find(|j| j.what.output.as_ref() == Some(&out))
}

/// The job that is writing `out`.
fn writing(out: &Path) -> Option<Job> {
    all()
        .into_iter()
        .find(|j| j.what.output.as_deref() == Some(out) && matches!(j.state(), State::Running(_)))
}

/// That no job is writing `out`.
fn alone(out: &Path) -> Result<()> {
    match writing(out) {
        Some(j) => bail!(
            "job {n} is writing {} already (`uf wait {n}` says how far it is, `uf stop {n}` stops it)",
            out.display(),
            n = j.number
        ),
        None => Ok(()),
    }
}

/// `--background`: starts the command and returns once it is on its way, or
/// has ended already.
pub fn background(args: &[String], files: &[PathBuf], output: Option<&Path>) -> Result<i32> {
    let args: Vec<String> = args.iter().filter(|a| *a != "--background").cloned().collect();
    let job = start(&args, files, output)?;
    // What is wrong with the command shows at once.
    let t0 = Instant::now();
    let state = loop {
        match job.state() {
            State::Running(p) if p.done == 0 && p.note.is_empty() && t0.elapsed() < Duration::from_secs(3) => {}
            state => break state,
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if let State::Running(p) = &state {
        let n = job.number;
        let far = match p.text() {
            t if t.is_empty() => String::new(),
            t => format!(" ({t})"),
        };
        println!("job {n} is on its way{far}: {}", job.command());
        println!(
            "`uf wait {n}` says how far it is and returns when it is done, or after {} s; `uf stop {n}` stops it.",
            WAIT.as_secs()
        );
        return Ok(0);
    }
    let (text, code) = job.report(&state);
    println!("{text}");
    Ok(code)
}

/// `keep-job FOLDER`, what `--background` starts: see the top.
pub fn keep(folder: &Path) -> Result<()> {
    let job = Job::open(folder).context("not a job")?;
    let _held = job.hold().context("the job runs already")?;
    let mut log = File::options().create(true).append(true).open(folder.join("log.txt"))?;
    let exe = std::env::current_exe()?;
    let mut again = 0;
    let ended = loop {
        let before = job.progress().done;
        let started = Command::new(&exe)
            .args(&job.what.args)
            .arg("--job")
            .arg(folder)
            .current_dir(&job.what.dir)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log.try_clone()?)
            .spawn();
        let mut child = match started {
            Ok(c) => c,
            Err(e) => {
                let _ = writeln!(log, "cannot start {}: {e}", exe.display());
                break Ended {
                    code: Some(1),
                    signal: None,
                    at: now(),
                };
            }
        };
        std::fs::write(folder.join("process"), child.id().to_string())?;
        let status = child.wait()?;
        if let Some(signal) = signal_of(status).filter(|s| is_crash(*s))
            && job.is_export()
            && again < AGAIN
            && job.progress().done > before
        {
            again += 1;
            let _ = writeln!(
                log,
                "ultrafast: the export crashed (signal {signal}); it was started again and goes on from the frames it had"
            );
            continue;
        }
        break Ended::of(status);
    };
    write_json(&folder.join("ended.json"), &ended)
}

/// The job this process is, or is the command of.
struct Mine {
    folder: PathBuf,
    /// Held by this process itself (None: its keeper holds it).
    held: Option<File>,
    progress: Progress,
}

static MINE: Mutex<Option<Mine>> = Mutex::new(None);

fn mine() -> std::sync::MutexGuard<'static, Option<Mine>> {
    MINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// This process is the command of the job in `folder`.
pub fn be(folder: &Path) {
    *mine() = Some(Mine {
        folder: folder.to_path_buf(),
        held: None,
        progress: Progress::default(),
    });
}

/// An export started here becomes a job once it has run for a moment.
pub struct Watched {
    args: Vec<String>,
    files: Vec<PathBuf>,
    output: PathBuf,
    since: Instant,
    rate: Rate,
    over: bool,
}

impl Watched {
    const AFTER: Duration = Duration::from_secs(10);

    /// `args`: the command that writes `output`. Refused while another job
    /// writes it.
    pub fn new(args: &[String], doc: &Path, output: &Path) -> Result<Watched> {
        let output = full(output);
        if mine().is_none() {
            alone(&output)?;
        }
        Ok(Watched {
            args: args.to_vec(),
            files: vec![full(doc)],
            output,
            since: Instant::now(),
            rate: Rate::default(),
            over: false,
        })
    }

    /// How far it is. Returns that with how fast it goes.
    pub fn progress(&mut self, done: u64, total: u64) -> Progress {
        let rate = self.rate.at(Instant::now(), done);
        let p = Progress {
            done,
            total,
            rate,
            note: String::new(),
        };
        let mut m = mine();
        if m.is_none() && !self.over && self.since.elapsed() > Self::AFTER {
            // (Once: a cache that can't be written to stays that way.)
            self.over = true;
            *m = self.become_job();
        }
        if let Some(m) = &mut *m {
            m.progress = p.clone();
            let _ = write_json(&m.folder.join("progress.json"), &p);
        }
        p
    }

    fn become_job(&self) -> Option<Mine> {
        let job = Job::create(&self.args, self.files.clone(), Some(self.output.clone()), false).ok()?;
        let held = job.hold();
        std::fs::write(job.folder.join("process"), std::process::id().to_string()).ok()?;
        Some(Mine {
            folder: job.folder,
            held: Some(held?),
            progress: Progress::default(),
        })
    }
}

/// What this process's job is doing while it makes no frames.
pub fn note(text: &str) {
    if let Some(m) = &mut *mine() {
        m.progress.note = text.to_string();
        let _ = write_json(&m.folder.join("progress.json"), &m.progress);
    }
}

/// This process's own job has ended with the exit code `code`. (A keeper
/// sees to its command's.)
pub fn end(code: i32) {
    if let Some(m) = mine().take()
        && m.held.is_some()
    {
        let ended = Ended {
            code: Some(code),
            signal: None,
            at: now(),
        };
        let _ = write_json(&m.folder.join("ended.json"), &ended);
    }
}

/// How fast frames have come lately.
#[derive(Debug, Default)]
struct Rate {
    seen: VecDeque<(Instant, u64)>,
}

impl Rate {
    const OVER: Duration = Duration::from_secs(20);

    /// Frames a second at `now`, with `done` made.
    fn at(&mut self, now: Instant, done: u64) -> f64 {
        // (A part that was lost counts down.)
        if self.seen.back().is_some_and(|(_, n)| *n > done) {
            self.seen.clear();
        }
        self.seen.push_back((now, done));
        while self.seen.len() > 2 && now - self.seen[1].0 >= Self::OVER {
            self.seen.pop_front();
        }
        let (t, n) = self.seen[0];
        match (now - t).as_secs_f64() {
            s if s > 0.5 => (done - n) as f64 / s,
            _ => 0.0,
        }
    }
}

/// `uf wait`.
pub fn wait(what: &[String], most: Duration) -> Result<i32> {
    let jobs = match what {
        [] => vec![latest()?],
        names => names.iter().map(|n| find(n)).collect::<Result<_>>()?,
    };
    let live = std::io::IsTerminal::is_terminal(&std::io::stderr());
    let t0 = Instant::now();
    let mut code = 0;
    for job in jobs {
        let mut last = Instant::now();
        let state = job.wait(most.saturating_sub(t0.elapsed()), |p| {
            if live && last.elapsed() > Duration::from_secs(1) {
                last = Instant::now();
                crate::say(&format!("  {}", p.text()));
            }
        });
        let (text, its) = job.report(&state);
        println!("{text}");
        // One that still runs is what there is to wait for.
        code = match (code, its) {
            (STILL_RUNNING, _) | (_, STILL_RUNNING) => STILL_RUNNING,
            (0, c) => c,
            (c, _) => c,
        };
    }
    Ok(code)
}

/// `uf stop`.
pub fn stop(what: &[String]) -> Result<i32> {
    let jobs = match what {
        [] => bail!("which job? (`uf jobs` lists them)"),
        names => names.iter().map(|n| find(n)).collect::<Result<Vec<_>>>()?,
    };
    let mut code = 0;
    for job in jobs {
        match job.state() {
            State::Running(p) => {
                let n = job.number;
                match job.stop()? {
                    State::Running(_) => {
                        println!("job {n}, {}: told to stop, and still at it", job.name());
                        code = STILL_RUNNING;
                    }
                    _ => {
                        let far = match p.text() {
                            t if t.is_empty() => String::new(),
                            t => format!(" at {t}"),
                        };
                        println!("job {n}, {}: stopped{far}", job.name());
                        if job.is_export() {
                            println!("The same command goes on from the frames it has.");
                        }
                    }
                }
            }
            state => println!("{}", job.report(&state).0),
        }
    }
    Ok(code)
}

/// `uf jobs`.
pub fn list() {
    /// Jobs that have ended are shown up to this many.
    const PAST: usize = 5;
    let (mut lines, mut past) = (Vec::new(), 0);
    for job in all() {
        let how = match job.state() {
            State::Running(p) => match p.text() {
                t if t.is_empty() => {
                    format!("running for {}", spoken(now().saturating_sub(job.what.started) as f64))
                }
                t => t,
            },
            _ if past == PAST => continue,
            state => {
                past += 1;
                match state {
                    State::Ended(e) => {
                        let ago = spoken(now().saturating_sub(e.at) as f64);
                        match e.exit() {
                            0 => format!("done {ago} ago"),
                            c => format!("failed {ago} ago (exit code {c})"),
                        }
                    }
                    _ => "gone without a word".into(),
                }
            }
        };
        lines.push(format!("{}: {how}: {}", job.number, job.command()));
    }
    match lines.is_empty() {
        true => println!("no jobs"),
        false => println!("{}", lines.join("\n")),
    }
}

/// Seconds as they are said: `45 s`, `5 min 20 s`, `1 h 12 min`.
pub fn spoken(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => match s % 60 {
            0 => format!("{} min", s / 60),
            r => format!("{} min {r} s", s / 60),
        },
        _ => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// Whether a line an export said is only how far it was.
fn is_progress(line: &str) -> bool {
    let mut words = line.split_whitespace();
    let count = words.next().and_then(|w| w.split_once('/'));
    count.is_some_and(|(a, b)| a.parse::<u64>().is_ok() && b.parse::<u64>().is_ok())
        && words.next().is_some_and(|w| w.starts_with("frames"))
}

/// Whether a line is about the machine, not the film.
fn is_timing(line: &str) -> bool {
    ["per frame: ", "pipelines: ", "peak GPU memory "]
        .iter()
        .any(|s| line.trim_start().starts_with(s))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// (Whole, or as it was: somebody may be reading it.)
fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let new = path.with_extension("new");
    std::fs::write(&new, serde_json::to_vec(value)?).with_context(|| new.display().to_string())?;
    std::fs::rename(&new, path).with_context(|| path.display().to_string())
}

#[cfg(unix)]
fn signal_of(status: ExitStatus) -> Option<i32> {
    std::os::unix::process::ExitStatusExt::signal(&status)
}

#[cfg(not(unix))]
fn signal_of(_status: ExitStatus) -> Option<i32> {
    None
}

/// Whether a signal says the program went wrong, not that somebody ended it.
#[cfg(unix)]
fn is_crash(signal: i32) -> bool {
    [libc::SIGSEGV, libc::SIGBUS, libc::SIGABRT, libc::SIGILL, libc::SIGFPE].contains(&signal)
}

#[cfg(not(unix))]
fn is_crash(_signal: i32) -> bool {
    false
}

#[cfg(unix)]
fn end_process(process: u32) -> Result<()> {
    // SAFETY: plain system call.
    match unsafe { libc::kill(process as i32, libc::SIGTERM) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()).context("cannot stop it"),
    }
}

#[cfg(not(unix))]
fn end_process(process: u32) -> Result<()> {
    let status = Command::new("taskkill")
        .args(["/PID", &process.to_string(), "/F"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("taskkill")?;
    match status.success() {
        true => Ok(()),
        false => bail!("cannot stop it"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_said_as_people_say_them() {
        for (s, said) in [
            (0.2, "0 s"),
            (45.0, "45 s"),
            (60.0, "1 min"),
            (320.4, "5 min 20 s"),
            (4330.0, "1 h 12 min"),
        ] {
            assert_eq!(spoken(s), said);
        }
    }

    #[test]
    fn how_far_it_is_says_how_long_it_takes() {
        let mut p = Progress {
            done: 12_840,
            total: 32_400,
            rate: 61.1,
            note: String::new(),
        };
        assert_eq!(p.text(), "12840/32400 frames, 61 a second, 5 min 20 s left");
        assert!(is_progress(&format!("  {}", p.text())));
        p.rate = 0.25;
        assert_eq!(p.text(), "12840/32400 frames, 0.2 a second, 21 h 44 min left");
        p.done = p.total;
        assert_eq!(p.text(), "32400/32400 frames");
        assert!(!is_progress("exported 32400 frames (3840x2160 @ 60 fps) in 8 s"));
        assert!(!is_progress(
            "ultrafast: 12840 of 32400 frames are there already, from earlier"
        ));
    }

    #[test]
    fn the_rate_is_the_one_of_late() {
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let mut r = Rate::default();
        // 500 frames were there from before.
        assert_eq!(r.at(at(0.0), 500), 0.0);
        for s in 1..=30 {
            r.at(at(s as f64), 500 + 10 * s);
        }
        assert!((r.at(at(31.0), 810) - 10.0).abs() < 0.2);
        // Slower from here on: so it says, soon.
        for s in 32..=60 {
            r.at(at(s as f64), 810 + s - 31);
        }
        assert!((r.at(at(61.0), 840) - 1.0).abs() < 0.2);
        // Frames that were lost start it anew.
        assert_eq!(r.at(at(62.0), 100), 0.0);
        assert!(r.at(at(64.0), 120) > 9.0);
    }
}
