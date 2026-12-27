//! Expressions: a param computed from time, e.g.
//! `{"expr": "540 + 200 * sin(t * 3)"}` or, for vectors,
//! `{"expr": ["540 + 80 * noise(t)", "960"]}`. Parsed once when the
//! document loads (errors point at the expression), evaluated per frame.
//!
//! Variables: `t` (the node's local time, seconds), `pi`, `tau`, `e`, and
//! `@name`: a named cue (see [`crate::cues`]) on the same clock. Inside a
//! component, `$name` is one of its settings (`$at.y` the second number of
//! it), read when an instance gives it a value: numbers, or the name of a
//! place (`cup.lip`), read as where that is.
//! Operators: `+ - * / %`, `^` (power), unary `-`, comparisons `< > <= >=`
//! (1 or 0), parentheses. Functions: sin cos tan asin acos atan atan2 abs
//! sign floor ceil round fract sqrt exp ln log10 pow min max clamp mix
//! smoothstep step saw tri square noise (smooth value noise, about -1..1)
//! hash (0..1) wiggle(freq, amp[, seed]).

use crate::computed::Moments;
use crate::snap::unscoped;
use crate::{Changes, Param, Vals};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq)]
enum Ast {
    Num(f64),
    Var(char),
    /// A cue by name (`@fire`), until flattening reads it.
    Cue(String),
    /// One number of a component's setting (`$open`, `$at.y`), until an
    /// instance's value takes its place.
    Setting(String, usize),
    /// One number of a setting that changes with time.
    Of(Arc<Param>, usize),
    Neg(Box<Ast>),
    Bin(char, Box<Ast>, Box<Ast>),
    Call(Func, Vec<Ast>),
}

/// A function's name, looked up as the expression is parsed.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Func {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Abs,
    Sign,
    Floor,
    Ceil,
    Round,
    Fract,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Pow,
    Min,
    Max,
    Clamp,
    Mix,
    Smoothstep,
    Step,
    Saw,
    Tri,
    Square,
    Noise,
    Hash,
    Wiggle,
}

/// The most arguments a function takes.
const MAX_ARGS: usize = 8;

/// One or more expressions (a vector param has one per component). A
/// malformed expression still loads (so the document opens); it evaluates
/// to 0 and `ultrafast check` reports it.
///
/// Its copies share what it holds: a camera's formula is on every layer it
/// moves.
#[derive(Clone)]
pub struct Expr(Arc<Formula>);

struct Formula {
    src: Vec<String>,
    ast: Vec<Result<Ast, String>>,
    /// A single source string rather than a list.
    scalar: bool,
    /// What it was at the last few moments, if finding that is more work than
    /// looking it up.
    kept: Option<Moments<[f64; KEPT]>>,
}

/// The most numbers a formula may have for what it was to be kept.
const KEPT: usize = 4;
/// So much work (of an operation each) is more than looking it up.
const WORTH: usize = 24;

impl Formula {
    fn new(src: Vec<String>, ast: Vec<Result<Ast, String>>, scalar: bool) -> Formula {
        let mut f = Formula {
            src,
            ast,
            scalar,
            kept: None,
        };
        f.settle();
        f
    }

    /// Nothing is known of what it was: it is another now.
    fn settle(&mut self) {
        let worth = self.ast.len() <= KEPT && self.work().is_some_and(|w| w >= WORTH);
        self.kept = worth.then(Moments::new);
    }

    /// How much work it is; none if it need not be the same at the same time
    /// (a motion that is still being worked out).
    fn work(&self) -> Option<usize> {
        self.ast.iter().flatten().try_fold(0, |n, a| Some(n + a.work()?))
    }

    /// Component `i`.
    fn value(&self, i: usize, t: f64) -> f64 {
        self.ast[i].as_ref().map(|a| eval(a, t)).unwrap_or(0.0)
    }

    /// All of them, if what they were is kept.
    fn known(&self, t: f64) -> Option<[f64; KEPT]> {
        let kept = self.kept.as_ref()?;
        let key = t.to_bits();
        if let Some(v) = kept.get(key) {
            return Some(v);
        }
        let v = std::array::from_fn(|i| match i < self.ast.len() {
            true => self.value(i, t),
            false => 0.0,
        });
        kept.put(key, v);
        Some(v)
    }
}

/// How much work a value a formula reads is: see [`Formula::work`].
fn work(p: &Param) -> Option<usize> {
    match p {
        Param::Number(_) | Param::Vector(_) | Param::Text(_) | Param::Bool(_) => Some(1),
        Param::Animated { .. } => Some(8),
        Param::Expr { expr } => expr.0.work(),
        Param::Outside(o) => Some(1 + work(&o.param)?),
        _ => None,
    }
}

impl Expr {
    fn new(src: Vec<String>, ast: Vec<Result<Ast, String>>, scalar: bool) -> Expr {
        Expr(Arc::new(Formula::new(src, ast, scalar)))
    }

    /// What is written.
    pub fn sources(&self) -> &[String] {
        &self.0.src
    }

    /// Changes it (its copies stay as they are).
    fn edit<T>(&mut self, f: impl FnOnce(&mut Formula) -> T) -> T {
        if Arc::get_mut(&mut self.0).is_none() {
            let of = &*self.0;
            self.0 = Arc::new(Formula {
                src: of.src.clone(),
                ast: of.ast.clone(),
                scalar: of.scalar,
                kept: None,
            });
        }
        let of = Arc::get_mut(&mut self.0).expect("nobody else's");
        let out = f(of);
        of.settle();
        out
    }
}

impl std::fmt::Debug for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Formula { src, ast, scalar, .. } = &*self.0;
        f.debug_struct("Expr")
            .field("src", src)
            .field("ast", ast)
            .field("scalar", scalar)
            .finish()
    }
}

impl PartialEq for Expr {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.0, &o.0) || (self.0.src == o.0.src && self.0.ast == o.0.ast)
    }
}

impl Serialize for Expr {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let Formula { src, scalar, .. } = &*self.0;
        match scalar {
            true => src[0].serialize(s),
            false => src.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Expr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum S {
            One(String),
            Many(Vec<String>),
        }
        let (src, scalar) = match S::deserialize(d)? {
            S::One(s) => (vec![s], true),
            S::Many(v) => (v, false),
        };
        let mut ast: Vec<Result<Ast, String>> = src.iter().map(|s| parse(s)).collect();
        // A vector written as one formula: say how it is written.
        if let [Err(why)] = &mut ast[..]
            && let Some(list) = as_list(&src[0])
        {
            *why = format!(
                "a vector takes a list of formulas, one for each number: {{\"expr\": {}}}",
                serde_json::Value::from(list)
            );
        }
        Ok(Expr::new(src, ast, scalar))
    }
}

/// The formulas of a vector written as one (`"[540 + t, 960]"`, with the
/// brackets or without), when there are two or more and each reads.
fn as_list(s: &str) -> Option<Vec<String>> {
    let s = s.trim();
    let s = s.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(s);
    let mut parts = Vec::new();
    let (mut depth, mut from) = (0i64, 0);
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(s[from..i].trim().to_string());
                from = i + 1;
            }
            _ => {}
        }
    }
    parts.push(s[from..].trim().to_string());
    (parts.len() > 1 && parts.iter().all(|p| parse(p).is_ok())).then_some(parts)
}

impl Expr {
    pub fn eval(&self, t: f64) -> Vec<f64> {
        self.eval_vals(t).to_vec()
    }

    /// Like [`Expr::eval`], without allocating for up to 16 values.
    pub fn eval_vals(&self, t: f64) -> Vals {
        let n = self.0.ast.len();
        match self.0.known(t) {
            Some(v) => Vals::from_slice(&v[..n]),
            None => Vals::from_fn(n, |i| self.0.value(i, t)),
        }
    }

    /// [`Expr::eval`] into `out`, as many values as fit: how many there are.
    pub fn eval_to(&self, t: f64, out: &mut [f64]) -> usize {
        let n = self.0.ast.len();
        match self.0.known(t) {
            Some(v) => out.iter_mut().zip(&v[..n]).for_each(|(o, v)| *o = *v),
            None => (out.iter_mut().take(n).enumerate()).for_each(|(i, o)| *o = self.0.value(i, t)),
        }
        n
    }

    /// Whether it names a cue (`@fire`), itself or in a setting it reads.
    pub fn uses_cues(&self) -> bool {
        let mut found = false;
        self.each(&mut |a| {
            found |= match a {
                Ast::Cue(_) => true,
                Ast::Of(p, _) => p.uses_cues(""),
                _ => false,
            }
        });
        found
    }

    /// The expression with its cues as seconds.
    pub fn bound(&self, time: &mut dyn FnMut(&str) -> f64) -> Expr {
        let mut e = self.clone();
        e.edit(|e| {
            for a in e.ast.iter_mut().flatten() {
                a.each_mut(&mut |a| match a {
                    Ast::Cue(c) => *a = Ast::Num(time(c)),
                    Ast::Of(p, _) => {
                        if let Some(read) = p.with_cues("", time) {
                            *p = Arc::new(read);
                        }
                    }
                    _ => {}
                });
            }
        });
        e
    }

    /// The component's settings it reads (`open` for `$open`).
    pub fn settings(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for a in self.0.ast.iter().flatten() {
            a.each(&mut |a| {
                if let Ast::Setting(name, _) = a
                    && !out.contains(&name.as_str())
                {
                    out.push(name);
                }
            });
        }
        out
    }

    /// The values it has once its settings have theirs: plain numbers when
    /// nothing in it changes with time, else an expression. An error names
    /// the setting that has no value, or one that is no number.
    pub fn with_settings(&self, values: &BTreeMap<String, Param>) -> Result<Param, String> {
        self.with(values, true)
    }

    /// The same, `all` of them (else those without a value stay as they are).
    pub(crate) fn with(&self, values: &BTreeMap<String, Param>, all: bool) -> Result<Param, String> {
        let mut e = self.clone();
        let mut wrong = None;
        let mut given: BTreeMap<String, (&Param, Option<Arc<Param>>)> = BTreeMap::new();
        let mut read = |a: &mut Ast| {
            let Ast::Setting(name, k) = a else { return };
            let Some(v) = values.get(name) else {
                if all {
                    wrong = Some(format!("`${name}` is not defined"));
                }
                return;
            };
            let (_, shared) = given.entry(name.clone()).or_insert((v, None));
            let one = |v: &[f64]| v.get(*k).or(v.last().filter(|_| v.len() == 1)).copied();
            *a = match v {
                Param::Number(n) => Ast::Num(*n),
                Param::Bool(b) => Ast::Num(f64::from(*b)),
                Param::Vector(v) => match one(v) {
                    Some(n) => Ast::Num(n),
                    None => {
                        wrong = Some(format!("`${name}` has {} numbers", v.len()));
                        return;
                    }
                },
                // (The name of a place around the component: where that
                // is, is known once the film is laid out.)
                Param::Text(t) if unscoped(t).is_none() => {
                    wrong = Some(format!("`${name}` is the text \"{t}\", not a number"));
                    return;
                }
                moving => Ast::Of(shared.get_or_insert_with(|| Arc::new(moving.clone())).clone(), *k),
            };
        };
        e.edit(|e| (e.ast.iter_mut().flatten()).for_each(|a| a.each_mut(&mut read)));
        if let Some(why) = wrong {
            return Err(format!("expression `{}`: {why}", self.0.src.join(", ")));
        }
        if e.0.ast.iter().all(|a| a.as_ref().is_ok_and(Ast::is_still)) {
            let v = e.eval(0.0);
            return Ok(match (e.0.scalar, v.as_slice()) {
                (true, [n]) => Param::Number(*n),
                _ => Param::Vector(v),
            });
        }
        if !given.is_empty() {
            let given: BTreeMap<&String, &Param> = given.iter().map(|(k, (v, _))| (k, *v)).collect();
            let given = serde_json::to_string(&given).unwrap_or_default();
            e.told(&format!("with {given}"));
        }
        Ok(Param::Expr { expr: e })
    }

    /// Says in its text what it holds now: the text tells expressions apart.
    pub(crate) fn told(&mut self, what: &str) {
        self.edit(|e| e.src.iter_mut().for_each(|s| *s = format!("{s} {what}")));
    }

    /// When its value changes.
    pub fn changes(&self) -> Changes {
        Changes::of(self.0.ast.iter().flatten().map(Ast::changes))
    }

    /// Calls `f` on the settings' values it holds that change with time.
    pub fn held<'a>(&'a self, f: &mut dyn FnMut(&'a Param)) {
        for a in self.0.ast.iter().flatten() {
            a.each(&mut |a| {
                if let Ast::Of(p, _) = a {
                    f(p);
                }
            });
        }
    }

    pub fn held_mut(&mut self, f: &mut dyn FnMut(&mut Param)) {
        let mut any = false;
        self.held(&mut |_| any = true);
        if !any {
            return;
        }
        self.edit(|e| {
            for a in e.ast.iter_mut().flatten() {
                a.each_mut(&mut |a| {
                    if let Ast::Of(p, _) = a {
                        f(Arc::make_mut(p));
                    }
                });
            }
        });
    }

    fn each<'a>(&'a self, f: &mut dyn FnMut(&'a Ast)) {
        for a in self.0.ast.iter().flatten() {
            a.each(f);
        }
    }

    /// The names of places it reads (`$to.x`, where `to` is `cup.lip`).
    pub fn names(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        self.held(&mut |p| {
            let more = match p {
                Param::Text(s) => vec![s.as_str()],
                Param::Expr { expr } => expr.names(),
                _ => Vec::new(),
            };
            for s in more {
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        });
        out
    }

    /// Reads `at` where it read the place called `name`.
    pub fn place(&mut self, name: &str, at: &Param) {
        let mut any = false;
        self.held_mut(&mut |p| match p {
            Param::Text(s) if s == name => {
                *p = at.clone();
                any = true;
            }
            Param::Expr { expr } if expr.names().contains(&name) => {
                expr.place(name, at);
                any = true;
            }
            _ => {}
        });
        if any {
            let at = serde_json::to_string(at).unwrap_or_default();
            self.told(&format!("at {at}"));
        }
    }

    /// Problems with the expressions, one line each.
    pub fn errors(&self) -> Vec<String> {
        (self.0.src.iter())
            .zip(&self.0.ast)
            .filter_map(|(s, a)| a.as_ref().err().map(|e| format!("expression `{s}`: {e}")))
            .collect()
    }
}

impl Ast {
    fn each<'a>(&'a self, f: &mut dyn FnMut(&'a Ast)) {
        f(self);
        match self {
            Ast::Neg(x) => x.each(f),
            Ast::Bin(_, x, y) => {
                x.each(f);
                y.each(f);
            }
            Ast::Call(_, args) => args.iter().for_each(|x| x.each(f)),
            Ast::Num(_) | Ast::Var(_) | Ast::Cue(_) | Ast::Setting(..) | Ast::Of(..) => {}
        }
    }

    fn each_mut(&mut self, f: &mut dyn FnMut(&mut Ast)) {
        f(self);
        match self {
            Ast::Neg(x) => x.each_mut(f),
            Ast::Bin(_, x, y) => {
                x.each_mut(f);
                y.each_mut(f);
            }
            Ast::Call(_, args) => args.iter_mut().for_each(|x| x.each_mut(f)),
            Ast::Num(_) | Ast::Var(_) | Ast::Cue(_) | Ast::Setting(..) | Ast::Of(..) => {}
        }
    }

    /// How much work it is: see [`Formula::work`].
    fn work(&self) -> Option<usize> {
        Some(match self {
            Ast::Num(_) | Ast::Var(_) | Ast::Cue(_) | Ast::Setting(..) => 1,
            Ast::Of(p, _) => 1 + work(p)?,
            Ast::Neg(x) => 1 + x.work()?,
            Ast::Bin(_, x, y) => 1 + x.work()? + y.work()?,
            Ast::Call(_, args) => args.iter().try_fold(4, |n, a| Some(n + a.work()?))?,
        })
    }

    /// Whether it is the same at any time.
    fn is_still(&self) -> bool {
        let mut still = true;
        self.each(&mut |a| {
            still &= match a {
                Ast::Var(_) | Ast::Cue(_) | Ast::Setting(..) | Ast::Of(..) => false,
                Ast::Call(f, _) => *f != Func::Wiggle,
                _ => true,
            }
        });
        still
    }
}

impl Ast {
    /// When its value changes.
    fn changes(&self) -> Changes {
        let all = |of: &[&Ast]| Changes::of(of.iter().map(|a| a.changes()));
        match self {
            Ast::Num(_) | Ast::Cue(_) | Ast::Setting(..) => Changes::default(),
            Ast::Var(_) => Changes::always(),
            Ast::Of(p, _) => p.changes(),
            Ast::Neg(x) => x.changes(),
            // (A number and nothing more or less: by an amount that is 0, or written
            // so for it to count as moving.)
            Ast::Bin('+' | '-', x, none) if x.is_some() && none.is_none() => Changes::default(),
            Ast::Bin('+', none, x) if x.is_some() && none.is_none() => Changes::default(),
            Ast::Bin(_, x, y) => all(&[x, y]),
            Ast::Call(Func::Wiggle, _) => Changes::always(),
            Ast::Call(_, args) => Changes::of(args.iter().map(Ast::changes)),
        }
    }

    /// Whether it is the same number at any time, and not 0.
    fn is_some(&self) -> bool {
        self.is_still() && eval(self, 0.0) != 0.0
    }

    /// Whether it is 0 at any time (whichever its sign).
    fn is_none(&self) -> bool {
        match self {
            Ast::Num(v) => *v == 0.0,
            Ast::Neg(x) => x.is_none(),
            Ast::Bin('*', x, y) => x.is_none() && y.most().is_finite() || y.is_none() && x.most().is_finite(),
            _ => false,
        }
    }

    /// No less than how far from 0 it is at any time (infinite when that isn't known).
    fn most(&self) -> f64 {
        /// (Seconds: no film is as long.)
        const LONG: f64 = 1e12;
        match self {
            Ast::Num(v) => v.abs(),
            Ast::Var(_) => LONG,
            Ast::Neg(x) => x.most(),
            Ast::Bin('+' | '-', x, y) => x.most() + y.most(),
            Ast::Bin('*', x, y) => x.most() * y.most(),
            Ast::Call(Func::Sin | Func::Cos, args) if args[0].most().is_finite() => 1.0,
            Ast::Call(Func::Abs, args) => args[0].most(),
            _ => f64::INFINITY,
        }
    }
}

/// The most operations and calls an expression may hold, and how deep they
/// may nest: far more than films need, and little enough for any stack.
const MOST: usize = 4000;
const DEEPEST: usize = 100;

struct P<'a> {
    s: &'a [u8],
    i: usize,
    made: usize,
    depth: usize,
}

impl P<'_> {
    /// Counts one more operation.
    fn one_more(&mut self) -> Result<(), String> {
        self.made += 1;
        match self.made > MOST {
            true => Err(format!("too long: more than {MOST} operations")),
            false => Ok(()),
        }
    }
    /// Reads something inside what is being read.
    fn inside(&mut self, read: impl FnOnce(&mut Self) -> Result<Ast, String>) -> Result<Ast, String> {
        self.one_more()?;
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err(format!("nested more than {DEEPEST} deep"));
        }
        let out = read(self);
        self.depth -= 1;
        out
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expr(&mut self) -> Result<Ast, String> {
        self.cmp()
    }
    fn cmp(&mut self) -> Result<Ast, String> {
        let mut a = self.sum()?;
        loop {
            let op = match self.peek() {
                Some(b'<') if self.s.get(self.i + 1) == Some(&b'=') => 'l',
                Some(b'>') if self.s.get(self.i + 1) == Some(&b'=') => 'g',
                Some(b'<') => '<',
                Some(b'>') => '>',
                _ => return Ok(a),
            };
            self.i += if op == 'l' || op == 'g' { 2 } else { 1 };
            self.one_more()?;
            a = Ast::Bin(op, Box::new(a), Box::new(self.sum()?));
        }
    }
    fn sum(&mut self) -> Result<Ast, String> {
        let mut a = self.product()?;
        loop {
            let op = match self.peek() {
                Some(b'+') => '+',
                Some(b'-') => '-',
                _ => return Ok(a),
            };
            self.i += 1;
            self.one_more()?;
            a = Ast::Bin(op, Box::new(a), Box::new(self.product()?));
        }
    }
    fn product(&mut self) -> Result<Ast, String> {
        let mut a = self.unary()?;
        loop {
            let op = match self.peek() {
                Some(b'*') => '*',
                Some(b'/') => '/',
                Some(b'%') => '%',
                _ => return Ok(a),
            };
            self.i += 1;
            self.one_more()?;
            a = Ast::Bin(op, Box::new(a), Box::new(self.unary()?));
        }
    }
    fn unary(&mut self) -> Result<Ast, String> {
        if self.eat(b'-') {
            return Ok(Ast::Neg(Box::new(self.inside(Self::unary)?)));
        }
        if self.eat(b'+') {
            return self.inside(Self::unary);
        }
        self.power()
    }
    fn power(&mut self) -> Result<Ast, String> {
        let base = self.atom()?;
        if self.eat(b'^') {
            // Right-associative, binds tighter than unary minus on the left.
            return Ok(Ast::Bin('^', Box::new(base), Box::new(self.inside(Self::unary)?)));
        }
        Ok(base)
    }
    fn atom(&mut self) -> Result<Ast, String> {
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let e = self.inside(Self::expr)?;
                if !self.eat(b')') {
                    return Err(format!("expected `)` at {}", self.i));
                }
                Ok(e)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_digit() || self.s[self.i] == b'.') {
                    self.i += 1;
                }
                if self.i < self.s.len() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
                    let save = self.i;
                    self.i += 1;
                    if self.i < self.s.len() && (self.s[self.i] == b'-' || self.s[self.i] == b'+') {
                        self.i += 1;
                    }
                    if self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                            self.i += 1;
                        }
                    } else {
                        self.i = save;
                    }
                }
                let txt = std::str::from_utf8(&self.s[start..self.i]).unwrap();
                txt.parse().map(Ast::Num).map_err(|_| format!("bad number `{txt}`"))
            }
            Some(b'@') => {
                let start = self.i;
                self.i += 1;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                match std::str::from_utf8(&self.s[start..self.i]).unwrap() {
                    "@" => Err("`@` takes the name of a cue".into()),
                    name => Ok(Ast::Cue(name.to_string())),
                }
            }
            Some(b'$') => {
                self.i += 1;
                let start = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.i]).unwrap().to_string();
                if name.is_empty() {
                    return Err("`$` takes the name of a setting".into());
                }
                let place = match self.s.get(self.i..self.i + 2) {
                    Some([b'.', c]) => b"xyzw".iter().position(|n| n == c),
                    _ => None,
                };
                if place.is_some() {
                    self.i += 2;
                }
                Ok(Ast::Setting(name, place.unwrap_or(0)))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.i]).unwrap().to_string();
                if self.eat(b'(') {
                    self.one_more()?;
                    let mut args = Vec::new();
                    if !self.eat(b')') {
                        loop {
                            args.push(self.inside(Self::expr)?);
                            if self.eat(b')') {
                                break;
                            }
                            if !self.eat(b',') {
                                return Err(format!("expected `,` or `)` in {name}(...)"));
                            }
                        }
                    }
                    let (f, lo, hi) = func(&name).ok_or_else(|| format!("unknown function `{name}`"))?;
                    if args.len() < lo || args.len() > hi {
                        return Err(format!("`{name}` takes {lo}..{hi} arguments, got {}", args.len()));
                    }
                    return Ok(Ast::Call(f, args));
                }
                match name.as_str() {
                    "t" => Ok(Ast::Var('t')),
                    "pi" => Ok(Ast::Num(std::f64::consts::PI)),
                    "tau" => Ok(Ast::Num(std::f64::consts::TAU)),
                    "e" => Ok(Ast::Num(std::f64::consts::E)),
                    _ => Err(format!("unknown name `{name}` (variables: t, pi, tau, e)")),
                }
            }
            Some(c) => Err(format!("unexpected `{}` at {}", c as char, self.i)),
            None => Err("unexpected end".into()),
        }
    }
}

/// A function by its name, and how many arguments it takes (from, to).
fn func(name: &str) -> Option<(Func, usize, usize)> {
    use Func::*;
    let (f, args) = match name {
        "sin" => (Sin, (1, 1)),
        "cos" => (Cos, (1, 1)),
        "tan" => (Tan, (1, 1)),
        "asin" => (Asin, (1, 1)),
        "acos" => (Acos, (1, 1)),
        "atan" => (Atan, (1, 1)),
        "abs" => (Abs, (1, 1)),
        "sign" => (Sign, (1, 1)),
        "floor" => (Floor, (1, 1)),
        "ceil" => (Ceil, (1, 1)),
        "round" => (Round, (1, 1)),
        "fract" => (Fract, (1, 1)),
        "sqrt" => (Sqrt, (1, 1)),
        "exp" => (Exp, (1, 1)),
        "ln" => (Ln, (1, 1)),
        "log10" => (Log10, (1, 1)),
        "saw" => (Saw, (1, 1)),
        "tri" => (Tri, (1, 1)),
        "square" => (Square, (1, 1)),
        "noise" => (Noise, (1, 2)),
        "hash" => (Hash, (1, 2)),
        "atan2" => (Atan2, (2, 2)),
        "pow" => (Pow, (2, 2)),
        "step" => (Step, (2, 2)),
        "min" => (Min, (2, MAX_ARGS)),
        "max" => (Max, (2, MAX_ARGS)),
        "clamp" => (Clamp, (3, 3)),
        "mix" => (Mix, (3, 3)),
        "smoothstep" => (Smoothstep, (3, 3)),
        "wiggle" => (Wiggle, (2, 3)),
        _ => return None,
    };
    Some((f, args.0, args.1))
}

fn parse(s: &str) -> Result<Ast, String> {
    let mut p = P {
        s: s.as_bytes(),
        i: 0,
        made: 0,
        depth: 0,
    };
    let e = p.expr()?;
    if p.peek().is_some() {
        return Err(format!("unexpected `{}` at {}", p.s[p.i] as char, p.i));
    }
    Ok(e)
}

fn hash(x: f64, seed: f64) -> f64 {
    let v = (x * 127.1 + seed * 311.7).sin() * 43758.5453;
    v - v.floor()
}

/// Smooth value noise in about -1..1.
fn noise(x: f64, seed: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash(i, seed) * 2.0 - 1.0;
    let b = hash(i + 1.0, seed) * 2.0 - 1.0;
    a + (b - a) * u
}

fn eval(a: &Ast, t: f64) -> f64 {
    match a {
        Ast::Num(v) => *v,
        Ast::Var(_) => t,
        Ast::Cue(_) | Ast::Setting(..) => 0.0,
        Ast::Of(p, k) => {
            let v = p.eval_vals(t);
            let v = v.as_deref().unwrap_or(&[]);
            v.get(*k).or(v.last().filter(|_| v.len() == 1)).copied().unwrap_or(0.0)
        }
        Ast::Neg(x) => -eval(x, t),
        Ast::Bin(op, x, y) => {
            let (x, y) = (eval(x, t), eval(y, t));
            match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => x / y,
                '%' => x.rem_euclid(y),
                '^' => x.powf(y),
                '<' => (x < y) as u8 as f64,
                '>' => (x > y) as u8 as f64,
                'l' => (x <= y) as u8 as f64,
                _ => (x >= y) as u8 as f64,
            }
        }
        Ast::Call(f, args) => {
            let mut all = [0.0; MAX_ARGS];
            for (v, a) in all.iter_mut().zip(args) {
                *v = eval(a, t);
            }
            let v = &all[..args.len()];
            let a0 = v[0];
            match f {
                Func::Sin => a0.sin(),
                Func::Cos => a0.cos(),
                Func::Tan => a0.tan(),
                Func::Asin => a0.asin(),
                Func::Acos => a0.acos(),
                Func::Atan => a0.atan(),
                Func::Atan2 => a0.atan2(v[1]),
                Func::Abs => a0.abs(),
                Func::Sign => a0.signum(),
                Func::Floor => a0.floor(),
                Func::Ceil => a0.ceil(),
                Func::Round => a0.round(),
                Func::Fract | Func::Saw => a0 - a0.floor(),
                Func::Sqrt => a0.max(0.0).sqrt(),
                Func::Exp => a0.exp(),
                Func::Ln => a0.ln(),
                Func::Log10 => a0.log10(),
                Func::Pow => a0.powf(v[1]),
                Func::Min => v.iter().cloned().fold(f64::INFINITY, f64::min),
                Func::Max => v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                Func::Clamp => a0.clamp(v[1].min(v[2]), v[2].max(v[1])),
                Func::Mix => a0 + (v[1] - a0) * v[2],
                Func::Smoothstep => {
                    let u = ((v[2] - a0) / (v[1] - a0)).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                }
                Func::Step => (v[1] >= a0) as u8 as f64,
                Func::Tri => 1.0 - (2.0 * (a0 - a0.floor()) - 1.0).abs(),
                Func::Square => {
                    if a0 - a0.floor() < 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                Func::Noise => noise(a0, v.get(1).copied().unwrap_or(0.0)),
                Func::Hash => hash(a0, v.get(1).copied().unwrap_or(0.0)),
                Func::Wiggle => wiggle(t, a0, v[1], v.get(2).copied().unwrap_or(0.0)),
            }
        }
    }
}

/// `wiggle(freq, amp, seed)` at `t`.
pub fn wiggle(t: f64, freq: f64, amp: f64, seed: f64) -> f64 {
    let x = t * freq;
    amp * (noise(x, seed) * 0.7 + noise(x * 2.1, seed + 9.0) * 0.3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(s: &str, t: f64) -> f64 {
        eval(&parse(s).unwrap(), t)
    }

    #[test]
    fn evaluates() {
        assert_eq!(e("1 + 2 * 3", 0.0), 7.0);
        assert_eq!(e("(1 + 2) * 3", 0.0), 9.0);
        assert_eq!(e("-2 ^ 2", 0.0), -4.0);
        assert_eq!(e("2 ^ 3 ^ 2", 0.0), 512.0);
        assert!((e("540 + 200 * sin(t * pi)", 0.5) - 740.0).abs() < 1e-9);
        assert_eq!(e("clamp(t, 0, 1)", 3.0), 1.0);
        assert_eq!(e("max(1, 5, 3)", 0.0), 5.0);
        assert_eq!(e("t > 2", 3.0), 1.0);
        assert_eq!(e("mix(10, 20, 0.25)", 0.0), 12.5);
        assert!(e("noise(t)", 1.3).abs() <= 1.0);
        assert_eq!(e("1e3", 0.0), 1000.0);
        assert!(parse("sin(").is_err());
        assert!(parse("foo(1)").is_err());
        assert!(parse("x + 1").is_err());
        assert!(parse("min(1)").is_err());
    }

    #[test]
    fn expressions_without_end_are_refused() {
        let error = |s: String| match parse(&s) {
            Err(e) => e,
            Ok(_) => panic!("{}", &s[..40]),
        };
        for s in [
            format!("{}1{}", "(".repeat(200_000), ")".repeat(200_000)),
            format!("{}1{}", "sin(".repeat(60_000), ")".repeat(60_000)),
            format!("{}1", "-".repeat(400_000)),
            format!("{}1", "+".repeat(400_000)),
            "2^".repeat(100_000) + "1",
        ] {
            assert!(error(s).contains("nested more than 100 deep"));
        }
        assert!(error(vec!["1"; 400_000].join("+")).contains("more than 4000 operations"));
        assert!(error(vec!["1"; 400_000].join("*")).contains("more than 4000 operations"));
        // What films have (the longest has 188 operations, 12 deep) is fine,
        // and so is what is ten times that.
        let long = vec!["sin(t * 2 + 1)"; 600].join(" + ");
        assert!(parse(&long).is_ok());
        assert!(parse(&format!("{}t{}", "abs(".repeat(90), ")".repeat(90))).is_ok());
    }

    /// A vector written as one formula is told the list it takes.
    #[test]
    fn a_vector_in_one_formula_is_shown_its_list() {
        let x = |json: &str| serde_json::from_str::<Expr>(json).unwrap();
        let said = r#"a vector takes a list of formulas, one for each number: {"expr": ["#;
        let e = x(r#""[540 + 3 * sin(t * 1.3), 900 + 4 * sin(t * 1.7 + 0.5)]""#).errors();
        assert_eq!(
            e,
            [format!(
                "expression `[540 + 3 * sin(t * 1.3), 900 + 4 * sin(t * 1.7 + 0.5)]`: {said}\
                 \"540 + 3 * sin(t * 1.3)\",\"900 + 4 * sin(t * 1.7 + 0.5)\"]}}"
            )]
        );
        // Without the brackets, and with commas inside a call.
        let e = x(r#""min(t, 1) * 10, 960, 2""#).errors();
        assert!(e[0].ends_with(r#"["min(t, 1) * 10","960","2"]}"#), "{e:?}");
        // The list it says reads as it should.
        let list = x(r#"["min(t, 1) * 10", "960", "2"]"#);
        assert!(list.errors().is_empty());
        assert_eq!(list.eval(0.5), [5.0, 960.0, 2.0]);
        // What is wrong in another way is told that.
        assert!(x(r#""[1, sin(]""#).errors()[0].contains("unexpected `[` at 0"));
        assert!(x(r#""1 +""#).errors()[0].contains("unexpected end"));
        assert!(x(r#""[t]""#).errors()[0].contains("unexpected `[` at 0"));
    }

    /// A long formula says the same whichever moments it was asked for before, and
    /// so do its copies, which share it until one of them is changed.
    #[test]
    fn what_a_formula_was_is_kept() {
        let long = r#"["960 + 300 * sin(t * 2 + 1) * exp(0 - t) + noise(t * 3) * 9 + $go * 2", "pow(2, t) * cos(t * 7 + 2) + 3 * wiggle(2, 5) + 1"]"#;
        let x = |json: &str| serde_json::from_str::<Expr>(json).unwrap();
        let go = |to: f64| -> BTreeMap<String, Param> {
            let keys = format!(r#"{{"keys": [[0, 0], [2, {to}]]}}"#);
            [("go".to_string(), serde_json::from_str(&keys).unwrap())].into()
        };
        let with = |e: &Expr, to: f64| match e.with_settings(&go(to)).unwrap() {
            Param::Expr { expr } => expr,
            p => panic!("{p:?}"),
        };
        let e = with(&x(long), 10.0);
        assert!(e.0.kept.is_some() && x(r#""t * 2""#).0.kept.is_none());
        let copy = e.clone();
        assert!(Arc::ptr_eq(&e.0, &copy.0));
        let plain = |e: &Expr, t: f64| [0, 1].map(|i| e.0.value(i, t));
        let mut out = [7.0; 3];
        for k in 0..3000 {
            // (Forth and back, by samples of a frame, and again.)
            let t = f64::from((k * 7) % 100) / 60.0 + f64::from(k % 8) / 960.0;
            let is = plain(&e, t);
            assert_eq!(e.eval(t), is, "at {t}");
            assert_eq!((copy.eval_to(t, &mut out), out), (2, [is[0], is[1], 7.0]), "at {t}");
            assert_eq!((copy.eval_to(t, &mut out[..1]), out[0]), (2, is[0]), "at {t}");
        }
        // Another that was made of it, asked for the same moments.
        let mut other = e.clone();
        other.held_mut(&mut |p| *p = go(20.0).remove("go").unwrap());
        assert!(!Arc::ptr_eq(&e.0, &other.0));
        for t in [0.25, 0.5, 1.0] {
            let (is, was) = (other.eval(t), copy.eval(t));
            assert!((is[0] - was[0] - 10.0 * t).abs() < 1e-9, "at {t}");
            assert_eq!(
                (is.as_slice(), is[1]),
                (&plain(&with(&x(long), 20.0), t)[..], was[1]),
                "at {t}"
            );
        }
    }

    #[test]
    fn settings_take_an_instances_values() {
        let x = |json: &str| serde_json::from_str::<Expr>(json).unwrap();
        let values: BTreeMap<String, Param> = [
            ("open".to_string(), Param::Number(0.5)),
            ("at".to_string(), Param::Vector(vec![3.0, 4.0])),
            ("flip".to_string(), Param::Bool(true)),
            ("name".to_string(), Param::Text("red".into())),
            (
                "go".to_string(),
                serde_json::from_str(r#"{"keys": [[0, 0], [2, 10]]}"#).unwrap(),
            ),
        ]
        .into();
        // Nothing that moves: plain numbers.
        let p = x(r#""$open * 80 + $at.y""#).with_settings(&values).unwrap();
        assert_eq!(p, Param::Number(44.0));
        let p = x(r#"["$open * (1 - 2 * $flip)", "$open"]"#)
            .with_settings(&values)
            .unwrap();
        assert_eq!(p, Param::Vector(vec![-0.5, 0.5]));
        // What moves stays an expression.
        let e = x(r#""$go * 2 + t""#);
        assert_eq!(e.settings(), ["go"]);
        let p = e.with_settings(&values).unwrap();
        assert!(p.is_animated());
        assert_eq!(p.eval(1.0).unwrap(), [11.0]);
        assert!(
            x(r#""$open + wiggle(1, 2)""#)
                .with_settings(&values)
                .unwrap()
                .is_animated()
        );
        // Two instances' values never look the same.
        let other: BTreeMap<String, Param> = [(
            "go".to_string(),
            serde_json::from_str(r#"{"keys": [[0, 0], [2, 11]]}"#).unwrap(),
        )]
        .into();
        let q = e.with_settings(&other).unwrap();
        assert_ne!(p, q);
        assert_ne!(serde_json::to_string(&p).unwrap(), serde_json::to_string(&q).unwrap());
        // What can't be read says so.
        let e = |s: &str| x(s).with_settings(&values).unwrap_err();
        assert!(e(r#""$nope + 1""#).contains("`$nope` is not defined"));
        assert!(e(r#""$name + 1""#).contains("not a number"));
        assert!(e(r#""$at.z""#).contains("has 2 numbers"));
        assert!(x(r#""$ + 1""#).errors()[0].contains("takes the name of a setting"));
        // A number stands for every place of a vector.
        assert_eq!(x(r#""$open.y""#).with_settings(&values).unwrap(), Param::Number(0.5));
        // Some of them: what has no value yet has one later.
        let some = |s: &str| Param::Expr { expr: x(s) }.with_some(&values).unwrap();
        let p = some(r#""$open * 80 + $later.y""#);
        assert_eq!(p.settings(), ["later"]);
        let later = [("later".to_string(), Param::Vector(vec![1.0, 2.0]))].into();
        assert_eq!(p.with_settings(&later).unwrap(), Param::Number(42.0));
        assert_eq!(some(r#""$open""#), Param::Number(0.5));
        let alone = Param::Text("$later".into());
        assert_eq!(alone.with_some(&values).unwrap(), alone);
    }
}
