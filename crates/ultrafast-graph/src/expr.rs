//! Expressions: a param computed from time, e.g.
//! `{"expr": "540 + 200 * sin(t * 3)"}` or, for vectors,
//! `{"expr": ["540 + 80 * noise(t)", "960"]}`. Parsed once when the
//! document loads (errors point at the expression), evaluated per frame.
//!
//! Variables: `t` (the node's local time, seconds), `pi`, `tau`, `e`, and
//! `@name`: a named cue (see [`crate::cues`]) on the same clock. Inside a
//! component, `$name` is one of its settings (`$at.y` the second number of
//! it), read when an instance gives it a value.
//! Operators: `+ - * / %`, `^` (power), unary `-`, comparisons `< > <= >=`
//! (1 or 0), parentheses. Functions: sin cos tan asin acos atan atan2 abs
//! sign floor ceil round fract sqrt exp ln log10 pow min max clamp mix
//! smoothstep step saw tri square noise (smooth value noise, about -1..1)
//! hash (0..1) wiggle(freq, amp[, seed]).

use crate::Param;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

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
    Of(Box<Param>, usize),
    Neg(Box<Ast>),
    Bin(char, Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
}

/// One or more expressions (a vector param has one per component). A
/// malformed expression still loads (so the document opens); it evaluates
/// to 0 and `ultrafast check` reports it.
#[derive(Debug, Clone)]
pub struct Expr {
    src: Vec<String>,
    ast: Vec<Result<Ast, String>>,
    /// A single source string rather than a list.
    scalar: bool,
}

impl Expr {
    /// What is written.
    pub fn sources(&self) -> &[String] {
        &self.src
    }
}

impl PartialEq for Expr {
    fn eq(&self, o: &Self) -> bool {
        self.src == o.src && self.ast == o.ast
    }
}

impl Serialize for Expr {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.scalar {
            self.src[0].serialize(s)
        } else {
            self.src.serialize(s)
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
        let ast = src.iter().map(|s| parse(s)).collect();
        Ok(Expr { src, ast, scalar })
    }
}

impl Expr {
    pub fn eval(&self, t: f64) -> Vec<f64> {
        self.ast
            .iter()
            .map(|a| a.as_ref().map(|a| eval(a, t)).unwrap_or(0.0))
            .collect()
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
        for a in e.ast.iter_mut().flatten() {
            a.each_mut(&mut |a| match a {
                Ast::Cue(c) => *a = Ast::Num(time(c)),
                Ast::Of(p, _) => {
                    if let Some(read) = p.with_cues("", time) {
                        **p = read;
                    }
                }
                _ => {}
            });
        }
        e
    }

    /// The component's settings it reads (`open` for `$open`).
    pub fn settings(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for a in self.ast.iter().flatten() {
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
        let mut e = self.clone();
        let mut wrong = None;
        let mut given: BTreeMap<String, &Param> = BTreeMap::new();
        for a in e.ast.iter_mut().flatten() {
            a.each_mut(&mut |a| {
                let Ast::Setting(name, k) = a else { return };
                let Some(v) = values.get(name) else {
                    wrong = Some(format!("`${name}` is not defined"));
                    return;
                };
                given.insert(name.clone(), v);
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
                    Param::Text(t) => {
                        wrong = Some(format!("`${name}` is the text \"{t}\", not a number"));
                        return;
                    }
                    moving => Ast::Of(Box::new(moving.clone()), *k),
                };
            });
        }
        if let Some(why) = wrong {
            return Err(format!("expression `{}`: {why}", self.src.join(", ")));
        }
        if e.ast.iter().all(|a| a.as_ref().is_ok_and(Ast::is_still)) {
            let v = e.eval(0.0);
            return Ok(match (e.scalar, v.as_slice()) {
                (true, [n]) => Param::Number(*n),
                _ => Param::Vector(v),
            });
        }
        // (The text tells expressions apart: it says the values too.)
        if !given.is_empty() {
            let given = serde_json::to_string(&given).unwrap_or_default();
            for s in &mut e.src {
                *s = format!("{s} with {given}");
            }
        }
        Ok(Param::Expr { expr: e })
    }

    /// Calls `f` on the settings' values it holds that change with time.
    pub fn held<'a>(&'a self, f: &mut dyn FnMut(&'a Param)) {
        for a in self.ast.iter().flatten() {
            a.each(&mut |a| {
                if let Ast::Of(p, _) = a {
                    f(p);
                }
            });
        }
    }

    pub fn held_mut(&mut self, f: &mut dyn FnMut(&mut Param)) {
        for a in self.ast.iter_mut().flatten() {
            a.each_mut(&mut |a| {
                if let Ast::Of(p, _) = a {
                    f(p);
                }
            });
        }
    }

    fn each<'a>(&'a self, f: &mut dyn FnMut(&'a Ast)) {
        for a in self.ast.iter().flatten() {
            a.each(f);
        }
    }

    /// Problems with the expressions, one line each.
    pub fn errors(&self) -> Vec<String> {
        self.src
            .iter()
            .zip(&self.ast)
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

    /// Whether it is the same at any time.
    fn is_still(&self) -> bool {
        let mut still = true;
        self.each(&mut |a| {
            still &= match a {
                Ast::Var(_) | Ast::Cue(_) | Ast::Setting(..) | Ast::Of(..) => false,
                Ast::Call(f, _) => f != "wiggle",
                _ => true,
            }
        });
        still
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
                    let (lo, hi) = arity(&name).ok_or_else(|| format!("unknown function `{name}`"))?;
                    if args.len() < lo || args.len() > hi {
                        return Err(format!("`{name}` takes {lo}..{hi} arguments, got {}", args.len()));
                    }
                    return Ok(Ast::Call(name, args));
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

fn arity(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "sign" | "floor" | "ceil" | "round" | "fract"
        | "sqrt" | "exp" | "ln" | "log10" | "saw" | "tri" | "square" => (1, 1),
        "noise" | "hash" => (1, 2),
        "atan2" | "pow" | "step" => (2, 2),
        "min" | "max" => (2, 8),
        "clamp" | "mix" | "smoothstep" => (3, 3),
        "wiggle" => (2, 3),
        _ => return None,
    })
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
            let v: Vec<f64> = args.iter().map(|a| eval(a, t)).collect();
            let a0 = v[0];
            match f.as_str() {
                "sin" => a0.sin(),
                "cos" => a0.cos(),
                "tan" => a0.tan(),
                "asin" => a0.asin(),
                "acos" => a0.acos(),
                "atan" => a0.atan(),
                "atan2" => a0.atan2(v[1]),
                "abs" => a0.abs(),
                "sign" => a0.signum(),
                "floor" => a0.floor(),
                "ceil" => a0.ceil(),
                "round" => a0.round(),
                "fract" => a0 - a0.floor(),
                "sqrt" => a0.max(0.0).sqrt(),
                "exp" => a0.exp(),
                "ln" => a0.ln(),
                "log10" => a0.log10(),
                "pow" => a0.powf(v[1]),
                "min" => v.iter().cloned().fold(f64::INFINITY, f64::min),
                "max" => v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                "clamp" => a0.clamp(v[1].min(v[2]), v[2].max(v[1])),
                "mix" => a0 + (v[1] - a0) * v[2],
                "smoothstep" => {
                    let u = ((v[2] - a0) / (v[1] - a0)).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                }
                "step" => (v[1] >= a0) as u8 as f64,
                "saw" => a0 - a0.floor(),
                "tri" => 1.0 - (2.0 * (a0 - a0.floor()) - 1.0).abs(),
                "square" => {
                    if a0 - a0.floor() < 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                "noise" => noise(a0, v.get(1).copied().unwrap_or(0.0)),
                "hash" => hash(a0, v.get(1).copied().unwrap_or(0.0)),
                "wiggle" => wiggle(t, a0, v[1], v.get(2).copied().unwrap_or(0.0)),
                _ => 0.0,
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
    }
}
