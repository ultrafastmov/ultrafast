//! Parts by words: which of a pack's thousands somebody means by `brass
//! lamp`, the nearest first.

use super::{is_own, line_of};
use std::collections::BTreeSet;
use ultrafast_graph::pack::{Entry, Pack};

/// How many parts are listed for what is looked for, and for each of several
/// things at least.
pub(super) const MOST: usize = 60;
const LEAST: usize = 8;

/// What only has something to do with it is listed where fewer than so many
/// were found, a guess where there is hardly anything.
const PLENTY: usize = 20;
const ENOUGH: usize = 4;

/// How far a part is from a word: called so (`brass_lamp` is a lamp), is so
/// by what is said of it, or only has something to do with it.
const CALLED: u32 = 0;
const IN_NAME: u32 = 400;
const IS: u32 = 400;
const IS_ALSO: u32 = 500;
const IS_SO: u32 = 600;
const IN_GROUP: u32 = 900;
const SAID: u32 = 1000;
/// From here on it has something to do with it: a word made of it, a preset,
/// a setting.
const BEGINS: u32 = 1100;
const AKIN: u32 = 1150;
const PRESET: u32 = 1200;
const SETTING: u32 = 1300;
/// From here on it is a guess: a word that starts so, letters in a name.
const STARTS: u32 = 1400;
const SAID_STARTS: u32 = 1800;
const INSIDE: u32 = 2200;
/// Where the pack's own list of other words names the part (the first it
/// names is the nearest), and what a match by one of those words costs more.
const NAMED: u32 = 300;
const OTHER: u32 = 600;

/// A part that was looked for.
#[derive(Clone)]
pub(super) struct Found<'a> {
    /// Whether it is what is looked for (0), only has something to do with
    /// it (1), or is a guess (2).
    doubt: usize,
    far: u32,
    pub part: &'a str,
    pub entry: &'a Entry,
    /// Those of its presets and settings that have the words, when neither
    /// its name nor what is said of it does.
    pub by: Vec<String>,
}

/// What was found for one thing that was looked for.
pub(super) struct Answer<'a> {
    pub want: String,
    /// The nearest first.
    pub found: Vec<Found<'a>>,
    /// How many more there are, and how many guesses, where there is little
    /// else.
    pub more: usize,
    pub guesses: usize,
    /// None of the parts has all of its words: these have some of them.
    pub some: bool,
    /// Words that are nearly it, where nothing was found.
    pub near: Vec<String>,
}

/// Words that say nothing about a thing.
const SMALL: &[&str] = &[
    "a", "an", "the", "of", "and", "or", "with", "in", "on", "for", "from", "to", "at", "by", "its", "some",
];

/// Words that end what a thing is, in what is said of it: `a brass lamp on
/// its post`.
const ENDS: &[&str] = &[
    "with", "in", "on", "for", "from", "to", "at", "by", "and", "that", "which", "as", "over", "under", "beside",
    "without", "before", "behind",
];

/// A word, and the one of what it may say several of.
#[derive(Clone)]
struct Word {
    word: String,
    one: String,
}

impl Word {
    fn new(word: &str) -> Word {
        Word {
            word: word.into(),
            one: one(word),
        }
    }

    /// Whether both say the same: `axe` and `axes`.
    fn is(&self, other: &Word) -> bool {
        let (a, b) = (&self.word, &other.word);
        self.one == other.one || is_several(a, b) || is_several(b, a)
    }

    fn is_number(&self) -> bool {
        self.word.chars().all(|c| c.is_ascii_digit())
    }
}

/// The words of a text, in small letters. (`lamp2` is `lamp` and `2`.)
fn words(text: &str) -> impl Iterator<Item = Word> {
    let text = text.to_lowercase();
    let mut out = Vec::new();
    for w in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        let (name, number) = w.split_at(w.trim_end_matches(|c: char| c.is_ascii_digit()).len());
        match name.chars().count() > 2 && name.chars().all(char::is_alphabetic) && !number.is_empty() {
            true => out.extend([Word::new(name), Word::new(number)]),
            false => out.push(Word::new(w)),
        }
    }
    out.into_iter()
}

/// Those that say what is looked for.
fn telling(text: &str) -> Vec<Word> {
    let all: Vec<Word> = words(text).collect();
    let some: Vec<Word> = (all.iter())
        .filter(|w| !SMALL.contains(&w.word.as_str()))
        .cloned()
        .collect();
    if some.is_empty() { all } else { some }
}

/// Words that say several of something in a way of their own.
const ODD: &[(&str, &str)] = &[
    ("children", "child"),
    ("feet", "foot"),
    ("teeth", "tooth"),
    ("geese", "goose"),
    ("mice", "mouse"),
    ("oxen", "ox"),
    ("knives", "knife"),
    ("wives", "wife"),
    ("lives", "life"),
    ("leaves", "leaf"),
    ("loaves", "loaf"),
    ("shelves", "shelf"),
    ("wolves", "wolf"),
    ("scarves", "scarf"),
    ("sheaves", "sheaf"),
    ("thieves", "thief"),
];

/// Whether `many` says several of `one`. (`axes` of `axe` and of `ax`.)
fn is_several(many: &str, one: &str) -> bool {
    let of = |end: &str, was: &str| many.strip_suffix(end).is_some_and(|m| one.strip_suffix(was) == Some(m));
    let plain = of("s", "") && !one.ends_with('s') || of("es", "") || of("ies", "y") || of("men", "man");
    one.len() > 1 && plain || ODD.contains(&(many, one))
}

/// One of what a word may say several of: `lamps`, `benches`, `women`. (A
/// guess, for the words that are made of it.)
fn one(word: &str) -> String {
    if let Some((_, one)) = ODD.iter().find(|(many, _)| *many == word) {
        return one.to_string();
    }
    let less = |by: usize| word[..word.len() - by].to_string();
    match word {
        w if w.len() > 4 && w.ends_with("ies") => less(3) + "y",
        w if ["sses", "shes", "ches", "xes", "zes"].iter().any(|e| w.ends_with(e)) => less(2),
        w if w.ends_with("men") => less(2) + "an",
        w if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") => less(1),
        w => w.to_string(),
    }
}

/// Whether one of two words is made of the other: `jewelled` of `jewel`.
/// (`cooker` of `cook`, but `corner` of `corn`: that way is for names.)
fn is_akin(a: &str, b: &str, name: bool) -> bool {
    let (short, long) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let end = long.strip_prefix(short).filter(|_| short.chars().count() > 3);
    end.is_some_and(|e| ["ed", "led", "en", "ing", "y", "ler", "lery"].contains(&e) || name && e == "er")
}

/// A part by the words it is looked for by.
struct Known<'a> {
    name: &'a str,
    entry: &'a Entry,
    called: Vec<Word>,
    /// Its name in one word: `lampshade`.
    run: String,
    /// The words that those of its name are made of, as far as they are
    /// names, too: `camp` and `fire`.
    joined: Vec<(String, String)>,
    /// The words of its group's name.
    group: Vec<Word>,
    /// What it is (`brass lamp`, `jar` of `nails`), and which of those
    /// words are the thing itself.
    is: Vec<(Word, bool)>,
    said: Vec<Word>,
}

impl<'a> Known<'a> {
    fn new(name: &'a str, entry: &'a Entry) -> Known<'a> {
        let about = entry.about.to_lowercase();
        let first = about.split([',', ';', ':', '(', '.']).next().unwrap_or("");
        let mut is: Vec<(Word, bool)> = Vec::new();
        for w in words(first) {
            if ENDS.contains(&w.word.as_str()) {
                break;
            }
            match w.word == "of" {
                true => is.last_mut().into_iter().for_each(|(_, it)| *it = true),
                false => is.push((w, false)),
            }
        }
        is.last_mut().into_iter().for_each(|(_, it)| *it = true);
        Known {
            name,
            entry,
            called: words(name).collect(),
            run: name.replace(['_', '-'], ""),
            joined: Vec::new(),
            group: telling(&entry.group),
            is,
            said: words(&about).collect(),
        }
    }

    /// Finds out which words its name is made of.
    fn take_apart(&mut self, names: &BTreeSet<String>) {
        let both = |w: &str| -> Vec<(String, String)> {
            let at = w.char_indices().map(|(i, _)| w.split_at(i));
            let long = |w: &str| w.chars().count() > 2;
            at.filter(|(a, b)| long(a) && long(b) && names.contains(*a) && names.contains(*b))
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect()
        };
        self.joined = self.called.iter().flat_map(|w| both(&w.one)).collect();
    }

    /// How far it is from a word (`alone`, or one of several). None: it has
    /// nothing to do with it.
    fn far(&self, word: &Word, alone: bool) -> Option<u32> {
        // (`forge_1790` is a forge.)
        if self.called.iter().rfind(|w| !w.is_number()).is_some_and(|w| w.is(word)) {
            return Some(CALLED);
        }
        if self.called.iter().any(|w| w.is(word)) {
            return Some(IN_NAME);
        }
        if let Some((_, it)) = self.is.iter().find(|(w, _)| w.is(word)) {
            return Some(if *it { IS } else { IS_SO });
        }
        let one = word.one.as_str();
        let long = |least: usize| one.chars().count() >= least;
        // (A campfire is a fire.)
        if self.joined.iter().any(|(_, w)| w == one) {
            return Some(IS_ALSO);
        }
        if long(5) && self.run.ends_with(one) {
            return Some(IS_SO);
        }
        // (An oak is a tree where it is one of the `Trees`. Of `Fire and
        // light` only `fire iron` is meant, not `fire`.)
        if self.group.iter().any(|w| w.is(word)) && (!alone || self.group.len() == 1) {
            return Some(IN_GROUP);
        }
        if self.said.iter().any(|w| w.is(word)) {
            return Some(SAID);
        }
        if self.joined.iter().any(|(w, _)| w == one) {
            return Some(BEGINS);
        }
        let akin = |all: &[Word], name: bool| all.iter().any(|w| is_akin(&w.one, one, name));
        if akin(&self.called, true) || akin(&self.said, false) {
            return Some(AKIN);
        }
        if long(3) && self.called.iter().any(|w| w.one.starts_with(one)) {
            return Some(STARTS);
        }
        if long(3) && self.said.iter().any(|w| w.one.starts_with(one)) {
            return Some(SAID_STARTS);
        }
        (long(4) && self.run.contains(one)).then_some(INSIDE)
    }

    /// It, as far as it is from each of the words.
    fn found(&self, far: &[Option<u32>]) -> Found<'a> {
        let doubt = |far: &u32| usize::from(*far > SAID) + usize::from(*far >= STARTS);
        Found {
            doubt: far.iter().flatten().map(doubt).max().unwrap_or(0),
            far: far.iter().flatten().sum::<u32>() + 1,
            part: self.name,
            entry: self.entry,
            by: Vec::new(),
        }
    }

    /// How far it is from the pack's other words for what is looked for.
    fn far_others(&self, others: &[&Other]) -> Option<u32> {
        let far = others.iter().zip(0..).filter_map(|(other, k)| match other {
            Other::Part(name) => (self.name == *name).then_some(NAMED + k),
            Other::Word(word) => self.far(word, true).filter(|far| *far <= SAID).map(|far| far + OTHER),
        });
        far.min()
    }
}

/// Another word for what is looked for: a part's own name, or a word that
/// parts are found by.
enum Other<'a> {
    Part(&'a str),
    Word(Word),
}

/// A pack's parts, to look for some by words.
pub(super) struct Search<'a> {
    pack: &'a Pack,
    parts: Vec<Known<'a>>,
    /// The pack's other words for things, after the words they stand for.
    others: Vec<(Vec<Word>, Vec<Other<'a>>)>,
}

impl<'a> Search<'a> {
    pub fn new(pack: &'a Pack, parts: impl Iterator<Item = (&'a str, &'a Entry)>) -> Search<'a> {
        let mut parts: Vec<Known> = parts.map(|(name, entry)| Known::new(name, entry)).collect();
        let called: BTreeSet<String> = (parts.iter())
            .flat_map(|p| p.called.iter().map(|w| w.one.clone()))
            .collect();
        parts.iter_mut().for_each(|p| p.take_apart(&called));
        let names: BTreeSet<&str> = parts.iter().map(|p| p.name).collect();
        let other = |w: &'a str| match names.contains(w) {
            true => Other::Part(w),
            false => Other::Word(Word::new(&w.to_lowercase())),
        };
        let others = pack.manifest.words.iter().map(|(asked, meant)| {
            let meant = meant.split([' ', ',']).filter(|w| !w.is_empty());
            (telling(asked), meant.map(other).collect())
        });
        Search {
            pack,
            others: others.collect(),
            parts,
        }
    }

    /// The pack's other words for some words, all of them.
    fn others(&self, of: &[Word]) -> Vec<&Other<'a>> {
        let so = |asked: &[Word]| asked.len() == of.len() && asked.iter().zip(of).all(|(a, b)| a.is(b));
        let others = self.others.iter().filter(|(asked, _)| so(asked));
        others.flat_map(|(_, meant)| meant).collect()
    }

    /// The parts that have all the words of each of `wants` (a word or
    /// several), or, where none has, those that have some of them: in their
    /// names, in what is said of them, in their presets and settings, or by
    /// the pack's own list of other words for things.
    pub fn answers(&self, wants: &[String]) -> Vec<Answer<'a>> {
        let most = (MOST / wants.len().max(1)).max(LEAST);
        wants.iter().map(|want| self.answer(want, most, true)).collect()
    }

    /// The parts that some words find by what is known of them already: no
    /// part is read.
    pub fn by_names(&self, want: &str) -> Vec<Found<'a>> {
        self.answer(want, LEAST, false).found
    }

    /// The pack's other words that find no part: what is asked, and what it
    /// is said to be.
    pub fn lost(&self) -> Vec<(&'a str, &'a str)> {
        let finds = |w: &str| {
            let word = Word::new(&w.to_lowercase());
            let far = |p: &Known| p.far(&word, true).is_some_and(|far| far <= SAID);
            self.parts.iter().any(|p| p.name == w || far(p))
        };
        let words = self.pack.manifest.words.iter().flat_map(|(asked, meant)| {
            let meant = meant.split([' ', ',']).filter(|w| !w.is_empty());
            meant.map(|w| (asked.as_str(), w))
        });
        words.filter(|(_, w)| !finds(w)).collect()
    }

    fn answer(&self, want: &str, most: usize, deep: bool) -> Answer<'a> {
        let asked = telling(want);
        let name = want.trim().to_lowercase().replace(' ', "_");
        let firm = |far: &Option<u32>| far.is_some_and(|f| f < STARTS);
        let mut found: Vec<Found> = Vec::new();
        // The others, and how far each is from each word.
        let mut rest: Vec<(&Known, Vec<Option<u32>>)> = Vec::new();
        let others: Vec<Vec<&Other>> = asked.iter().map(|w| self.others(std::slice::from_ref(w))).collect();
        let alone = asked.len() == 1;
        // (The pack may have other words for all of it: `potted plant`.)
        let of_all = if alone { Vec::new() } else { self.others(&asked) };
        // (A `tea pot` may be a teapot.)
        let pairs = asked
            .windows(2)
            .map(|w| Word::new(&format!("{}{}", w[0].word, w[1].word)));
        let pairs: Vec<Word> = pairs.collect();
        for p in self.parts.iter().filter(|_| !asked.is_empty()) {
            let far = asked.iter().zip(&others);
            let far = far.map(|(w, others)| p.far(w, alone).into_iter().chain(p.far_others(others)).min());
            let far: Vec<Option<u32>> = far.collect();
            let sum = far.iter().all(firm).then(|| p.found(&far));
            let whole = p.far_others(&of_all).map(|far| p.found(&[Some(far)]));
            let in_one = pairs.iter().enumerate().filter_map(|(i, w)| {
                let one = p.far(w, asked.len() == 2).filter(|far| *far <= SAID)?;
                let all = [&far[..i], &[Some(one)], &far[i + 2..]].concat();
                all.iter().all(firm).then(|| p.found(&all))
            });
            match sum.into_iter().chain(whole).chain(in_one).min_by_key(|f| f.far) {
                // (What is called just so comes first.)
                Some(_) if p.name == name => found.push(Found { far: 0, ..p.found(&[]) }),
                Some(f) => found.push(f),
                None => rest.push((p, far)),
            }
        }
        // (What is in the files is read only when that is too little.)
        if deep && found.len() < most {
            for (p, far) in &rest {
                let (far, by) = self.within(p, &asked, far);
                // Of several words, letters inside a name say nothing.
                if far.iter().all(Option::is_some) && (alone || !far.contains(&Some(INSIDE))) {
                    found.push(Found { by, ..p.found(&far) });
                }
            }
        }
        found.sort_by_key(|f| (f.doubt, f.far));
        let some = !alone && found.first().is_none_or(|f| f.doubt > 1);
        if some {
            let have = by_turns(&rest);
            if !have.is_empty() {
                let more = have.len() - have.len().min(LEAST);
                return Answer {
                    want: line_of(want),
                    found: have.into_iter().take(LEAST).collect(),
                    more,
                    guesses: 0,
                    some,
                    near: Vec::new(),
                };
            }
        }
        let near = match found.is_empty() {
            true => self.nearly(&asked),
            false => Vec::new(),
        };
        let listed = [most, most.min(PLENTY), ENOUGH];
        let shown = found.iter().zip(0..).filter(|(f, i)| *i < listed[f.doubt]).count();
        let left = |guess: bool| found[shown..].iter().filter(|f| (f.doubt > 1) == guess).count();
        // (Guesses that no guess is shown of are no news: there was better.)
        let guessed = found[..shown].last().is_some_and(|f| f.doubt > 1);
        let (more, guesses) = (left(false), if guessed { left(true) } else { 0 });
        found.truncate(shown);
        Answer {
            want: line_of(want),
            found,
            more,
            guesses,
            some: false,
            near,
        }
    }

    /// How far a part is from each of the words when its presets and
    /// settings are looked at, too, and which of those have them.
    fn within(&self, p: &Known, asked: &[Word], far: &[Option<u32>]) -> (Vec<Option<u32>>, Vec<String>) {
        let (settings, presets) = self.pack.says(p.name);
        let (mut out, mut by): (Vec<Option<u32>>, Vec<String>) = Default::default();
        for (w, far) in asked.iter().zip(far) {
            let having = |names: &[String]| -> Vec<String> {
                let names = names.iter().filter(|n| !is_own(n) && words(n).any(|x| x.is(w)));
                names.take(3).map(|n| format!("`{}`", line_of(n))).collect()
            };
            let mut best = *far;
            for (names, kind, this) in [(&presets, "preset", PRESET), (&settings, "setting", SETTING)] {
                let names = having(names);
                if !names.is_empty() && best.is_none_or(|b| this < b) {
                    best = Some(this);
                    let s = if names.len() > 1 { "s" } else { "" };
                    let line = format!("{kind}{s} {}", names.join(" "));
                    if !by.contains(&line) {
                        by.push(line);
                    }
                }
            }
            out.push(best);
        }
        (out, by)
    }

    /// Words of the parts that are nearly one that was looked for.
    fn nearly(&self, asked: &[Word]) -> Vec<String> {
        let all = self.parts.iter().flat_map(|p| p.called.iter().chain(&p.said));
        let have: BTreeSet<&String> = all.map(|w| &w.one).collect();
        let mut near: Vec<(usize, &String)> = Vec::new();
        for w in asked.iter().map(|w| &w.one) {
            let long = w.chars().count();
            let most = if long < 4 { 0 } else { 1 + usize::from(long > 6) };
            let letters = |h: &&String| h.chars().count().abs_diff(long) <= most;
            let far = have
                .iter()
                .copied()
                .filter(letters)
                .map(|h| (ultrafast_graph::cues::distance(h, w), h));
            near.extend(far.filter(|(d, _)| *d <= most));
        }
        near.sort();
        near.into_iter().take(4).map(|(_, w)| w.clone()).collect()
    }
}

/// Of parts that have only some of the words, how far each is from each: the
/// nearest of every word in turns, the last word first (a `street dog` is a
/// dog, and a street with no dog says little), those with most of them
/// before others.
fn by_turns<'a>(rest: &[(&Known<'a>, Vec<Option<u32>>)]) -> Vec<Found<'a>> {
    let firm = |far: &Option<u32>| far.is_some_and(|f| f < STARTS);
    let words = rest.first().map_or(0, |(_, far)| far.len());
    let mut of: Vec<Vec<(usize, usize, Found)>> = Vec::new();
    for w in (0..words).rev() {
        let have = rest.iter().enumerate().filter(|(_, (_, far))| firm(&far[w]));
        let have = have.map(|(i, (p, far))| {
            let some: Vec<Option<u32>> = far.iter().copied().filter(firm).collect();
            (words - some.len(), i, p.found(&some))
        });
        let mut have: Vec<(usize, usize, Found)> = have.collect();
        have.sort_by_key(|(lack, _, f)| (*lack, f.doubt, f.far));
        of.push(have);
    }
    let (mut out, mut said) = (Vec::new(), BTreeSet::new());
    let most = of.iter().map(Vec::len).max().unwrap_or(0);
    let mut next: Vec<_> = of.into_iter().map(Vec::into_iter).collect();
    for _ in 0..most {
        for all in &mut next {
            if let Some((_, _, f)) = all.find(|(_, i, _)| said.insert(*i)) {
                out.push(f);
            }
        }
    }
    out
}
