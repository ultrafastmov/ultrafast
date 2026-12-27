//! How things say they are used. A part whose component says how a hand has it
//! (`held`), or how large it is at its points (`sizes`), may be named alone
//! where a line wants a point: the point it means is the one that goes there,
//! a cup's `grip` in a hand, a hat's `head` on a head.

use crate::snap::{self, Name, Part};
use crate::{Component, Document, Item, Node, NodeId, Param};
use std::collections::BTreeMap;

/// The point a hand has a thing by, and the one a second hand has.
pub const GRIP: &str = "grip";
pub const GRIP_FAR: &str = "grip_far";
/// The point of a thing that stands on what it is put on.
pub const FOOT: &str = "foot";
/// And its other end: a stick slips no further through a hand than that.
pub const END: &str = "top";
/// Where a tool cuts: a hand never has one with that the other way round.
pub const EDGE: &str = "edge";

/// Words for things a hand keeps upright as it has them, whatever its arm does:
/// the wrist turns for it. (Others are upright as they are taken and left, and
/// in between turn with the hand.)
const UPRIGHT: &[&str] = &["cup", "bag", "staff", "page", "tray", "load", "head", "shield", "above"];
/// One that goes along the fingers, not where the thumb points.
const PEN: &str = "pen";
/// The finer word for a staff that is a stick to walk with.
const STICK: &str = "stick";
/// How far down a thumb points along a tool (degrees) before the hand has it
/// the other way round, its thumb up: a spoon that goes in a pot.
const DOWN: f64 = 40.0;
/// How far down the tip of a pen goes on what it writes on, degrees.
const WRITES: f64 = 55.0;

/// What a thing held so is had as: `cup.mug` as any `cup` is. The words after
/// that are for who has it.
pub fn kind(held: &str) -> &str {
    held.split('.').next().unwrap_or(held)
}

/// The words of how a thing is held, the finest first: `mug`, `cup`.
pub fn words(held: &str) -> impl Iterator<Item = &str> {
    held.rsplit('.')
}

/// What a figure may have on one side for things held so, by the finest word
/// first (`mug_near`, `cup_near`): a place, that is a bone or a point (without
/// one its hand has them), and settings, each 1 while it has such a thing.
pub fn places<'a>(held: &'a str, side: &'a str) -> impl Iterator<Item = String> + 'a {
    words(held).map(move |word| place(word, side))
}

/// Whether a hand keeps a thing held so upright all the time.
pub fn upright(held: &str) -> bool {
    UPRIGHT.contains(&kind(held))
}

/// Whether a hand has the part `c`, held so, whichever way round that is: a bag that
/// is passed on to who faces the other way stays as it was, and so does what is
/// taken from where such a one left it. The hand has it by the other side then,
/// where its `grip` would be were it turned round on its `foot`. (A page turns to who
/// reads it, a shield away from who has it, and a jug its handle to the hand. What
/// turns with the hand is as that has it.)
pub fn either_way(held: &str, c: &Component) -> bool {
    match kind(held) {
        "page" | "shield" => false,
        "cup" => handle(c).is_none(),
        _ => upright(held),
    }
}

/// How far to the right of a thing, as it is drawn, it is had by a handle at its
/// side; none when it has none there.
fn handle(c: &Component) -> Option<f64> {
    let at = |p: &str| c.points.get(p).map(|p| p.at);
    let (grip, foot) = at(GRIP).zip(at(FOOT))?;
    let (beside, up) = (grip[0] - foot[0], (foot[1] - grip[1]).abs());
    let half = c.bounds.map_or(0.0, |b| 0.5 * (b[2] - b[0]));
    (beside.abs() > 0.5 * up.max(half)).then_some(beside)
}

/// Whether what is held by a handle at its side (`cup.handle`, or another finer word
/// of a cup) is drawn with that at its right. A hand has it to itself, and the rest
/// ahead of it, whichever side that is.
pub fn handle_ahead(held: &str, c: &Component) -> Option<bool> {
    let by_it = kind(held) == "cup" && held != "cup";
    handle(c).filter(|_| by_it).map(|side| side > 0.0)
}

/// Whether what is held so stands on the ground beside its holder: it neither
/// goes into it nor ends a little above it ([`slides`]).
pub fn stands(held: &str) -> bool {
    kind(held) == "staff"
}

/// Whether that is a stick its holder walks with (`staff.stick`): it is set down
/// and stays there as they go past, a step and a step, its hand with it.
pub fn walks(held: &str) -> bool {
    stands(held) && words(held).next() == Some(STICK)
}

/// Whether what is held so hangs below its hand: one longer than that is high
/// has its elbow bend, for the foot of it to be on the ground and not in it.
pub fn hangs(held: &str) -> bool {
    kind(held) == "bag"
}

/// How far a staff goes down through the hand that has it, `long` from its
/// foot, when that is `gap` off the ground (< 0: in it, and it goes up): on to
/// the ground, when that is near. One lifted off it is had as it is held, and
/// on the way there nothing jumps.
pub fn slides(gap: f64, long: f64) -> f64 {
    let near = 0.35 * long;
    if gap <= near {
        return gap;
    }
    let off = ((gap - near) / (0.45 * long).max(1e-9)).min(1.0);
    near * (1.0 - off * off * (3.0 - 2.0 * off))
}

/// The same of one whose foot is `down` below the hand: one that leans far
/// stays where it is above the ground.
pub fn slips(gap: f64, down: f64, long: f64) -> f64 {
    let by = slides(gap, long);
    if by <= 0.0 {
        return by;
    }
    let leans = ((down / long.max(1e-9) - 0.5) / 0.4).clamp(0.0, 1.0);
    by * leans * leans * (3.0 - 2.0 * leans)
}

/// How far from where the thumb points a hand has a thing held so, degrees.
pub fn aside(held: &str) -> f64 {
    if kind(held) == PEN { 90.0 } else { 0.0 }
}

/// Whether a hand turns for a thing held so to be as it is drawn when it takes
/// it and leaves it. (Fingers take a pen however it lies, and turn it.)
pub fn turned_for(held: &str) -> bool {
    kind(held) != PEN
}

/// How what is flat is turned while a hand has it so, by its setting `side`: 0
/// its face to us, 1 narrow, as from beside it, 2 its back. A page turns to who
/// reads it; a shield shows its face on the near arm and on the `far` one its
/// inside. `faces_us`: whether they do, when they are not seen from the side.
/// None: such things are not turned.
pub fn side(held: &str, far: bool, faces_us: Option<bool>) -> Option<f64> {
    match (kind(held), faces_us) {
        ("page", None) => Some(1.0),
        ("page", Some(us)) => Some(if us { 2.0 } else { 0.0 }),
        ("shield", None) => Some(if far { 2.0 } else { 0.0 }),
        ("shield", Some(us)) => Some(if us { 0.0 } else { 2.0 }),
        _ => None,
    }
}

/// The same where a hand brings it to a point called `to`, when it is turned
/// otherwise there: a phone lies on a cheek, that is across to who reads it.
pub fn side_at(held: &str, to: &str, faces_us: Option<bool>) -> Option<f64> {
    (kind(held) == "page" && sided(to).0 == "ear").then_some(if faces_us.is_some() { 1.0 } else { 2.0 })
}

/// How far a thing held so is turned from upright, when a hand brings its
/// point `by` somewhere, `faces` as it is drawn: a cup tips to a mouth, a jug
/// over what it fills, a pen leans on what it writes on. `eats`: the way from
/// where the hand has it to that point, when it goes to its holder's own
/// mouth: a spoon points there. `there`: how the place it goes to faces, when
/// that is a point of the same name: it goes there as it would be stuck to it,
/// an earpiece to an ear, a spade over a shoulder. `mirrored`: it is drawn the
/// other way round than those say.
pub fn tips(held: &str, by: &str, faces: Option<f64>, eats: Option<f64>, there: Option<f64>, mirrored: bool) -> f64 {
    let across = |way: f64| if mirrored { 180.0 - way } else { way };
    let (faces, eats) = (faces.map(across), eats.map(across));
    match (kind(held), by) {
        ("cup", "mouth") => -40.0,
        (_, "lip") => {
            if mirrored {
                -65.0
            } else {
                65.0
            }
        }
        _ if let Some(way) = eats.filter(|_| !upright(held)) => {
            // (What goes there as it is drawn does.)
            let off = 180.0 - way.rem_euclid(360.0);
            if off.abs() <= 60.0 { 0.0 } else { off }
        }
        (PEN, "tip") => WRITES - faces.unwrap_or(90.0),
        _ => match there.zip(faces) {
            Some((to, by)) => (to - by + 180.0).rem_euclid(360.0) - 180.0,
            None => 0.0,
        },
    }
}

/// How far what is tipped by `off` along a cheek seen from the side is tipped
/// on one seen from the front or from behind, on that side of the picture (1
/// right, -1 left): it leans toward us, or away, and only a little to the side.
pub fn tips_beside(off: f64, out: f64) -> f64 {
    let upright = 180.0 * (off / 180.0).round();
    upright - 0.35 * out * (off - upright)
}

/// Whether a hand has a thing held so the other way round than it says, when
/// its thumb would point `thumb` along it there (degrees). (Not one with an
/// [`EDGE`].)
pub fn turns_over(held: &str, thumb: f64) -> bool {
    turned_for(held) && !upright(held) && thumb.to_radians().sin() > DOWN.to_radians().sin()
}

/// What a place is called that a hand takes hold of.
const HANDLES: &[&str] = &["handle", "grip", "hand", "knob", "rail", "rope", "lever", "latch"];

/// How the hand of a figure is that touches a place called `to`, as the
/// settings of figures call it (`point_near`): it takes hold of the handle of a
/// door or a wheel, and points at others with a finger, that touches them; one that
/// gets there `by` the hand lies flat on them.
pub fn touches(to: &Param, by: Option<&str>) -> &'static str {
    let count = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    let to = match to {
        Param::Text(to) => to.as_str(),
        _ => "",
    };
    let name = to.rsplit(['.', '#']).next().unwrap_or(to);
    let name = name
        .rsplit_once('_')
        .filter(|(_, k)| count(k))
        .map_or(name, |(name, _)| name);
    let (name, _) = sided(name);
    match HANDLES.contains(&name.rsplit('_').next().unwrap_or(name)) {
        true => "fist",
        false if by.is_some_and(|by| sided(by).0 == "hand") => "flat",
        false => "point",
    }
}

/// The name of something a figure has on each side (`hand`), on that `side`:
/// `hand_near`.
pub fn place(name: &str, side: &str) -> String {
    format!("{name}_{side}")
}

/// The name of a place without its side (`hand_near`: `hand`), and the side.
pub fn sided(name: &str) -> (&str, Option<&'static str>) {
    for side in ["near", "far"] {
        if let Some(base) = name.strip_suffix(side).and_then(|n| n.strip_suffix('_')) {
            return (base, Some(side));
        }
    }
    (name, None)
}

impl Component {
    /// Whether it says how it is used, so that its name alone will do.
    pub fn tells(&self) -> bool {
        self.held.is_some() || !self.sizes.is_empty()
    }

    /// The point of a cup that is at the mouth of one who faces us and drinks:
    /// its edge is at one seen from the side, its middle hides one that looks
    /// at us. The same of what is eaten out of the hand.
    pub fn at_mouth(&self) -> Option<&'static str> {
        let cup = self.held.as_deref().map(kind) == Some("cup");
        ["rim", "middle"]
            .into_iter()
            .find(|p| cup && self.points.contains_key(*p))
    }

    /// The point of it that goes to a point called `to` of what it is on.
    pub fn goes_to<'a>(&self, to: &'a str) -> Option<&'a str> {
        let held = |so: &str| {
            self.held
                .as_deref()
                .is_some_and(|held| words(held).any(|word| word == so))
        };
        let base = match sided(to) {
            ("hand" | "finger", _) => GRIP,
            // (What is carried on the head has no grip there.)
            (base @ ("head" | "shoulder"), None) => base,
            (base, _) if held(base) => GRIP,
            (base, _) => base,
        };
        // (What stands on the top of another doesn't do so by its own top.)
        (base != "top" && self.points.contains_key(base)).then_some(base)
    }
}

/// The component whose picture a node of `nodes` is, however it is placed.
pub fn part_of<'a>(doc: &'a Document, nodes: &BTreeMap<NodeId, Node>, id: &str) -> Option<&'a Component> {
    let mut at = id;
    for _ in 0..nodes.len() {
        let n = nodes.get(at)?;
        if let Some(c) = doc.components.get(&n.op) {
            return Some(c);
        }
        at = placed(n)?;
    }
    None
}

/// The picture a node only places or lights.
pub fn placed(n: &Node) -> Option<&NodeId> {
    match n.op.as_str() {
        "transform" | "opacity" | "toon" | "relight" => n.inputs.get("source"),
        _ => None,
    }
}

/// The points of a figure a thing may be put on by its name alone, the first
/// that both have.
const MEET: &[&str] = &[
    "head", "eye", "ear", "neck", "back", "waist", "wrist", "shoulder", "chest", "lap", "seat", "mouth", FOOT,
];

/// The points by which two things meet, neither named: a thing's, and that of
/// who has it.
fn meet<'a>(thing: &'a Component, other: &'a Component) -> Option<(&'a str, &'a str)> {
    let has = |c: &'a Component, name: &str| c.points.keys().find(|k| *k == name).map(String::as_str);
    let there = |name: &str| has(other, name).or_else(|| has(other, &format!("{name}_near")));
    let grip = thing.held.as_ref().and_then(|_| has(thing, GRIP));
    let own = || places(thing.held.as_deref()?, "near").find_map(|own| has(other, &own));
    if let Some((by, to)) = grip.zip(own().or_else(|| there(GRIP)).or_else(|| there("hand"))) {
        return Some((by, to));
    }
    MEET.iter().find_map(|name| Some((has(thing, name)?, there(name)?)))
}

/// The point of the thing `c` a figure goes to by what it does (and how), when
/// the thing is named alone.
fn done_at(c: &Component, does: &str, how: Option<&str>) -> Option<&'static str> {
    let names: &[&str] = match (does, how) {
        ("sit", _) => &["seat", "lie", "top"],
        // (On a bed, a mat, a rug.)
        ("kneel" | "lie", _) => &["lie", "seat", "top"],
        // (A chair's top is its back's.)
        ("put_down", _) if c.points.get("top").is_none_or(|p| p.along.is_none()) => &["seat", "top"],
        ("climb" | "put_down" | "squat", _) => &["top"],
        _ => &[],
    };
    names.iter().find(|p| c.points.contains_key(**p)).copied()
}

/// The point of a scene that what `i` does goes to, when it names a thing in
/// there as if that were a point (`yard.charkha`): the scene calls the places
/// of its things `charkha_seat`, `stand_charkha`.
fn in_a_scene(doc: &Document, nodes: &BTreeMap<NodeId, Node>, n: &Node, i: &Item, does: &str) -> Option<String> {
    let text = |i: &Item, k: &str| match i.params.get(k) {
        Some(Param::Text(s)) => Some(s.clone()),
        _ => None,
    };
    let to = text(i, "to")?;
    let name = Name::of(&to, nodes)?;
    let Part::Point(p) = &name.part else { return None };
    let c = part_of(doc, nodes, &name.node).filter(|c| !c.points.contains_key(p))?;
    // (It goes to a seat it sits down on next.)
    let mut next = n.items.iter().skip_while(|o| !std::ptr::eq(*o, i)).skip(1);
    let sits = next
        .find(|o| o.params.contains_key("do"))
        .is_some_and(|o| text(o, "to").as_ref() == Some(&to));
    let names: &[&str] = match does {
        "sit" => &["seat", "lie", "top"],
        "kneel" | "lie" => &["lie", "seat", "top"],
        "put_down" => &["top", "seat"],
        "climb" | "squat" => &["top"],
        "bring" | "touch" => &["handle", "grip", "top"],
        "walk" | "run" | "trot" | "gallop" if sits => &["seat", "lie", "stand"],
        "walk" | "run" | "trot" | "gallop" | "turn" => &["stand", "door", "seat"],
        _ => &[],
    };
    // (`chair_2`: `chair_2_seat`, or `chair_seat_2`.)
    let count = |s: &str| s.chars().all(|c| c.is_ascii_digit());
    let which = p.rsplit_once('_').filter(|(_, last)| count(last));
    let called = |name: &str| {
        let of = which.map(|(base, k)| format!("{base}_{name}_{k}"));
        let all = [Some(format!("{name}_{p}")), Some(format!("{p}_{name}")), of];
        all.into_iter().flatten().find(|p| c.points.contains_key(p))
    };
    let point = names.iter().find_map(|name| called(name))?;
    Some(format!("{}{point}", to.strip_suffix(p.as_str())?))
}

/// `doc` with lines that name a thing alone naming the point of it they mean.
/// None when there are none.
pub fn named(doc: &Document) -> Option<Document> {
    let mut out = doc.clone();
    let mut any = false;
    let mut look = |nodes: &BTreeMap<NodeId, Node>, into: &mut BTreeMap<NodeId, Node>| {
        for (id, n) in nodes.iter().filter(|(_, n)| !n.items.is_empty()) {
            for (k, i) in n.items.iter().enumerate() {
                for (key, v) in meant(doc, nodes, id, n, i) {
                    any = true;
                    let Some(i) = into.get_mut(id).and_then(|n| n.items.get_mut(k)) else {
                        continue;
                    };
                    match v {
                        Some(v) => i.params.insert(key.to_string(), Param::Text(v)),
                        None => i.params.remove(key),
                    };
                }
            }
        }
    };
    look(&doc.nodes, &mut out.nodes);
    for (name, c) in &doc.components {
        if let Some(into) = out.components.get_mut(name) {
            look(&c.nodes, &mut into.nodes);
        }
    }
    any.then_some(out)
}

/// Whether a hand does it, so that it may go to its owner's own mouth: who sits
/// or walks goes to what is not themselves.
fn by_hand(does: &str) -> bool {
    matches!(does, "pick_up" | "hold" | "bring" | "touch" | "put_down" | "throw")
}

/// What a figure has one of on each side that has a name without a side too:
/// the only one seen from the side, the middle of both, the ground below them.
const PAIRS: &[&str] = &["eye", "ear", "foot"];

/// A point of the figure `id` itself that what it does goes to: `mouth`, when
/// nothing around it is called so; of two, that of the arm that does it.
fn own(doc: &Document, nodes: &BTreeMap<NodeId, Node>, id: &str, n: &Node, i: &Item, to: &str) -> Option<String> {
    if Name::of(to, nodes).is_some() || !snap::may_name(to) {
        return None;
    }
    let side = match i.params.get("arm") {
        Some(Param::Text(s)) if s == "far" => "far",
        _ => "near",
    };
    // (Of what it has two of, seen from the front, that arm's own first.)
    let mut names = [to.to_string(), format!("{to}_{side}")];
    if PAIRS.contains(&to) {
        names.swap(0, 1);
    }
    match doc.components.get(&n.op) {
        Some(c) => (names.iter().find(|p| c.points.contains_key(*p))).map(|p| format!("{id}.{p}")),
        None => {
            let bone =
                |b: &&String| (n.items.iter()).any(|i| i.id.as_ref() == Some(*b) && i.params.contains_key("pivot"));
            (names.iter().find(bone)).map(|b| format!("{id}#{b}"))
        }
    }
}

/// What a hand takes that is only told where to go to take something
/// (`{do: pick_up, to: cup}`): that, and the point it is had by; not when a
/// list of the scene says where it is.
fn taken<'a>(doc: &'a Document, nodes: &BTreeMap<NodeId, Node>, to: &str) -> Option<(&'a Component, String)> {
    let name = Name::of(to, nodes)?;
    let c = part_of(doc, nodes, &name.node).filter(|c| c.tells() && c.points.contains_key(GRIP))?;
    let by = match &name.part {
        Part::Itself => format!("{to}.{GRIP}"),
        Part::Point(p) if p.starts_with(GRIP) => to.to_string(),
        _ => return None,
    };
    let bare = |id: &str| {
        let mut at = id.to_string();
        for _ in 0..nodes.len() {
            let Some(next) = nodes.get(&at).and_then(placed) else {
                break;
            };
            at = next.to_string();
        }
        at
    };
    let of = bare(&name.node);
    let mut listed = nodes.values().filter(|n| snap::is_list(n)).flat_map(|n| &n.items);
    let listed = listed.any(|i| match i.params.get("what") {
        Some(Param::Text(s)) => Name::of(s, nodes).is_some_and(|n| bare(&n.node) == of),
        _ => false,
    });
    (!listed).then_some((c, by))
}

/// What a line of `n` means by the names in it that say too little: its keys,
/// and what they are then (none: it means nothing by that).
fn meant(
    doc: &Document,
    nodes: &BTreeMap<NodeId, Node>,
    id: &str,
    n: &Node,
    i: &Item,
) -> Vec<(&'static str, Option<String>)> {
    let text = |k: &str| match i.params.get(k) {
        Some(Param::Text(s)) => Some(s.as_str()),
        _ => None,
    };
    // (A part, when it is named alone.)
    let alone = |s: Option<&str>| {
        let id = Name::of(s?, nodes).filter(|n| n.part == Part::Itself)?.node;
        part_of(doc, nodes, &id)
    };
    let (what, to) = (text("what"), text("to"));
    let mut out = Vec::new();
    if let Some(own) = to
        .filter(|_| text("do").is_some_and(by_hand))
        .and_then(|to| own(doc, nodes, id, n, i, to))
    {
        out.push(("to", Some(own)));
    }
    if let Some(point) = text("do").and_then(|does| in_a_scene(doc, nodes, n, i, does)) {
        out.push(("to", Some(point)));
    }
    let mut say = |k: &'static str, s: Option<&str>, point: &str| {
        out.extend(s.map(|s| (k, Some(format!("{s}.{point}")))));
    };
    if let Some(does) = text("do") {
        let grip = |c: &&Component| c.tells() && c.points.contains_key(GRIP);
        let takes = matches!(does, "pick_up" | "hold");
        // (What takes two hands is taken with both.)
        let both = |c: &Component| takes && c.points.contains_key(GRIP_FAR) && !i.params.contains_key("arm");
        if let Some((c, thing)) = to
            .filter(|_| takes && what.is_none())
            .and_then(|to| taken(doc, nodes, to))
        {
            out.extend([("what", Some(thing)), ("to", None)]);
            out.extend(both(c).then(|| ("arm", Some("both".into()))));
            return out;
        }
        if let Some(c) = alone(what).filter(grip) {
            say("what", what, GRIP);
            if both(c) {
                out.push(("arm", Some("both".into())));
                return out;
            }
        }
        if let Some(c) = alone(to) {
            match done_at(c, does, text("how")) {
                Some(p) => say("to", to, p),
                None if does == "pick_up" && grip(&c) => say("to", to, GRIP),
                None => {}
            }
        }
        return out;
    }
    if !snap::is_list(n) || i.params.contains_key("at") {
        return out;
    }
    let Some(thing) = alone(what).filter(|c| c.tells()) else {
        return out;
    };
    match alone(to).filter(|_| !i.params.contains_key("to_at")) {
        Some(other) => {
            if let Some((by, on)) = meet(thing, other) {
                say("what", what, by);
                say("to", to, on);
            }
        }
        None => {
            let on = to.and_then(|s| Name::of(s, nodes));
            if let Some(Name {
                node,
                part: Part::Point(p) | Part::Item(p),
            }) = on
                && let Some(by) = thing.goes_to(&p)
            {
                say("what", what, by);
                // (In the hand, it is where that has such things.)
                let (base, side) = sided(&p);
                let own = thing.held.as_deref().zip(side.filter(|_| base == "hand"));
                let there = |own: &String| part_of(doc, nodes, &node).is_some_and(|c| c.points.contains_key(own));
                let own = own.and_then(|(held, side)| places(held, side).find(there));
                if let Some(own) = own.filter(|_| !i.params.contains_key("to_at")) {
                    let of = to.and_then(|s| s.strip_suffix(p.as_str()));
                    out.extend(of.map(|of| ("to", Some(format!("{of}{own}")))));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_staff_slips_to_the_ground_but_not_one_that_leans_far() {
        assert_eq!((slips(20.0, 100.0, 100.0), slips(-20.0, 20.0, 100.0)), (20.0, -20.0));
        assert_eq!((slips(20.0, 50.0, 100.0), slips(90.0, 100.0, 100.0)), (0.0, 0.0));
        // (What is over a head is as upright as a cup.)
        assert!(upright("above") && upright("cup") && !upright("over") && !upright("tool"));
        // (A finer word says nothing here.)
        assert!(upright("cup.mug") && !upright("tool.cup") && !turned_for("pen.coin") && stands("staff.spear"));
        // (But of a staff: one that is walked with.)
        assert!(walks("staff.stick") && !walks("staff") && !walks("staff.spear") && !walks("tool.stick"));
        assert_eq!(
            places("tool.knife", "far").collect::<Vec<_>>(),
            ["knife_far", "tool_far"]
        );
    }

    /// What stands upright in a hand stays the way round it is whoever has it, but
    /// for what is turned to that one: a page, a shield, and what has a handle at its
    /// side.
    #[test]
    fn a_hand_has_most_things_either_way() {
        let part = |held: &str, grip: [f64; 2]| -> Component {
            serde_json::from_value(serde_json::json!({
                "output": "c", "nodes": {}, "held": held, "bounds": [-20, -60, 20, 0],
                "points": {"grip": {"at": grip, "angle": -90}, "foot": [0, 0]}}))
            .unwrap()
        };
        let either = |held: &str, grip| either_way(held, &part(held, grip));
        assert!(either("cup", [0.0, -30.0]) && either("cup.small", [4.0, -2.0]));
        assert!(either("bag", [6.0, -60.0]) && either("load", [-20.0, -20.0]) && either("staff", [0.0, -60.0]));
        assert!(!either("cup.handle", [30.0, -30.0]));
        let ahead = |held: &str, x| handle_ahead(held, &part(held, [x, -30.0]));
        assert_eq!(
            [ahead("cup.handle", 30.0), ahead("cup.pan", -30.0)],
            [Some(true), Some(false)]
        );
        assert_eq!(
            [ahead("cup.handle", 2.0), ahead("cup", 30.0), ahead("load.case", 30.0)],
            [None; 3]
        );
        assert!(!either("page.book", [0.0, -30.0]) && !either("shield", [0.0, -30.0]));
        // (Those turn with the hand.)
        assert!(!either("tool", [0.0, -30.0]) && !either("pen", [0.0, -30.0]));
    }

    /// A page turns to who reads it: from beside them it is narrow, one who
    /// faces us shows its back, and over a shoulder it is read.
    #[test]
    fn a_page_and_a_shield_are_turned_to_who_has_them() {
        let page = |us| side("page", false, us);
        assert_eq!(
            [page(None), page(Some(true)), page(Some(false))],
            [Some(1.0), Some(2.0), Some(0.0)]
        );
        let shield = |far, us| side("shield", far, us);
        assert_eq!([shield(false, None), shield(true, None)], [Some(0.0), Some(2.0)]);
        assert_eq!(
            [shield(true, Some(true)), shield(true, Some(false))],
            [Some(0.0), Some(2.0)]
        );
        assert_eq!(side("cup", false, None), None);
        // A phone at an ear lies on the cheek, that turns to the side.
        let ear = |to, us| side_at("page", to, us);
        assert_eq!([ear("ear", None), ear("ear_far", Some(true))], [Some(2.0), Some(1.0)]);
        assert_eq!((ear("eye", None), side_at("tool", "ear", None)), (None, None));
        // It leans toward us there, on one seen from the front, and only a
        // little out; one that is upside down stays so.
        for (off, right) in [(40.0, -14.0), (0.0, 0.0), (-150.0, -190.5), (150.0, 190.5)] {
            assert!(
                (tips_beside(off, 1.0) - right).abs() < 1e-9,
                "{off}: {}",
                tips_beside(off, 1.0)
            );
        }
        assert!((tips_beside(40.0, -1.0) - 14.0).abs() < 1e-9);
    }

    /// The lines of the list `l`, and of what `man` does, once their names
    /// say all they mean.
    fn lines(list: &str, does: &str) -> Vec<String> {
        let doc = Document::from_json(&format!(
            r#"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 2}}, "output": "man",
            "components": {{
              "man": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}},
                "points": {{"grip_near": [1, 1], "hand_far": [2, 1], "pen_near": [1, 2], "pen_far": [2, 2],
                  "head": [0, -9], "top": [0, -12], "ear": [0, -9], "ear_near": [1, -9], "ear_far": [2, -9],
                  "hip": [0, -5], "hip_near": [1, -5]}}}},
              "quill": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "pen", "points": {{"grip": [0, -8]}}}},
              "cup": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "cup",
                "points": {{"grip": [0, -8], "top": [0, -16]}}}},
              "sack": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "load",
                "points": {{"grip": [0, -8], "grip_far": [9, -8]}}}},
              "hat": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "sizes": {{"head": 7}}, "points": {{"head": [0, 0]}}}},
              "old": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"grip": [0, -8], "head": [0, 0]}}}},
              "chair": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"seat": [0, -90], "top": [0, -9]}}}},
              "yard": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"mat_seat": [0, 0], "stand_mat": [9, 9],
                "stand_wheel": [0, 0], "wheel_handle": [0, 0], "chair_seat_2": [0, 0], "stool_1_seat": [0, 0], "table_top": [0, 0],
                "spot": [0, 0], "spot_seat": [0, 0]}}}},
              "bed": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"lie": [0, -40], "top": {{"at": [0, -40], "along": "M-50 -40H50"}}}}}}}},
            "nodes": {{"man": {{"op": "man", "items": [{does}]}}, "cup1": {{"op": "cup"}}, "sack": {{"op": "sack"}},
              "quill1": {{"op": "quill"}},
              "put": {{"op": "transform", "inputs": {{"source": "cup1"}}}}, "hat1": {{"op": "hat"}}, "old1": {{"op": "old"}},
              "chair": {{"op": "chair"}}, "bed": {{"op": "bed"}}, "yard": {{"op": "yard"}}, "l": {{"op": "snap", "items": [{list}]}}}}}}"#
        ))
        .unwrap();
        let named = named(&doc).unwrap_or(doc);
        let items = named.nodes["l"].items.iter().chain(&named.nodes["man"].items);
        let text = |i: &Item, k: &str| match i.params.get(k) {
            Some(Param::Text(s)) => s.clone(),
            _ => "-".into(),
        };
        items
            .map(|i| format!("{} {} {}", text(i, "what"), text(i, "to"), text(i, "arm")))
            .collect()
    }

    /// A hand goes to its owner's own points; who sits or walks goes to what
    /// is not themselves.
    #[test]
    fn only_a_hand_goes_to_its_own_figure() {
        let said = lines(
            "",
            r#"{"do": "bring", "to": "head", "at": 1}, {"do": "sit", "to": "head", "at": 2},
               {"do": "walk", "to": "head", "at": 3}, {"do": "turn", "to": "left", "at": 4}"#,
        );
        assert_eq!(said, ["- man.head -", "- head -", "- head -", "- left -"]);
        // Of two ears to that on its side; to a hip, and to one it names.
        let said = lines(
            "",
            r#"{"do": "bring", "to": "ear", "at": 1}, {"do": "bring", "to": "ear", "arm": "far", "at": 2},
               {"do": "bring", "to": "ear_near", "arm": "far", "at": 3}, {"do": "bring", "to": "hip", "at": 4}"#,
        );
        let own = [
            "- man.ear_near -",
            "- man.ear_far far",
            "- man.ear_near far",
            "- man.hip -",
        ];
        assert_eq!(said, own);
    }

    #[test]
    fn a_hand_takes_hold_of_a_handle_points_at_a_switch_and_lies_flat_on_a_wall() {
        for to in [
            "wheel_handle",
            "yard.door_handle_2",
            "car#grip",
            "wheel_hand_near",
            "knob",
        ] {
            assert_eq!(touches(&Param::Text(to.into()), Some("hand")), "fist", "{to}");
        }
        for to in ["switch", "map.city_2", "handsaw", "grip.lamp", "wall"] {
            assert_eq!(touches(&Param::Text(to.into()), None), "point", "{to}");
            assert_eq!(touches(&Param::Text(to.into()), Some("hand")), "flat", "{to}");
        }
        assert_eq!(touches(&Param::Vector(vec![3.0, 4.0]), None), "point");
    }

    /// A thing that stands in a scene is named as one of the film's own is.
    #[test]
    fn a_thing_in_a_scene_is_named_by_what_is_done_there() {
        let said = lines(
            "",
            r#"{"do": "walk", "to": "yard.mat", "at": 1}, {"do": "sit", "to": "yard.mat", "at": 2},
               {"do": "walk", "to": "yard.wheel", "at": 3}, {"do": "touch", "to": "yard.wheel", "at": 4},
               {"do": "sit", "to": "yard.chair_2", "at": 5}, {"do": "sit", "to": "yard.stool", "at": 6},
               {"do": "put_down", "to": "yard.table", "at": 7}, {"do": "walk", "to": "yard.spot", "at": 8},
               {"do": "bring", "to": "yard.lamp", "at": 9}"#,
        );
        assert_eq!(
            said,
            [
                "- yard.mat_seat -",
                "- yard.mat_seat -",
                "- yard.stand_wheel -",
                "- yard.wheel_handle -",
                "- yard.chair_seat_2 -",
                "- yard.stool -",
                "- yard.table_top -",
                "- yard.spot -",
                // (There is no such thing.)
                "- yard.lamp -",
            ]
        );
    }

    /// Who goes to a thing to pick it up picks that up.
    #[test]
    fn a_hand_takes_what_it_goes_to() {
        let does = r#"{"do": "pick_up", "to": "cup1", "at": 1}, {"do": "pick_up", "to": "put.grip", "at": 2},
            {"do": "hold", "to": "sack"}, {"do": "pick_up", "to": "sack", "arm": "far", "at": 3},
            {"do": "pick_up", "to": "cup1.top", "at": 4}, {"do": "pick_up", "to": "old1", "at": 5},
            {"do": "pick_up", "to": "chair", "at": 6}"#;
        assert_eq!(
            lines("", does),
            [
                "cup1.grip - -",
                "put.grip - -",
                "sack.grip - both",
                "sack.grip - far",
                // (Not a part that doesn't say how it is held, nor by another
                // point.)
                "- cup1.top -",
                "- old1 -",
                "- chair -",
            ]
        );
        // A list has it in the hand already.
        let said = lines(r#"{"what": "put.grip", "to": "man.hand_far", "from": 1}"#, does);
        assert_eq!(said[1..4], ["- cup1.grip -", "- put.grip -", "sack.grip - both"]);
    }

    #[test]
    fn a_part_that_says_how_it_is_used_may_be_named_alone() {
        let said = lines(
            r#"{"what": "cup1", "to": "man"}, {"what": "put", "to": "man.grip_near"}, {"what": "hat1", "to": "man"},
               {"what": "cup1", "to": "man.top"}, {"what": "cup1", "at": [0, 0], "to": "man.grip_near"},
               {"what": "old1", "to": "man.grip_near"}, {"what": "old1", "to": "man"}, {"what": "hat1", "to": [4, 4]},
               {"what": "quill1", "to": "man"}, {"what": "quill1", "to": "man.hand_far"},
               {"what": "cup1", "to": "man.hand_far"}, {"what": "quill1", "to": "man.pen_far"}"#,
            r#"{"do": "pick_up", "what": "cup1", "at": 1}, {"do": "pick_up", "what": "sack", "at": 2},
               {"do": "pick_up", "what": "sack", "arm": "far", "at": 3}, {"do": "sit", "to": "chair", "at": 4},
               {"do": "put_down", "to": "chair", "at": 5}, {"do": "pick_up", "what": "old1", "at": 6},
               {"do": "hold", "what": "sack"}, {"do": "bring", "to": "head", "at": 7}, {"do": "bring", "to": "grip", "at": 8},
               {"do": "put_down", "to": "nowhere", "at": 9}, {"do": "put_down", "to": "bed", "at": 9},
               {"do": "lie", "to": "bed"}, {"do": "sit", "how": "out", "to": "bed", "at": 9}, {"do": "kneel", "to": "chair"},
               {"do": "squat", "to": "bed"}, {"do": "sit", "to": "cup1"}"#,
        );
        assert_eq!(
            said,
            [
                "cup1.grip man.grip_near -",
                "put.grip man.grip_near -",
                "hat1.head man.head -",
                // (It stands there.)
                "cup1 man.top -",
                "cup1 man.grip_near -",
                // (Those that say nothing are as they were written.)
                "old1 man.grip_near -",
                "old1 man -",
                "hat1 - -",
                // (A hand has its own place for some.)
                "quill1.grip man.pen_near -",
                "quill1.grip man.pen_far -",
                "cup1.grip man.hand_far -",
                "quill1.grip man.pen_far -",
                "cup1.grip - -",
                "sack.grip - both",
                "sack.grip - far",
                "- chair.seat -",
                // (Not on its back.)
                "- chair.seat -",
                "old1 - -",
                "sack.grip - both",
                // (A place on itself, when nothing else is called so.)
                "- man.head -",
                "- man.grip_near -",
                "- nowhere -",
                "- bed.top -",
                "- bed.lie -",
                "- bed.lie -",
                "- chair.seat -",
                "- bed.top -",
                "- cup1.top -",
            ]
        );
    }
}
