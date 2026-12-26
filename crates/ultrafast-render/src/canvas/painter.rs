//! Draws scenes ([`super::paint`]) on the GPU.

use super::cuts::Cut;
use super::paint::{Area, Packed, Scene, TILE};
use super::*;
use std::cell::LazyCell;
use std::sync::LazyLock;

/// Bytes one run may use for entries, pieces and marks: what needs more is
/// drawn in bands. With little memory free it makes do with less, down to
/// the second.
const SCRATCH: u64 = 1 << 30;
const LEAST_SCRATCH: u64 = 48 << 20;
/// Lines and texels of soft pictures the GPU first has room for.
const LINES: usize = 1 << 20;
const TEXELS: usize = 1 << 20;
/// A buffer of so many bytes gets a quarter of them to spare, smaller ones as
/// much again.
const LARGE: usize = 64 << 20;
/// Pictures of other groups a scene may show: a kernel's inputs.
pub(super) const PICTURES: usize = 16;
/// How deep scopes may be, and one, for the two of each kernel that keeps
/// something of all that a tile or a texel is in: the second takes longer, and
/// memory for each of the card's threads, so only scenes that deep get it.
const LEVELS: [usize; 2] = [16, MOST_SCOPES + 1];
// (canvas_tiles.slang has a bit for each in a word.)
const _: () = assert!(LEVELS[0] < LEVELS[1] && LEVELS[1] <= 32);

const BASE: &str = include_str!("../../shaders/canvas.slang");
const PUT: &str = concat!(
    include_str!("../../shaders/canvas.slang"),
    include_str!("../../shaders/canvas_put.slang")
);
const CUT: &str = concat!(
    include_str!("../../shaders/canvas.slang"),
    include_str!("../../shaders/canvas_lines.slang")
);
const ROWS: &str = concat!(
    include_str!("../../shaders/canvas.slang"),
    include_str!("../../shaders/canvas_rows.slang")
);
const BLUR: &str = concat!(
    include_str!("../../shaders/canvas.slang"),
    include_str!("../../shaders/canvas_soft.slang")
);

const COPY: &str = concat!(
    include_str!("../../shaders/canvas.slang"),
    include_str!("../../shaders/canvas_copy.slang")
);
const MEAN: &str = include_str!("../../shaders/canvas_mean.slang");

/// The start of a part of the library that reads its params from the run's data
/// instead of a dispatch's.
const WORDS: &str = "namespace cv {\n\
    struct Words { int none; __subscript(uint i) -> float { get { return asfloat(B5[i]); } } };\n\
    static const Words P = { 0 };\n\
    float pf(uint i) { return asfloat(B5[i]); }\n\
    float2 pf2(uint i) { return float2(pf(i), pf(i + 1)); }\n\
    float4 pf4(uint i) { return float4(pf(i), pf(i + 1), pf(i + 2), pf(i + 3)); }\n\
    int pi(uint i) { return int(pf(i) + 0.5); }\n";
/// What a tile is painted with: the library's own functions.
static PAINT: LazyLock<String> = LazyLock::new(|| {
    let lib = include_str!("../../shaders/lib.slang");
    let at = |what: &str| lib.find(what).expect("a part of the library");
    let line = "// ----------------------------------------------------------------";
    let ops = &lib[at(&format!("{line} generators"))..at(&format!("{line} warps"))];
    let textures = include_str!("../../shaders/textures.slang");
    let cover = include_str!("../../shaders/canvas_cover.slang");
    let items = include_str!("../../shaders/canvas_items.slang");
    let state = include_str!("../../shaders/canvas_state.slang");
    format!("{BASE}\n{WORDS}{ops}\n{textures}\n}}\n{cover}\n{items}\n{state}\n")
});
static STEPS: LazyLock<String> = LazyLock::new(|| {
    let steps = include_str!("../../shaders/canvas_steps.slang");
    format!("#define PAINTERS {}\n{steps}", paint::PAINTERS)
});
/// Tiles that one threadgroup of `canvas_tiles` works on, at most, with a thread
/// for each sample of a tile, and one for what holds still there. (More would
/// find room, but hardly two tiles are alike, and threads that run together wait
/// for each other.)
const SLOTS: usize = 4;
/// Words of which words of their marks have any.
const SOME: usize = 128;
const TILES_NAMES: [&str; 2] = ["canvas_tiles", "canvas_tiles_deep"];
static TILES: LazyLock<[String; 2]> = LazyLock::new(|| LEVELS.map(tiles_code));
fn tiles_code(deep: usize) -> String {
    let cover = include_str!("../../shaders/canvas_cover.slang");
    let state = include_str!("../../shaders/canvas_state.slang");
    let tiles = include_str!("../../shaders/canvas_tiles.slang");
    let each = |f: fn(Draw) -> u32| DRAWS.map(|d| f(d).to_string()).join(", ");
    format!(
        "{BASE}\n#define GROUP 32\n#define SLOTS {SLOTS}\n#define SOME {SOME}\n#define DEEP {deep}\n{cover}{state}{}\n\
         // What each of the others can do, how many threadgroups of it paint a\n\
         // tile, how much all but the last keep at most, and how much that one\n\
         // does.\n\
         static const uint CAN[REST] = {{ {} }};\n\
         static const uint PARTS[REST] = {{ {} }};\n\
         static const uint OTHERS[3] = {{ {} }};\n\
         static const uint MOST[3] = {{ {} }};\n{tiles}",
        *STEPS,
        each(Draw::can),
        each(|d| (TILE as u32 / d.side).pow(2)),
        DEEPER.map(|n| n.to_string()).join(", "),
        DEEPEST.map(|n| n.to_string()).join(", "),
    )
}
static MASKS: LazyLock<String> = LazyLock::new(|| {
    let cover = include_str!("../../shaders/canvas_cover.slang");
    let masks = include_str!("../../shaders/canvas_masks.slang");
    format!("{BASE}{cover}{}{masks}", *STEPS)
});
static COUNT: LazyLock<String> = LazyLock::new(|| {
    let count = include_str!("../../shaders/canvas_count.slang");
    format!("{BASE}{}{count}", *STEPS)
});
const DRAW: &str = include_str!("../../shaders/canvas_draw.slang");

/// A painter that goes by a tile's steps, and what it keeps track of for each
/// texel: the less that is, the more tiles the card works on at once.
#[derive(Debug, Clone, Copy)]
struct Draw {
    name: &'static str,
    /// How many things may be drawn aside, one in another.
    aside: u32,
    /// How many shares of what lies below may be put aside at a time.
    shares: u32,
    /// How many fronts of pairs whose rest is drawn.
    fronts: u32,
    samples: bool,
    /// More than flat and lit shapes and gradients.
    things: bool,
    /// What is blended with what lies below, where that is opaque in the end.
    blends: bool,
    /// In any case.
    every: bool,
    /// Texels a threadgroup paints, across and down: all of a tile's, or, where
    /// what is kept of them is more than a threadgroup should share, a part's.
    side: u32,
}

/// From the simplest on: a tile is painted by the first that can. (Where more
/// than one does all that a kind of film needs, that is for the time it takes:
/// the less one keeps, the more of its threads a card runs at once. Tiles deep
/// in layers have hundreds of steps, and one that keeps twice as much takes
/// twice as long for each.)
const DRAWS: [Draw; paint::PAINTERS - 1] = {
    const FLAT: Draw = Draw {
        name: "canvas_draw",
        aside: 0,
        shares: 0,
        fronts: 0,
        samples: false,
        things: false,
        blends: false,
        every: false,
        side: TILE as u32,
    };
    const ONE: Draw = Draw {
        aside: 1,
        shares: 1,
        things: true,
        ..FLAT
    };
    const MIXED: Draw = Draw {
        name: "canvas_draw_mixed",
        samples: true,
        blends: true,
        ..ONE
    };
    [
        FLAT,
        Draw {
            name: "canvas_draw_things",
            things: true,
            ..FLAT
        },
        Draw {
            name: "canvas_draw_aside",
            ..ONE
        },
        Draw {
            name: "canvas_draw_samples",
            samples: true,
            ..ONE
        },
        Draw {
            name: "canvas_draw_blends",
            blends: true,
            ..ONE
        },
        Draw {
            name: "canvas_draw_pairs",
            fronts: 1,
            ..ONE
        },
        MIXED,
        Draw {
            name: "canvas_draw_most",
            aside: 3,
            fronts: 2,
            side: 8,
            ..MIXED
        },
        Draw {
            name: "canvas_draw_more",
            aside: 3,
            shares: 3,
            fronts: 2,
            ..MIXED
        },
        Draw {
            name: "canvas_draw_deep",
            aside: 4,
            shares: 4,
            fronts: 3,
            side: 8,
            ..MIXED
        },
        Draw {
            name: "canvas_draw_deeper",
            aside: DEEPER[0],
            shares: DEEPER[1],
            fronts: DEEPER[2],
            side: 8,
            ..MIXED
        },
        Draw {
            name: "canvas_draw_all",
            aside: DEEPEST[0],
            shares: DEEPEST[1],
            fronts: DEEPEST[2],
            every: true,
            side: 8,
            ..MIXED
        },
    ]
};
/// Things aside, shares and fronts that the last of them keeps, and that all
/// others make do with.
const DEEPEST: [u32; 3] = [14, 16, 15];
const DEEPER: [u32; 3] = [6, 8, 8];

impl Draw {
    /// What it can do, as canvas_steps.slang has it.
    fn can(self) -> u32 {
        let many = |n: u32, bits: u32| (1 << n.min(bits)) - 1;
        let keeps = [self.aside, self.shares, self.fronts];
        let more = |than: [u32; 3]| (0..3).any(|k| keeps[k] > than[k]) as u32;
        many(self.aside, 4)
            | many(self.shares, 4) << 4
            | many(self.fronts, 3) << 8
            | (self.samples as u32) << 11
            | (self.things as u32) << 12
            | (self.blends as u32) << 13
            | (self.every as u32) << 14
            | more([4, 4, 3]) << 15
            | more(DEEPER) << 16
    }

    fn code(self, class: usize) -> String {
        let mut c = format!(
            "#define CLASS {class}\n#define ACROSS {}\n#define ASIDE {}\n#define SHARED {}\n#define FRONTS {}\n",
            self.side, self.aside, self.shares, self.fronts
        );
        for (on, name) in [
            (self.samples, "SAMPLED"),
            (self.things, "FULLY"),
            (self.blends, "MIXES"),
            (self.every, "EVERY"),
        ] {
            if on {
                c += &format!("#define {name} 1\n");
            }
        }
        format!("{c}{}{}\n{DRAW}", *PAINT, *STEPS)
    }
}

/// Each texel looks at its tile's items itself: those of all tiles, or
/// (`LEFT`) of those left by the painters that go by steps. Made of all that a
/// scene may hold: the same for every film, as it takes the longest to compile.
fn by_texel(left: bool, deep: usize) -> String {
    let marks = include_str!("../../shaders/canvas_marks.slang");
    let paint = include_str!("../../shaders/canvas_paint.slang");
    let (left, steps) = match left {
        true => ("#define LEFT 1\n", STEPS.as_str()),
        false => ("", ""),
    };
    let of = LEVELS[deep];
    format!(
        "{left}#define SCOPED {of}\n#define GROUP 256\n#define SLOTS 1\n{}{marks}{steps}{paint}",
        *PAINT
    )
}
const BY_TEXEL_NAMES: [[&str; 2]; 2] = [
    ["canvas_paint", "canvas_paint_deep"],
    ["canvas_paint_left", "canvas_paint_left_deep"],
];
/// What soft pictures are blurred from.
static SHARP: LazyLock<String> = LazyLock::new(|| {
    let marks = include_str!("../../shaders/canvas_marks.slang");
    let sharp = include_str!("../../shaders/canvas_sharp.slang");
    let textures = include_str!("../../shaders/textures.slang");
    let cover = include_str!("../../shaders/canvas_cover.slang");
    format!("{BASE}#define GROUP 256\n#define SLOTS 1\n{WORDS}{textures}\n}}\n{cover}{marks}{sharp}")
});

/// The kernels canvases with so many scopes in one another are drawn with, for
/// compiling ahead.
pub(crate) fn kernels(scopes: usize) -> Vec<(String, String)> {
    let mut all: Vec<(String, String)> = [
        ("canvas_put", PUT),
        ("canvas_lines", CUT),
        ("canvas_rows", ROWS),
        ("canvas_masks", &MASKS),
        ("canvas_blur", BLUR),
        ("canvas_copy", COPY),
        ("canvas_sharp", &SHARP),
        ("canvas_mean", MEAN),
    ]
    .map(|(n, c)| (n.to_string(), c.to_string()))
    .into();
    // (Frames of a deep one may be less so.)
    for k in 0..=(scopes >= LEVELS[0]) as usize {
        all.push((TILES_NAMES[k].to_string(), TILES[k].clone()));
        all.push((BY_TEXEL_NAMES[1][k].to_string(), by_texel(true, k)));
    }
    all.extend(DRAWS.iter().enumerate().map(|(k, d)| (d.name.to_string(), d.code(k))));
    all
}

/// Which of the painters that go by steps may be needed ([`DRAWS`]), a bit each.
fn takes(scene: &Scene) -> u32 {
    let plain = |i: &paint::Item| {
        use paint::What::*;
        i.texture.is_none() && matches!(i.what, Shape { .. } | Fill | Made(0 | 1))
    };
    let blends = |s: &paint::Scope| s.kind & 127 == paint::BLEND && s.kind >> 8 != 0;
    // Which of them have something in them that is blended with what is below
    // that, or a matte.
    let mut mixes = vec![false; scene.scopes.len()];
    let mut matted = vec![false; scene.scopes.len()];
    for s in &scene.scopes[1..] {
        mixes[s.parent as usize] |= blends(s);
        matted[s.parent as usize] |= s.kind & 127 == paint::MATTE;
    }
    // How many of the scopes around each are drawn aside, put a share aside, are
    // pairs, itself too. (A scope comes after the one it is in.)
    let mut deep = vec![[0, matted[0] as u32, 0]; scene.scopes.len()];
    let mut most = deep[0];
    let mut things = !scene.items.iter().all(plain);
    for (k, s) in scene.scopes.iter().enumerate().skip(1) {
        let (what, by) = (s.kind & 127, s.kind >> 8);
        let fades = matches!(what, paint::FADE | paint::BLEND) && by == 0 && !mixes[k];
        things |= what == paint::CHANGE;
        // (A pair may come to a shape that cuts out the rest, as a matte does.)
        let cuts = what == paint::BOTH && by == paint::COMPOSITE;
        let here = [!fades, fades || matted[k] || cuts, what == paint::BOTH];
        let outer = deep[s.parent as usize];
        deep[k] = [0, 1, 2].map(|n| outer[n] + here[n] as u32);
        most = [0, 1, 2].map(|n| most[n].max(deep[k][n]));
    }
    let blended = mixes.contains(&true);
    let needs = Draw {
        name: "",
        aside: most[0],
        shares: most[1],
        fronts: most[2],
        samples: scene.samples > 1,
        things,
        blends: blended,
        every: blended,
        side: 0,
    };
    // One is needed if none of those before it can do all that it can of that.
    let first = |of: u32| DRAWS.iter().position(|d| of & !d.can() == 0);
    let needed = (0..DRAWS.len()).filter(|&k| first(needs.can() & DRAWS[k].can()) == Some(k));
    needed.map(|k| 1 << k).sum()
}

/// What the painter draws with.
pub(super) struct Gpu<'a> {
    pub device: &'a Device,
    pub kernels: &'a KernelCache,
    pub placeholder: &'a Texture,
    /// Which frame it is, for what lasts one.
    pub frame: u64,
    /// And which of its samples, when each is laid out alone: what the others
    /// drew for themselves is not needed any more.
    pub turn: usize,
    /// Bytes of pictures a scene may copy.
    pub copies: u64,
}

impl Gpu<'_> {
    fn tool(&self, name: &str, code: &str) -> Result<Kernel, RenderError> {
        let most = super::check::THREADS;
        let tool = self.kernels.tool(name, code).and_then(|k| match k.most_threads() {
            n if n < most => Err(format!("`{name}` has room for {n} threads in a group, not {most}")),
            _ => Ok(k),
        });
        tool.map_err(|e| {
            // (Halted, or with no compiler, nothing is drawn any other way.)
            match ultrafast_gpu::may_go_on() {
                Err(e) => e.into(),
                Ok(()) => super::give_up(&e),
            }
        })
    }

    /// How large a buffer a kernel may read. (A driver on the CPU says 128
    /// MB, but reads up to what it gives one allocation, 2 GB: past that,
    /// pictures came out wrong.)
    fn largest(&self) -> u64 {
        match self.device.is_cpu() {
            true => self.device.max_buffer().max((1 << 31) - 1),
            false => self.device.max_buffer(),
        }
    }
}

/// Things kept on the GPU by name, all in one buffer: those worth keeping from
/// its start on, those of one frame from its end down.
struct Shelf {
    buf: Buffer,
    room: usize,
    used: usize,
    at: HashMap<u64, usize>,
    /// The frame (and its turn) the others are of, where they start and which
    /// they are.
    turn: (u64, usize),
    loose: usize,
    loose_at: HashMap<u64, usize>,
}

/// Whether `needs` bytes are more than the GPU reads at once.
fn too_much(needs: u64, most: u64) -> Result<(), RenderError> {
    match needs > most {
        true => Err(RenderError::TooMuchAtOnce(
            String::new(),
            needs.div_ceil(1 << 20),
            most >> 20,
        )),
        false => Ok(()),
    }
}

/// Something to be put on a shelf.
#[derive(Debug, Clone, Copy)]
struct Thing {
    id: u64,
    len: usize,
    /// Later frames may want it, too.
    keep: bool,
}

/// Finds a place for each of `things` (each `unit` bytes a piece long): where
/// it is, and whether it has to be put there still.
fn place(
    shelf: &mut Option<Shelf>,
    gpu: &Gpu,
    unit: usize,
    least: usize,
    things: &[Thing],
) -> Result<Vec<(usize, bool)>, RenderError> {
    let mut fresh = true;
    let turn = (gpu.frame, gpu.turn);
    if let Some(s) = shelf {
        fresh = false;
        if s.turn != turn {
            (s.turn, s.loose) = (turn, s.room);
            s.loose_at.clear();
        }
        let mut seen = std::collections::HashSet::new();
        let new = |t: &&Thing| !s.at.contains_key(&t.id) && !s.loose_at.contains_key(&t.id) && seen.insert(t.id);
        let len: usize = things.iter().filter(new).map(|t| t.len).sum();
        if s.used + len > s.loose {
            fresh = true;
        }
    }
    if fresh {
        // Only what is wanted now is put in again.
        let mut seen = std::collections::HashSet::new();
        let len: usize = things.iter().filter(|t| seen.insert(t.id)).map(|t| t.len).sum();
        too_much((len * unit) as u64, gpu.largest())?;
        let room = match len * unit < LARGE {
            true => (len * 2).next_power_of_two().max(least),
            false => len + len / 4,
        };
        // (With room to spare only as far as a kernel can read it.)
        let room = room.min((gpu.largest() / unit as u64) as usize).max(len);
        *shelf = None;
        *shelf = Some(Shelf {
            buf: gpu.device.create_private_buffer(room * unit)?,
            room,
            used: 0,
            at: HashMap::new(),
            turn,
            loose: room,
            loose_at: HashMap::new(),
        });
    }
    let s = shelf.as_mut().expect("made");
    let mut out = Vec::with_capacity(things.len());
    for t in things {
        if let Some(at) = s.at.get(&t.id).or_else(|| s.loose_at.get(&t.id)) {
            out.push((*at, false));
            continue;
        }
        let at = match t.keep {
            true => {
                s.used += t.len;
                s.at.insert(t.id, s.used - t.len);
                s.used - t.len
            }
            false => {
                s.loose -= t.len;
                s.loose_at.insert(t.id, s.loose);
                s.loose
            }
        };
        out.push((at, true));
    }
    Ok(out)
}

/// Rows of pictures side by side, one under the other.
#[derive(Debug, Clone, Default)]
struct Rows {
    /// Where each starts, how tall it is, how much of it is taken.
    rows: Vec<[u32; 3]>,
    down: u32,
}

impl Rows {
    /// Where a picture of this size goes, in rows of `wide` texels: the lowest
    /// row that has room, unless it would be a quarter empty (`tight`: even
    /// then); else a new one.
    fn put(&mut self, wide: u32, tight: bool, [w, h]: [u32; 2]) -> [u32; 2] {
        let fits = |r: &&mut [u32; 3]| h <= r[1] && (tight || r[1] - h <= r[1] / 4) && r[2] + w <= wide;
        if let Some(r) = self.rows.iter_mut().filter(fits).min_by_key(|r| r[1]) {
            r[2] += w;
            return [r[2] - w, r[0]];
        }
        let row = [self.down, h.next_multiple_of(TILE as u32), w];
        self.rows.push(row);
        self.down += row[1];
        [0, row[0]]
    }
}

/// Soft pictures on the GPU by name, side by side in one texture: those worth
/// keeping from its top on, those of one frame from its bottom up.
struct Atlas {
    tex: Texture,
    /// Nothing was put in it so far: it holds whatever its memory held.
    fresh: bool,
    /// Its rows take what they can, however tall.
    tight: bool,
    kept: Rows,
    at: HashMap<u64, [u32; 2]>,
    /// The frame (and its turn) the others are of.
    turn: (u64, usize),
    loose: Rows,
    loose_at: HashMap<u64, [u32; 2]>,
}

/// Something to be put there.
#[derive(Debug, Clone, Copy)]
struct Flat {
    id: u64,
    size: [u32; 2],
    keep: bool,
}

impl Atlas {
    /// Texels across, at least, and across and down, at most.
    const WIDE: u32 = 4096;
    const MOST: u32 = 16384;

    /// Places for `things`, and whether each has to be put there still; none
    /// if there is no room for them.
    fn take(&mut self, things: &[Flat], turn: (u64, usize)) -> Option<Vec<([u32; 2], bool)>> {
        if self.turn != turn {
            self.turn = turn;
            self.loose = Rows::default();
            self.loose_at.clear();
        }
        let [wide, tall] = across_down(&self.tex);
        if things.iter().any(|t| t.size[0] > wide) {
            return None;
        }
        let mut out = vec![([0; 2], false); things.len()];
        for k in tallest_first(things) {
            let t = &things[k];
            let known = self.at.get(&t.id).or_else(|| self.loose_at.get(&t.id));
            out[k] = match known {
                Some(at) => (*at, false),
                None if t.keep => {
                    let at = self.kept.put(wide, self.tight, t.size);
                    self.at.insert(t.id, at);
                    (at, true)
                }
                None => {
                    // (A row's pictures stand on its lower edge.)
                    let [x, y] = self.loose.put(wide, self.tight, t.size);
                    let at = [x, tall.checked_sub(y + t.size[1])?];
                    self.loose_at.insert(t.id, at);
                    (at, true)
                }
            };
        }
        (self.kept.down + self.loose.down <= tall).then_some(out)
    }
}

/// A texture's texels across and down, and its bytes.
fn across_down(t: &Texture) -> [u32; 2] {
    [t.desc().width, t.desc().height]
}

fn bytes_of(t: &Texture) -> u64 {
    let [w, h] = across_down(t);
    w as u64 * h as u64 * t.desc().format.bytes_per_pixel() as u64
}

fn tallest_first(things: &[Flat]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..things.len()).collect();
    order.sort_by_key(|k| (std::cmp::Reverse(things[*k].size[1]), *k));
    order
}

/// Finds a place in `atlas` for each of `things`: where it is, and whether it
/// has to be put there still. `least`: texels it has room for at first.
fn spread(
    atlas: &mut Option<Atlas>,
    gpu: &Gpu,
    format: PixelFormat,
    (least, most): (usize, u32),
    things: &[Flat],
) -> Result<Vec<([u32; 2], bool)>, RenderError> {
    let turn = (gpu.frame, gpu.turn);
    if let Some(found) = atlas.as_mut().and_then(|a| a.take(things, turn)) {
        return Ok(found);
    }
    // Only what is wanted now is put in again.
    let widest = things.iter().map(|t| t.size[0]).max().unwrap_or(1);
    let order = tallest_first(things);
    let down = |wide: u32, tight: bool| {
        let mut seen = std::collections::HashSet::new();
        let (mut kept, mut loose) = (Rows::default(), Rows::default());
        for t in order.iter().map(|k| &things[*k]).filter(|t| seen.insert(t.id)) {
            let rows = if t.keep { &mut kept } else { &mut loose };
            rows.put(wide, tight, t.size);
        }
        kept.down + loose.down
    };
    // (No longer than it is wide, with a rest to spare.)
    // Its sides are powers of two: where a texel is in it, is exact.
    let mut wide = widest.next_power_of_two().max(Atlas::WIDE).min(most);
    let mut tall = down(wide, false);
    while tall > wide && wide < most {
        wide = (wide * 2).min(most);
        tall = down(wide, false);
    }
    let tight = tall > most;
    if tight {
        tall = down(wide, true);
    }
    let texel = format.bytes_per_pixel() as u64;
    if wide > most || tall > most {
        let bytes = |down: u32| wide as u64 * down as u64 * texel;
        too_much(bytes(tall), bytes(most).min(bytes(tall) - 1))?;
    }
    let bytes = (wide as u64 * tall as u64 * texel) as usize;
    let room = match bytes < LARGE {
        true => (tall * 2).max((least / wide as usize) as u32),
        false => tall + tall / 8,
    };
    let room = room.max(TILE as u32).next_power_of_two().min(most);
    // (The old one goes first: both at once may not fit.)
    *atlas = None;
    let tex = gpu.device.create_texture(TextureDesc {
        width: wide,
        height: room,
        format,
        cpu_readable: false,
    })?;
    let made = atlas.insert(Atlas {
        tex,
        fresh: true,
        tight,
        kept: Rows::default(),
        at: HashMap::new(),
        turn,
        loose: Rows::default(),
        loose_at: HashMap::new(),
    });
    Ok(made.take(things, turn).expect("room for them"))
}

/// A scene on the GPU, ready to be drawn (at any of its samples).
#[derive(Clone)]
pub(crate) struct Ready {
    data: Buffer,
    /// Where its data starts there (bytes).
    at: usize,
    bands: Vec<paint::Band>,
    lines: Buffer,
    /// Its soft pictures: those with colors of their own, the others.
    pub softs: [Texture; 2],
    copied: Option<Buffer>,
    /// Pictures to copy there as it is drawn, and where to.
    copies: Vec<(paint::Copied, usize)>,
    /// It goes into a buffer, to be blurred.
    soft: bool,
    /// Which of the painters that go by steps it may take ([`takes`]).
    draws: u32,
    /// Which of [`LEVELS`] its scopes need.
    deep: usize,
    area: Area,
}

/// Draws scenes: its buffers, and what it keeps on the GPU between frames.
#[derive(Default)]
pub(crate) struct Painter {
    /// Bytes one run may use, if it is not to be as many as there are.
    pub scratch: Option<u64>,
    /// Lines and texels it has room for at first, if not as many as usual.
    pub least: Option<usize>,
    /// Bytes of pictures a scene may copy, if not as many as usual.
    pub copies_most: Option<u64>,
    /// How wide and tall what its soft pictures are kept in may be, if not as
    /// large as any GPU can read.
    pub widest: Option<u32>,
    /// No tile's steps are worked out first: each texel looks at its tile's
    /// items itself.
    pub plain: bool,
    /// Where it adds up how many tiles each of [`DRAWS`] was given, and how many
    /// were left ([`Self::count_tiles`]).
    count: Option<Buffer>,
    lines: Option<Shelf>,
    /// Soft pictures: those with colors of their own, those that are one number
    /// a texel.
    softs: [Option<Atlas>; 2],
    copied: Option<Shelf>,
    entries: Option<Buffer>,
    pieces: Option<Buffer>,
    marks: Option<Buffer>,
    steps: Option<Buffer>,
    masks: Option<Buffer>,
    /// Where soft pictures are drawn before they are blurred.
    sharp: Option<Buffer>,
    /// How many pictures were copied.
    copies: u64,
    /// The frame's data, how much of it is this frame's, which frame that is.
    data: Option<(Buffer, usize, u64)>,
}

/// `buf` with room for `bytes`.
fn room(gpu: &Gpu, buf: &mut Option<Buffer>, bytes: u64) -> Result<Buffer, GpuError> {
    let bytes = bytes.max(256) as usize;
    if buf.as_ref().is_none_or(|b| b.len() < bytes) {
        // (The old one goes first: both at once may not fit.)
        *buf = None;
        // With some to spare, in no more than a kernel can read.
        let spare = (bytes + bytes / 4).next_multiple_of(1 << 16);
        let size = spare.min(gpu.device.max_buffer() as usize).max(bytes);
        *buf = Some(gpu.device.create_private_buffer(size)?);
    }
    Ok(buf.clone().expect("made"))
}

impl Painter {
    /// Lets go of what is on the GPU.
    pub fn release(&mut self) {
        *self = Painter {
            scratch: self.scratch,
            least: self.least,
            copies_most: self.copies_most,
            widest: self.widest,
            plain: self.plain,
            count: self.count.take(),
            ..Default::default()
        };
    }

    /// From here on, adds up how many tiles each painter is given.
    pub fn count_tiles(&mut self, device: &Device) -> Result<(), GpuError> {
        let all = [0; paint::PAINTERS * 4];
        self.count = Some(device.create_buffer(all.len(), Some(&all))?);
        Ok(())
    }

    /// How many each was given since then: those of [`DRAWS`], from the simplest
    /// on, and the one that is left the rest.
    pub fn tiles(&self, device: &Device) -> Vec<u32> {
        let Some(count) = &self.count else {
            return Vec::new();
        };
        let bytes = device.read_buffer(count, count.len());
        let each = bytes.chunks_exact(4);
        each.map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// GPU bytes held between frames.
    pub fn bytes(&self) -> u64 {
        let of = |b: &Option<Buffer>| b.as_ref().map_or(0, |b| b.len() as u64);
        let shelf = |s: &Option<Shelf>| s.as_ref().map_or(0, |s| s.buf.len() as u64);
        self.working()
            + shelf(&self.lines)
            + shelf(&self.copied)
            + self.softs.iter().flatten().map(|a| bytes_of(&a.tex)).sum::<u64>()
            + of(&self.sharp)
            + self.data.as_ref().map_or(0, |d| d.0.len() as u64)
    }

    /// Those that each run uses anew.
    fn working(&self) -> u64 {
        let of = |b: &Option<Buffer>| b.as_ref().map_or(0, |b| b.len() as u64);
        [&self.entries, &self.pieces, &self.marks, &self.steps, &self.masks]
            .map(of)
            .iter()
            .sum()
    }

    /// Whether a run may have buffers of so many bytes: the largest of them, and
    /// all together.
    pub(super) fn fits<'a>(&'a self, gpu: &'a Gpu) -> impl Fn((u64, u64)) -> bool + 'a {
        let (largest, most) = (gpu.largest(), self.scratch.unwrap_or(SCRATCH));
        // (Asked only where it matters: a driver may take longer to say what is
        // left than a small canvas takes to be laid out.)
        let left = LazyCell::new(|| (gpu.device.memory_state().free() + self.working()) / 3);
        move |(one, all)| one <= largest && all <= most && (all <= LEAST_SCRATCH || all <= *left)
    }

    /// Puts a scene on the GPU as `packed` lays it out, and what it is drawn
    /// with.
    pub(super) fn ready(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        mut packed: Packed,
        list: &mut CommandList,
    ) -> Result<Ready, RenderError> {
        let needs = packed.bands.iter().map(|b| b.bytes().0).max().unwrap_or(0);
        too_much(needs.max(packed.words.len() as u64 * 4), gpu.largest())?;
        let softs = self.softs(gpu, scene, list)?;
        let copied = self.copied(gpu, scene)?;
        let lines = self.lines(gpu, scene, list)?;
        for t in packed.tables() {
            for (k, (at, _)) in lines.iter().enumerate() {
                packed.words[t + k] = *at as u32;
            }
            for (k, [x, y]) in softs.iter().enumerate() {
                packed.words[t + lines.len() + k] = x | y << 16;
            }
            for (k, at) in copied.iter().enumerate() {
                packed.words[t + lines.len() + softs.len() + k] = *at as u32;
            }
        }
        let softs = [0, 1].map(|k| self.softs[k].as_ref().map_or(gpu.placeholder, |a| &a.tex).clone());
        let per = [&softs[1], &softs[0]].map(|t| across_down(t).map(|v| (1.0 / v as f32).to_bits()));
        let draws = takes(scene);
        for at in packed.scales() {
            packed.words[at - 1] = draws;
            packed.words[at..at + 4].copy_from_slice(per.as_flattened());
        }
        let area = packed.area.expect("laid out");
        let (data, at) = self.data(gpu, std::mem::take(&mut packed.words), list)?;
        Ok(Ready {
            data,
            at,
            bands: packed.bands,
            lines: self.lines.as_ref().expect("placed").buf.clone(),
            softs,
            copied: self.copied.as_ref().map(|s| s.buf.clone()),
            copies: scene.copies.iter().copied().zip(copied).collect(),
            soft: false,
            draws,
            deep: (scene.depth as usize >= LEVELS[0]) as usize,
            area,
        })
    }

    /// Draws samples of a scene, averaged, into `out`: `count` from `sample`
    /// on, no more than it was laid out for. `head`: the frame's header.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        gpu: &Gpu,
        ready: &Ready,
        head: [f32; 4],
        (sample, count): (usize, usize),
        inputs: &[Placed],
        out: &Texture,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        for (c, at) in &ready.copies {
            let (from, to) = (&inputs[c.input], ready.copied.as_ref().expect("room for it"));
            let copy = gpu.tool("canvas_copy", COPY)?;
            let mut p = head.to_vec();
            p.extend(c.origin.map(|v| v as f32));
            p.extend(c.size.map(|v| v as f32));
            p.extend([(at >> 20) as f32, (at & 0xfffff) as f32]);
            p.extend([from.origin[0], from.origin[1], from.scale]);
            let none = [0u8; 16];
            let b = Bindings {
                buffers: &[
                    BufferBinding::Data(&none),
                    BufferBinding::Data(&none),
                    BufferBinding::Buffer(to),
                ],
                grid: Some((c.size[0], c.size[1])),
                threadgroup: Some((16, 16)),
                ..Default::default()
            };
            list.dispatch_ex(&copy, gpu.placeholder, &[&from.tex], &p, b);
        }
        let mut hdr = head.to_vec();
        hdr.extend([sample as f32, count as f32]);
        let inputs = &inputs[..inputs.len().min(PICTURES)];
        let mut tex: Vec<&Texture> = inputs.iter().map(|p| &p.tex).collect();
        tex.resize(PICTURES, gpu.placeholder);
        for band in &ready.bands {
            let mut p = hdr.clone();
            p.push((band.first_row as i64 * TILE) as f32);
            if ready.soft {
                p.extend(ready.area.size.map(|v| v as f32));
            }
            p.resize(16, 0.0);
            for k in 0..PICTURES {
                match inputs.get(k) {
                    Some(i) => p.extend([i.origin[0], i.origin[1], i.scale]),
                    None => p.extend([0.0, 0.0, head[1]]),
                }
            }
            p.extend(tex.iter().flat_map(|t| across_down(t).map(|v| v as f32)));
            self.band(gpu, ready, band, count, &hdr, &p, &tex, out, list)?;
        }
        Ok(())
    }

    /// Adds a picture that is the average of `of` samples to `sum` (of
    /// pictures that count `far` times so far), divided by `by`, into `out`.
    pub(super) fn mean(
        &self,
        gpu: &Gpu,
        (sum, far): (&Texture, f32),
        (more, of): (&Texture, f32),
        (out, by): (&Texture, f32),
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let mean = gpu.tool("canvas_mean", MEAN)?;
        let mut p = whole(out, 0.0).to_vec();
        p.extend([far, of, by]);
        list.dispatch(&mean, out, &[more, sum], &p);
        Ok(())
    }

    /// Draws one band of a scene.
    #[allow(clippy::too_many_arguments)]
    fn band(
        &mut self,
        gpu: &Gpu,
        ready: &Ready,
        band: &paint::Band,
        count: usize,
        hdr: &[f32],
        paint: &[f32],
        tex: &[&Texture],
        out: &Texture,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let (cut, rows) = (gpu.tool("canvas_lines", CUT)?, gpu.tool("canvas_rows", ROWS)?);
        let stepped = band.steps > 0;
        let runs = band.runs(ready.area.size[0].div_ceil(TILE as u32) as usize);
        // (Their code is put together only where they are not compiled yet.)
        let known = |name: &str, code: &dyn Fn() -> String| match gpu.kernels.ready(name) {
            Some(k) => Ok(k),
            None => gpu.tool(name, &code()),
        };
        let mut painters = Vec::new();
        for (k, d) in DRAWS.iter().enumerate() {
            if stepped && ready.draws >> k & 1 != 0 {
                painters.push((k, known(d.name, &|| d.code(k))?));
            }
        }
        painters.push((
            DRAWS.len(),
            match ready.soft {
                true => known("canvas_sharp", &|| SHARP.clone())?,
                false => known(BY_TEXEL_NAMES[stepped as usize][ready.deep], &|| {
                    by_texel(stepped, ready.deep)
                })?,
            },
        ));
        let entries = room(gpu, &mut self.entries, band.entries)?;
        let pieces = room(gpu, &mut self.pieces, band.pieces)?;
        let marks = room(gpu, &mut self.marks, band.marks)?;
        if band.zeros > 0 {
            list.clear_buffer_range(&entries, 0, band.zeros as usize);
        }
        list.clear_buffer_range(&marks, 0, band.marks as usize);
        // (Every binding a kernel names is there, whether it reads it or
        // not.)
        let sharp = match ready.soft {
            true => self.sharp.clone().expect("made"),
            false => ready.lines.clone(),
        };
        let copied = ready.copied.clone().unwrap_or_else(|| ready.lines.clone());
        let steps = match stepped {
            true => room(gpu, &mut self.steps, band.steps)?,
            false => ready.lines.clone(),
        };
        let masks = match stepped {
            true => room(gpu, &mut self.masks, band.masks)?,
            false => ready.lines.clone(),
        };
        let buffers = [
            BufferBinding::Buffer(&entries),
            BufferBinding::Buffer(&ready.lines),
            BufferBinding::Buffer(&pieces),
            BufferBinding::Buffer(&marks),
            BufferBinding::From(&ready.data, ready.at + band.at * 4),
            BufferBinding::Buffer(&copied),
            BufferBinding::Buffer(&sharp),
            BufferBinding::Buffer(&steps),
            BufferBinding::Buffer(&masks),
        ];
        let bind = |grid: (u32, u32), group: (u32, u32), n: usize| Bindings {
            buffers: &buffers[..n],
            grid: Some(grid),
            threadgroup: Some(group),
            ..Default::default()
        };
        let block = paint::BLOCK;
        for (first, blocks, n) in [(0, band.moving, count.min(band.sets)), (band.moving, band.held, 1)] {
            // (A dispatch takes at most 65535 threadgroups across.)
            for at in (0..blocks).step_by(60_000) {
                let count = (blocks - at).min(60_000);
                let mut p = hdr.to_vec();
                p.push((first + at) as f32);
                let grid = ((count * block) as u32, n as u32);
                list.dispatch_ex(&cut, gpu.placeholder, &[], &p, bind(grid, (block as u32, 1), 5));
            }
        }
        // (Rows, too.)
        if band.rows > 0 {
            let grid = (band.rows as u32, count.min(band.sets) as u32);
            list.dispatch_ex(&rows, gpu.placeholder, &[], hdr, bind(grid, (64, 1), 5));
        }
        if stepped {
            let tiles = [ready.area.size[0].div_ceil(TILE as u32), band.tile_rows as u32];
            let tool = gpu.tool(TILES_NAMES[ready.deep], &TILES[ready.deep])?;
            // (As many as its threads are enough for, and what it keeps of their
            // marks. One sample is as what holds still.)
            let threads = if count > 1 { count + 1 } else { 1 };
            let slots = (32 / threads).min(SOME / band.words.div_ceil(32)).clamp(1, SLOTS);
            let mut p = paint.to_vec();
            p[9] = slots as f32;
            let grid = (tiles[0].div_ceil(slots as u32) * 32, tiles[1]);
            list.dispatch_ex(&tool, gpu.placeholder, tex, &p, bind(grid, (32, 1), 9));
            let tool = gpu.tool("canvas_masks", &MASKS)?;
            let counted = Some((&entries, band.groups + paint::PAINTERS * runs * 12));
            list.dispatch_ex(
                &tool,
                gpu.placeholder,
                &[],
                hdr,
                Bindings {
                    counted,
                    ..bind((1, 1), (32, 1), 9)
                },
            );
            if let Some(count) = &self.count {
                // (In place of the pieces.)
                let buffers = [
                    BufferBinding::Buffer(&entries),
                    BufferBinding::Buffer(&ready.lines),
                    BufferBinding::Buffer(count),
                    BufferBinding::Buffer(&marks),
                    BufferBinding::From(&ready.data, ready.at + band.at * 4),
                ];
                let b = Bindings {
                    buffers: &buffers,
                    grid: Some((1, 1)),
                    threadgroup: Some((1, 1)),
                    ..Default::default()
                };
                list.dispatch_ex(&gpu.tool("canvas_count", &COUNT)?, gpu.placeholder, &[], hdr, b);
            }
        }
        let height = (ready.area.size[1] as i64 - band.first_row as i64 * TILE).min(band.tile_rows as i64 * TILE);
        let grid = (ready.area.size[0], height.max(1) as u32);
        let bound = if stepped { 9 } else { 7 };
        let softs = [&ready.softs[0], &ready.softs[1]];
        // (Those that keep most aside first: the quick ones fill up what these
        // leave free. The other way around, some frames took an RTX 5090 1.6
        // times as long.)
        for (n, (k, painter)) in painters.iter().rev().enumerate() {
            let side = DRAWS.get(*k).map_or(TILE as u32, |d| d.side);
            let group = (side, side);
            if !stepped {
                let b = Bindings {
                    more: &softs,
                    ..bind(grid, group, bound)
                };
                list.dispatch_ex(painter, out, tex, paint, b);
                continue;
            }
            // Each paints the tiles it was given, all at once.
            for run in 0..runs {
                let mut p = paint.to_vec();
                p[9] = (run * paint::RUN) as f32;
                let b = Bindings {
                    counted: Some((&entries, band.groups + (k * runs + run) * 12)),
                    beside: (n, run) != (0, 0),
                    more: &softs,
                    ..bind(grid, group, bound)
                };
                list.dispatch_ex(painter, out, tex, &p, b);
            }
        }
        Ok(())
    }

    /// Where the lines of a scene's cuts are, put there now if they were not.
    fn lines(&mut self, gpu: &Gpu, scene: &Scene, list: &mut CommandList) -> Result<Vec<(usize, bool)>, RenderError> {
        let things: Vec<Thing> = scene
            .cuts
            .iter()
            .map(|c| Thing {
                id: c.id,
                len: c.lines.lines.len(),
                keep: c.still,
            })
            .collect();
        let at = place(&mut self.lines, gpu, 16, self.least.unwrap_or(LINES), &things)?;
        let mut put: Vec<(usize, &Arc<Cut>)> = at
            .iter()
            .zip(&scene.cuts)
            .filter(|((_, new), _)| *new)
            .map(|((at, _), c)| (*at, c))
            .collect();
        put.sort_unstable_by_key(|(at, _)| *at);
        let buf = self.lines.as_ref().expect("placed").buf.clone();
        let done = (|| {
            // (What lies side by side goes at once.)
            let mut run: Vec<[f32; 4]> = Vec::new();
            let mut start = 0;
            for (at, c) in put {
                if at != start + run.len() {
                    self.put(gpu, &buf, start, &run, list)?;
                    run.clear();
                    start = at;
                }
                run.extend_from_slice(&c.lines.lines);
            }
            self.put(gpu, &buf, start, &run, list)
        })();
        if done.is_err() {
            // (What its buffer holds is not known now: nothing is kept there.)
            self.lines = None;
        }
        done?;
        Ok(at)
    }

    /// Copies `data` into `buf` from its float4 number `at` on.
    fn put(
        &self,
        gpu: &Gpu,
        buf: &Buffer,
        at: usize,
        data: &[[f32; 4]],
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        if data.is_empty() {
            return Ok(());
        }
        let put = gpu.tool("canvas_put", PUT)?;
        for (k, part) in data.chunks(1 << 20).enumerate() {
            ultrafast_gpu::may_go_on()?;
            let to = at + (k << 20);
            let mut p = whole(gpu.placeholder, 0.0).to_vec();
            p.extend([part.len() as f32, (to >> 20) as f32, (to & 0xfffff) as f32]);
            let bytes = unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), part.len() * 16) };
            list.dispatch_ex(
                &put,
                gpu.placeholder,
                &[],
                &p,
                Bindings {
                    buffers: &[
                        BufferBinding::Data(&[0; 16]),
                        BufferBinding::Data(bytes),
                        BufferBinding::Buffer(buf),
                    ],
                    grid: Some((part.len() as u32, 1)),
                    threadgroup: Some((64, 1)),
                    ..Default::default()
                },
            );
        }
        Ok(())
    }

    /// Puts a run's data on the GPU: the buffer it is in, and where (bytes).
    fn data(&mut self, gpu: &Gpu, mut data: Vec<u32>, list: &mut CommandList) -> Result<(Buffer, usize), RenderError> {
        data.resize(data.len().next_multiple_of(4), 0);
        let bytes = (data.len() * 4).next_multiple_of(256);
        let used = match &self.data {
            Some((_, used, frame)) if *frame == gpu.frame => *used,
            _ => 0,
        };
        // (Data put there earlier in the frame stays in the old buffer, which
        // the list keeps.)
        let fits = self.data.as_ref().is_some_and(|d| used + bytes <= d.0.len());
        let (buf, at) = match (&self.data, fits) {
            (Some(d), true) => (d.0.clone(), used),
            _ => {
                // (Not twice as much again where it is large.)
                let room = match bytes {
                    0..LARGE => (bytes * 2).next_power_of_two().max(1 << 20),
                    _ => bytes + bytes / 4,
                };
                let room = room.next_multiple_of(1 << 16).min(gpu.largest() as usize);
                (gpu.device.create_private_buffer(room.max(bytes))?, 0)
            }
        };
        self.data = Some((buf.clone(), at + bytes, gpu.frame));
        // (Words as they are, four at a time.)
        let quads = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<[f32; 4]>(), data.len() / 4) };
        self.put(gpu, &buf, at / 16, quads, list)?;
        Ok((buf, at))
    }

    /// Where the pictures are that a scene copies (their first texels).
    fn copied(&mut self, gpu: &Gpu, scene: &Scene) -> Result<Vec<usize>, RenderError> {
        if scene.copies.is_empty() {
            return Ok(Vec::new());
        }
        let first = self.copies;
        self.copies += scene.copies.len() as u64;
        let texels = |c: &paint::Copied| c.size[0] as u64 * c.size[1] as u64;
        too_much(scene.copies.iter().map(|c| texels(c) * 8).sum(), gpu.copies)?;
        let things: Vec<Thing> = scene
            .copies
            .iter()
            .zip(first..)
            .map(|(c, n)| Thing {
                id: n,
                len: (c.size[0] * c.size[1]) as usize,
                keep: false,
            })
            .collect();
        let at = place(&mut self.copied, gpu, 8, self.least.unwrap_or(TEXELS), &things)?;
        Ok(at.into_iter().map(|(at, _)| at).collect())
    }

    /// Where a scene's soft pictures are, drawn now if they were not.
    fn softs(&mut self, gpu: &Gpu, scene: &Scene, list: &mut CommandList) -> Result<Vec<[u32; 2]>, RenderError> {
        let mut out = vec![[0; 2]; scene.softs.len()];
        for (one, format) in [PixelFormat::Rgba16Float, PixelFormat::R16Float]
            .into_iter()
            .enumerate()
        {
            let these: Vec<usize> = (0..out.len())
                .filter(|k| scene.softs[*k].single() == (one == 1))
                .collect();
            if these.is_empty() {
                continue;
            }
            let flat = |k: &usize| {
                let s = &scene.softs[*k];
                Flat {
                    id: s.key,
                    size: s.size,
                    keep: s.keep,
                }
            };
            let things: Vec<Flat> = these.iter().map(flat).collect();
            let room = (self.least.unwrap_or(TEXELS), self.widest.unwrap_or(Atlas::MOST));
            let at = spread(&mut self.softs[one], gpu, format, room, &things)?;
            // (What lies beside a picture counts for nothing where its outermost
            // texels are read, as long as it is a number.)
            if let Some(a) = self.softs[one].as_mut().filter(|a| a.fresh) {
                a.fresh = false;
                let clear = gpu.kernels.utility("k_clear");
                list.dispatch(&clear, &a.tex, &[], &whole(&a.tex, 0.0));
            }
            let mut new: Vec<(usize, [u32; 2])> = Vec::new();
            for (k, (at, fresh)) in these.into_iter().zip(at) {
                out[k] = at;
                if fresh {
                    new.push((k, at));
                }
            }
            // The tallest first, side by side in rows of tiles.
            new.sort_by_key(|(k, _)| (std::cmp::Reverse(scene.softs[*k].size[1]), *k));
            let mut rest = &new[..];
            while !rest.is_empty() {
                let (n, across, down, spots) = shelve(scene, rest);
                let done = self.blur(gpu, scene, &rest[..n], [across, down], &spots, list);
                if done.is_err() {
                    // (What is there is not known now: nothing is kept.)
                    self.softs[one] = None;
                }
                done?;
                rest = &rest[n..];
            }
        }
        Ok(out)
    }

    /// Draws soft pictures of one kind (of the scene's, and where each is kept)
    /// into one picture of `size` tiles, at `spots` (tiles), and blurs them from
    /// there to where they are kept.
    fn blur(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        these: &[(usize, [u32; 2])],
        size: [u32; 2],
        spots: &[[u32; 2]],
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let texels = size.map(|v| v * TILE as u32);
        let bytes = texels[0] as u64 * texels[1] as u64 * 8;
        room(gpu, &mut self.sharp, bytes)?;
        // Drawn side by side, white.
        let mut all = Scene::new(1);
        for ((k, _), spot) in these.iter().zip(spots) {
            let s = &scene.softs[*k];
            let o = spot.map(|v| (v * TILE as u32) as f64);
            all.own_tiles.push(*spot);
            let data = all.put(s.at);
            let paint = all.put(s.color);
            let texture = s.texture.map(|t| all.put(t));
            let cut = &s.cut;
            all.cuts.push(cut.clone());
            let first = all.parts.len() as u32;
            all.parts.push(paint::Part {
                cut: all.cuts.len() as u32 - 1,
                goes: false,
                at: data,
                turned: false,
                grow: s.grow,
            });
            let mut m = ops::Affine(s.at.map(|v| v as f64));
            (m.0[4], m.0[5]) = (m.0[4] + o[0], m.0[5] + o[1]);
            // (Its lines are about their middle.)
            let bounds = cuts::around([0.0, 0.0], cut.lines.half, &m);
            // (In no tile but its own, though it may go on past them: those
            // next to it are another's.)
            let edge = [0, 1].map(|k| {
                let far = s.size[k].next_multiple_of(TILE as u32);
                (o[k] + 0.5, o[k] + far as f64 - 0.5)
            });
            all.items.push(paint::Item {
                what: paint::What::Shape { even_odd: s.even_odd },
                scope: 0,
                paint,
                light: None,
                map: Default::default(),
                texture,
                bounds: [
                    bounds[0].max(edge[0].0),
                    bounds[1].max(edge[1].0),
                    bounds[2].min(edge[0].1),
                    bounds[3].min(edge[1].1),
                ],
                parts: first..first + 1,
                held: true,
                stops: 1,
                own: 0,
                only: None,
            });
        }
        let area = Area {
            origin: [0, 0],
            size: texels,
        };
        let packed = all.pack(area, 1, &self.fits(gpu), false);
        let mut ready = self.ready(gpu, &all, packed, list)?;
        ready.soft = true;
        let head = [0.0, 1.0, texels[0] as f32, texels[1] as f32];
        self.draw(gpu, &ready, head, (0, 1), &[], gpu.placeholder, list)?;
        // Then blurred, along one direction and the other.
        let tiles = (size[0] * size[1]) as usize;
        let mut data: Vec<u32> = vec![texels[0], 2 + tiles as u32];
        data.resize(2 + tiles, 0);
        for (n, ((k, at), spot)) in these.iter().zip(spots).enumerate() {
            let s = &scene.softs[*k];
            for y in 0..s.size[1].div_ceil(TILE as u32) {
                for x in 0..s.size[0].div_ceil(TILE as u32) {
                    data[2 + ((spot[1] + y) * size[0] + spot[0] + x) as usize] = n as u32 + 1;
                }
            }
            data.extend(s.data(spot.map(|v| v * TILE as u32), *at));
        }
        let (data, at) = self.data(gpu, data, list)?;
        let blur = gpu.tool("canvas_blur", BLUR)?;
        let pieces = room(gpu, &mut self.pieces, bytes)?;
        let one = scene.softs[these[0].0].single() as usize;
        let kept = self.softs[one].as_ref().expect("placed").tex.clone();
        let sharp = self.sharp.clone().expect("made");
        let buffers = [
            BufferBinding::Buffer(&ready.lines),
            BufferBinding::Buffer(&ready.lines),
            BufferBinding::Buffer(&pieces),
            BufferBinding::Buffer(&ready.lines),
            BufferBinding::From(&data, at),
            BufferBinding::Buffer(&ready.lines),
            BufferBinding::Buffer(&sharp),
        ];
        for (pass, to) in [(0.0, gpu.placeholder), (1.0, &kept)] {
            let p = [&head[..], &[pass, size[0] as f32, size[1] as f32]].concat();
            let b = Bindings {
                buffers: &buffers,
                grid: Some((texels[0], texels[1])),
                threadgroup: Some((TILE as u32, TILE as u32)),
                ..Default::default()
            };
            list.dispatch_ex(&blur, to, &[], &p, b);
        }
        Ok(())
    }
}

/// Lays soft pictures (tallest first) in rows, as many as one picture takes:
/// how many, its size in tiles, and where each is in it.
fn shelve(scene: &Scene, these: &[(usize, [u32; 2])]) -> (usize, u32, u32, Vec<[u32; 2]>) {
    /// Texels drawn at once.
    const MOST: u64 = 16 << 20;
    let tiles = |k: usize| scene.softs[k].size.map(|v| v.div_ceil(TILE as u32));
    let area: u64 = these.iter().map(|(k, _)| tiles(*k)).map(|[w, h]| (w * h) as u64).sum();
    let widest = these.iter().map(|(k, _)| tiles(*k)[0]).max().unwrap_or(1);
    let wide = (((area.min(MOST / 256)) as f64 * 1.2).sqrt().ceil() as u32).max(widest);
    let (mut x, mut y, mut row) = (0, 0, 0);
    let mut spots = Vec::new();
    for (k, _) in these {
        let [w, h] = tiles(*k);
        if x + w > wide {
            (x, y, row) = (0, y + row, 0);
        }
        if row == 0 {
            row = h;
        }
        if !spots.is_empty() && (wide * (y + row)) as u64 * 256 > MOST {
            break;
        }
        spots.push([x, y]);
        x += w;
    }
    let down = these
        .iter()
        .zip(&spots)
        .map(|((k, _), s)| s[1] + tiles(*k)[1])
        .max()
        .unwrap_or(1);
    (spots.len(), wide, down, spots)
}
