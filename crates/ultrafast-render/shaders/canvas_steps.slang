// ------------------------------------------------------------------- steps
// What a tile is painted in, one after the other: `canvas_tiles` works them
// out once for all of a tile's texels, `canvas_masks` how much of each texel
// the shapes in them cover, and `canvas_draw` goes through them.
//
// B8: per tile, where its steps start and which painter it needs (below);
// then its lists of steps, CHUNK places each: one for what lies above all
// that moves, one for each sample of that, one for what lies below. What is
// longer goes on in another chunk, of those its row of tiles has.
// B9: the masks: which entry each is of (from 1 << 31 on, filled by the even-odd
// rule), then how much of each texel it covers, sixteen bits each.
// B1, after the entries: per entry, its mask, plus two (0: none is wanted, 1:
// a thread is about to say which, or there was no room for it, -2: it has no
// edge, and all of its tile is inside the shape, -3: and nothing is); how many
// masks there are; how many chunks each row took; how many threadgroups each painter runs (three numbers, of every
// RUN tiles it may have), and how many work out masks; which tiles each
// painter paints.

uint at_slots() { return B5[16]; }
uint at_counts() { return B5[17]; }
uint room_masks() { return B5[18]; }
uint at_masks() { return B5[19]; }    // where their texels start
uint at_pools() { return B5[20]; }    // per row: where its chunks start, how many it has
uint n_lists() { return B5[21]; }     // a tile
uint at_lists() { return B5[22]; }
uint spare() { return B5[23]; }       // a chunk to write to when there are no more
uint at_groups() { return B5[24]; }
uint at_painted() { return B5[25]; }
uint n_runs() { return B5[26]; }
uint painters() { return B5[27]; }    // which of them run (a bit each)
uint n_tiles() { return tiles_w() * (last_row() - first_row()); }

static const uint RUN = 65535;        // threadgroups a dispatch may have

static const uint CHUNK = 8;
static const uint MASK = 128;         // words of a mask

// What a painter keeps track of for each texel decides how many tiles it works
// on at once: there are several (painter.rs has the list), and a tile is
// painted by the first that does all it needs. That is: so many things drawn
// aside, one in another; so many shares of what lies below put aside; so many
// fronts of pairs whose rest is drawn (as many bits as that is); samples; more
// than flat and lit shapes and gradients; blending with what lies below, where
// all of that comes to an alpha of 1; or in any case; more of the first three
// than there are bits for; more than all but the last one keep. After those
// comes REST, `canvas_paint`: it needs no steps, and takes many times as long.
static const uint ASIDES = 0;
static const uint SHARES = 4;
static const uint PAIRS = 8;
static const uint SAMPLES = 1 << 11;
static const uint THINGS = 1 << 12;
static const uint BLENDS_IN = 1 << 13;
static const uint BLENDS_ALL = 1 << 14;
static const uint DEEPER = 1 << 15;
static const uint DEEPEST = 1 << 16;
static const uint TOO_MUCH = 1 << 17;
static const uint REST = PAINTERS - 1;
// Threadgroups that work out masks, besides the first one: they take turns.
static const uint MASKERS = 8192;

// Painter `kind` is to paint this tile, too.
void give(uint kind, uint tile) {
    uint run = tile / RUN;
    int n;
    InterlockedAdd(B1[at_groups() + (kind * n_runs() + run) * 3], 1, n);
    B1[at_painted() + kind * n_tiles() + run * RUN + uint(n)] = int(tile);
}

// A step: what to do, then what it reads. What to do: [0..3] of its bits which
// of these, [4..7] its flags, [8..10] how, [11..12] how many places it takes
// besides this one; of what lays something: [13..15] in which way (see `under`;
// HOLD: not at all, the next step takes it), [16..31] how much of it shows (a
// half float).
static const uint STOP = 0;
static const uint JUMP = 1;    // goes on at [1]
static const uint DRAW = 2;    // a shape: [1] its cover, [2] and [3] its color (four
                               // half floats)
static const uint GRADIENT = 3;// [1] map, [2] paint, how: which kind
static const uint THING = 4;   // any other item, how: which it is (below)
static const uint CLIP = 5;    // what lies below, in its scope, shows by a
                               // shape: as DRAW (how: below)
static const uint CLOSE = 6;   // the scope of the last CLIP that opened one ends
static const uint PUSH = 7;    // what follows is drawn aside, up to:
static const uint POP = 8;     // it was a matte: a CLIP by what it came to
static const uint BEGIN = 9;   // for each sample: the first one's steps start at
                               // [1], [2] is its share, [3] the end of them
static const uint NEXT = 10;   // the next one's, the same
static const uint JOIN = 11;   // that was the last: goes on at [1]
static const uint TURN = 12;   // (ends a PUSH) what it came to is changed: how:
                               // which function, [1] its params, [2] map
static const uint LAY = 13;    // (the same) is laid
static const uint SIDE = 14;   // (the same) is the front of a pair, by [1]
                               // nothing shows where that is nothing
static const uint PAIR = 15;   // (the same) is the rest of a pair: how: which
                               // function joins them, [1] its params, [2] 0
                               // where there is no front

// How much of a texel a shape covers: by a mask (its number), or all of the
// tile, or by an entry (added to LATER) whose mask is to be looked up.
static const uint ALL = 0xffffffffu;
static const uint LATER = 0x80000000u;
// (DRAW) Lit, by a second step after it: where its light is, and of the item
// whose edges cut that the first entry, the first tile and how many it has.
// Looked at are its lit side, its shaded side. A lit one's paint is at [2], and
// so is that of one with a texture, which is at [3].
static const uint LIT_SIDE = 16;
static const uint SHADE_SIDE = 32;
static const uint TEXTURE = 64;
static const uint PAINT = 1 << 8;     // it has such a paint
// (CLIP, POP) By its alpha, 1 the inverse, 2 by luma, 3 the inverse; 4 by the
// number [2]; 5 none of it shows; 6 all of it does.
static const uint NUMBER = 4 << 8;
static const uint ZERO = 5 << 8;
static const uint WHOLE = 6 << 8;
static const uint OPEN = 16;          // the first in its scope
// (POP, TURN) It takes what the step before it holds.
static const uint HELD_ONE = 32;
// (THING) One that is looked up: [1] where it is, [2] its flags, [3] its
// stop. Another group's picture as it lies: [1] which, [2] where its first
// texel is on the frame's grid (x, y: sixteen bits each), [3] its size. A soft
// picture with one number a texel, one with colors: [1], [2] the color it is
// laid with, [3] where its first texel is; then, in two more, where the tile's
// first texel is in it (two floats) and its size, and its matrix (four).
static const uint LOOKED_UP = 0;
static const uint AS_IT_LIES = 1;
static const uint IN_ONE = 2;
static const uint IN_COLORS = 3;
uint how(uint x) { return (x >> 8) & 7; }
static const uint HOLD = 7;
uint laid(uint x) { return (x >> 13) & 7; }
// Laid over what is below it, all of it.
static const uint OVER = 0x3C00u << 16;
float share_of(uint x) { return unpackHalf2x16ToFloat(x >> 16).x; }

// How many places a step takes.
static const uint MORE = 1 << 11;
uint places(uint x) { return 1 + ((x >> 11) & 3); }

// Whether a row of tiles has more steps than there was room for (`canvas_masks`
// says so of all of them when there was none for all masks).
bool late(uint row) { return uint(B1[at_counts() + 1 + row]) > B5[at_pools() + row * 2 + 1]; }
