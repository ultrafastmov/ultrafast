// ---------------------------------------------------------------- canvases
// A whole scene drawn in one go (canvas/paint.rs).
//
// The picture is cut into tiles of 16 x 16 texels. Every shape has an entry
// for each tile its bounds touch, per stop: what moves is blurred by drawing it
// wherever it stops, which is once a sample, or, where it goes so little that
// nobody could tell, once for some samples that follow each other. `canvas_lines`
// moves each line of an outline to where it is at a stop, cuts it where it
// crosses the edges of tiles, and hangs the pieces on those tiles' entries.
// `canvas_rows` works out which entries lie inside the shape, and marks the
// tiles each item may show in. `canvas_tiles` goes through the items of each
// tile, from the top down, until nothing more shows, for every sample, and
// writes down what is to be painted there, `canvas_masks` works out how much
// of each texel the shapes in that cover, and `canvas_draw` paints it, the
// average of the samples. Tiles that need more than that keeps track of are
// painted by `canvas_paint`, which looks at a tile's items for each texel; so
// are soft pictures.
//
// A texel's coverage is the exact area of the shape in it, as the path
// rasterizer works it out: the signed areas to the right of each edge, added
// up as whole numbers (so the order of pieces does not matter).

// An entry is two numbers: the first piece hung on it (counted from 1; 0:
// none), and how many times the outline winds around the tile's top left
// corner (`canvas_lines` leaves what changes from the entry on its left).
RWStructuredBuffer<uint> B3;  // pieces, three numbers each
RWStructuredBuffer<uint> B4;  // per tile, a bit per item that may show there
StructuredBuffer<uint> B5;    // the run's data (see `Data` in canvas/paint.rs)
RWStructuredBuffer<uint> B6;  // copies of pictures, two numbers a texel
RWStructuredBuffer<uint> B7;  // where soft pictures are drawn first, the same
// B1: entries. B2: lines (start, end), about the middle of their outline.
RWStructuredBuffer<uint4> B8; // the steps of tiles, and
RWStructuredBuffer<uint> B9;  // their masks (canvas_steps.slang)
// Soft pictures, side by side: those with colors of their own, and those that
// are one number a texel.
Texture2D<float4> A0;
Texture2D<float> A1;

static const int TILE = 16;
// Places within a tile are kept in steps of 1/4095 texel.
static const float STEPS = 4095.0;

uint fd(uint i) { return B5[i]; }
float ff(uint i) { return asfloat(B5[i]); }

// The run's data starts with (from [16] on: canvas_steps.slang; [28..32]: how
// much of A1, then of A0, a texel is, across and down):
uint n_items() { return B5[0]; }
uint n_words() { return B5[1]; }     // of marks, a tile
uint tiles_w() { return B5[2]; }
uint n_samples() { return B5[3]; }   // of the frame
uint at_items() { return B5[4]; }
uint at_scopes() { return B5[5]; }
uint at_blocks() { return B5[6]; }
uint at_rows() { return B5[7]; }
uint n_rows() { return B5[8]; }
uint first_row() { return B5[9]; }   // the first row of tiles drawn now
// The items that are not the same in every sample are all from the first of
// these numbers to before the second, and in this scope.
uint first_moving() { return B5[10]; }
uint last_moving() { return B5[11]; }
uint moving_scope() { return B5[12]; }
uint last_row() { return B5[13]; }   // past the last row of tiles drawn now
// Where the picture's first texel is on the frame's grid. (What an item is
// placed by, its matrices and its light, is in texels of the frame.)
int2 origin() { return int2(int(B5[14]), int(B5[15])); }
// (Where an outline's lines and a soft picture's texels start is looked up:
// `at` is the place in the run's data that says it.)

// This run's samples: from which, how many (params, so that a wave's samples
// share the run's data).
uint sample0() { return uint(P[4]); }
uint samples() { return uint(P[5]); }

// An item:
static const uint ITEM = 16;
// [0], [1]: its first tile (x, y) and how many tiles it has across and down,
//   sixteen bits each. The first may lie outside the picture.
// [2]: its first entry; for a soft picture or a copy, where it is
//   looked up which its first texel is (x, y: sixteen bits each; of a copy: its
//   number)
// [3]: what it is (below)
// [4]: its scope
// [5], [6]: its paint, and how far on the next stop's is
// [7], [8]: its light, or the map from the picture's texels to its own space
//   (nine numbers and the quad's edges, three each, for one put on a quad; a
//   moved picture's is the frame it was drawn on, in px, or its copy's texels)
// [9], [10]: its texture; how many pictures one shows that has several, and how
//   many stops
// [11]: the item whose edges cut its light; a soft picture's or a copy's size
// [12]: its first row
// [13], [14]: of the items that are drawn for every sample, those that go
//   with it (the same outermost scope): the first, past the last
// [15]: the tile its own place starts at (x, y): of pictures drawn side by side
static const uint KIND = 15;
static const uint SHAPE = 0;    // an outline
static const uint HIDDEN = 1;   // one that is only looked up (a limb's whole)
static const uint PICTURE = 2;  // another group's picture
static const uint FILL = 3;     // one color all over
static const uint SOFT = 4;     // a soft picture
static const uint MADE = 5;     // worked out per texel (a gradient ...)
static const uint PIN = 6;      // another group's picture, put on a quad
static const uint PINNED = 7;   // the same, of one that was copied
static const uint MOVED = 8;    // another group's picture, elsewhere at each sample
static const uint SHIFTED = 9;  // the same, of one that was copied
static const uint EVEN_ODD = 16;
static const uint SMOOTH = 16;  // (soft pictures) in A0
static const uint SINGLE = 128; // (the same) in A1: its coverage
static const uint SOLID = 16;   // (MADE) nothing below it shows
static const uint HELD = 32;    // the same in every sample
static const uint LIT = 64;
static const uint OWN = 64;     // (pictures) another at some samples: the next
static const uint TEXTURED = 128;
int low(uint v) { return int(v << 16) >> 16; }
int high(uint v) { return int(v) >> 16; }
static const uint NEVER = 0xffffffffu;
uint item(uint i) { return at_items() + i * ITEM; }
int2 own_tile(uint it) { return int2(low(fd(it + 15)), high(fd(it + 15))); }
// Which texture it is, or which kind of MADE.
uint which(uint flags) { return (flags >> 8) & 255; }
// The one stop it shows at, plus one (0: at every one).
uint only_in(uint flags) { return (flags >> 16) & 2047; }
// Which of its stops something is at at sample `s` of the frame. The highest
// five bits of `flags` say how many it has: 0: one a sample, or 1, 2, 3, 4, 6, 8,
// 12 ... (Halves of one another begin and end together, so in a tile of things
// that have several counts of them few samples are unlike the one before.)
uint stop_at(uint flags, uint s) {
    uint n = flags >> 27;
    if (n == 0) return s;
    return s * (n < 2 ? 1 : (2 + (n & 1)) << ((n >> 1) - 1)) / n_samples();
}
// Which of a picture's that follow each other it shows at its stop `k`.
uint own_at(uint it, uint flags, uint k) { return (flags & OWN) != 0 ? k * fd(it + 9) / fd(it + 10) : 0; }
// Which of an item's sets of entries is that of this run's sample `s`: it has one
// for each stop it is at during the run (one in all if it shows at one only).
uint set_at(uint flags, uint s) {
    return only_in(flags) != 0 ? 0 : stop_at(flags, sample0() + s) - stop_at(flags, sample0());
}
// And at which stop that is that has set `k` (NEVER: none has).
uint stop_of(uint flags, uint k) {
    uint from = stop_at(flags, sample0());
    uint last = stop_at(flags, sample0() + samples() - 1);
    uint only = only_in(flags);
    uint stop = only != 0 ? only - 1 : from + k;
    return stop < from || stop > last || (only != 0 && k > 0) ? NEVER : stop;
}
// Its first entry in the set `k`.
uint entry_of(uint it, uint k) {
    uint size = fd(it + 1);
    return fd(it + 2) + k * (size & 0xffff) * (size >> 16);
}

// Where a texel of the frame is in an item's own space: the matrix at `m`, and
// how many px of it a texel is.
Ctx own_place(uint m, int2 pix) {
    float2 p = float2(pix) + 0.5;
    Ctx c;
    c.pos = float2(ff(m) * p.x + ff(m + 2) * p.y + ff(m + 4), ff(m + 1) * p.x + ff(m + 3) * p.y + ff(m + 5));
    c.px = ff(m + 6);
    return c;
}

// A texel of picture `b`.
float4 texel_of(uint b, int2 p) {
    switch (b) {
    case 0: return T0.Load(int3(p, 0));
    case 1: return T1.Load(int3(p, 0));
    case 2: return T2.Load(int3(p, 0));
    case 3: return T3.Load(int3(p, 0));
    case 4: return T4.Load(int3(p, 0));
    case 5: return T5.Load(int3(p, 0));
    case 6: return T6.Load(int3(p, 0));
    case 7: return T7.Load(int3(p, 0));
    case 8: return T8.Load(int3(p, 0));
    case 9: return T9.Load(int3(p, 0));
    case 10: return T10.Load(int3(p, 0));
    case 11: return T11.Load(int3(p, 0));
    case 12: return T12.Load(int3(p, 0));
    case 13: return T13.Load(int3(p, 0));
    case 14: return T14.Load(int3(p, 0));
    case 15: return T15.Load(int3(p, 0));
    default: return float4(0.0);
    }
}
