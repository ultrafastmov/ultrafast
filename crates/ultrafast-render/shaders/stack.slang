// ------------------------------------------------------------------ stacks
// Many shapes over one another, drawn in one go (stack.rs, stack_draw.rs).
//
// The picture is cut into tiles of 16 x 16 texels. Every shape has an entry
// for each tile its bounds touch, per sample of a motion blur. `stack_lines`
// moves each line of an outline to where it is at a sample, cuts it where it
// crosses the edges of tiles, and hangs the pieces on those tiles' entries.
// `stack_rows` works out which entries lie inside the shape. `stack_tiles`
// paints each tile: its shapes from the top down, until nothing more shows,
// for every sample, and stores the average.
//
// A texel's coverage is the exact area of the shape in it, as the path
// rasterizer works it out: the signed areas to the right of each edge, added
// up as whole numbers (so the order of pieces does not matter).

// An entry is two numbers: the first piece hung on it (counted from 1; 0:
// none), and how many times the outline winds around the tile's top left
// corner (`stack_lines` leaves what changes from the entry on its left).
RWStructuredBuffer<uint> B3;  // pieces, three numbers each
RWStructuredBuffer<uint> B4;  // per tile, a bit per shape that may show there
StructuredBuffer<uint> B5;    // the frame's data (see FrameData in stack_draw.rs)
// B1: entries. B2: lines (start, end), about the middle of their outline.

static const int TILE = 16;
// Places within a tile are kept in steps of 1/4095 texel.
static const float STEPS = 4095.0;

uint fd(uint i) { return B5[i]; }
float ff(uint i) { return asfloat(B5[i]); }

// The frame's data starts with:
uint n_items() { return B5[0]; }
uint n_words() { return B5[1]; }
uint tiles_w() { return B5[2]; }
uint n_entries() { return B5[3]; }  // per sample
uint at_items() { return B5[4]; }
uint at_scopes() { return B5[5]; }
uint at_blocks() { return B5[6]; }
uint at_rows() { return B5[7]; }
uint n_rows() { return B5[8]; }
uint first_row() { return B5[9]; }  // the first row of tiles drawn now

// This run's samples: from which, how many (params, so that a wave's samples
// share the frame's data).
uint sample0() { return uint(P[4]); }
uint samples() { return uint(P[5]); }

// An item: a shape or a picture.
static const uint ITEM = 12;
static const uint EVEN_ODD = 1;
static const uint PICTURE = 2;
static const uint HELD = 4;
static const uint FILL = 8;   // one color all over
uint item(uint i) { return at_items() + i * ITEM; }
// The one sample it shows in, plus one (0: every sample).
uint only_in(uint flags) { return flags >> 16; }
// Its first entry at sample `s` of this run. What holds still has one set of
// entries for all of them, and so has what shows in one sample only.
uint entry_of(uint it, uint flags, uint s) {
    return fd(it + 6) + ((flags & HELD) != 0 || only_in(flags) != 0 ? 0 : s * n_entries());
}
