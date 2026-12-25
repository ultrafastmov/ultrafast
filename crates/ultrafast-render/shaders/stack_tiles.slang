// Paints a tile: one threadgroup each.
// Params: [4] first sample, [5] samples, [6] the first row of texels, [7..9]
// where the picture's first texel is on the frame's grid, [16..] where each
// input texture sits (frame px) and its texel size, three each.
// SCOPED: some layers fade or are masked together.

static const uint PAGE = 128;          // words of marks listed at a time
static const uint LISTED = PAGE * 32;  // items they can name

groupshared uint g_words[PAGE];
groupshared uint g_list[LISTED / 2];
groupshared uint g_count;
groupshared uint g_moving;

uint listed(uint i) { return (g_list[i >> 1] >> ((i & 1) * 16)) & 0xffff; }

// Lists the items page `page` of tile `marks` names, from the top down, and
// how many of them there are before the ones at the bottom that hold still.
void list(uint page, uint marks, uint li) {
    uint words = n_words();
    if (li < PAGE) {
        uint w = page * PAGE + li;
        g_words[li] = w < words ? B4[marks + w] : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (li == 0) {
        uint count = 0;
        uint moving = 0;
        for (int w = int(PAGE) - 1; w >= 0; w--) {
            uint v = g_words[w];
            while (v != 0) {
                uint b = firstbithigh(v);
                v &= ~(1u << b);
                uint i = uint(w) * 32 + b;
                uint half = count >> 1;
                if ((count & 1) == 0) {
                    g_list[half] = i;
                } else {
                    g_list[half] |= i << 16;
                }
                count += 1;
                uint it = item(page * LISTED + i);
                // (A layer in a scope goes with the scope's others.)
                if ((fd(it + 7) & HELD) == 0 || fd(it + 8) != 0) moving = count;
            }
        }
        g_count = count;
        g_moving = moving;
    }
    GroupMemoryBarrierWithGroupSync();
}

// ---------------------------------------------------------------- coverage

// The mean over x in [lo, hi] of how much of [px, px + 1] is right of it.
float right_of(float lo, float hi, float px) {
    float u0 = px + 1.0 - hi;
    float u1 = px + 1.0 - lo;
    float w = u1 - u0;
    if (w < 1e-3) return saturate(0.5 * (u0 + u1));
    float a = u0 <= 0.0 ? 0.0 : (u0 < 1.0 ? 0.5 * u0 * u0 : u0 - 0.5);
    float b = u1 <= 0.0 ? 0.0 : (u1 < 1.0 ? 0.5 * u1 * u1 : u1 - 0.5);
    return (b - a) / w;
}

// How much of the texel `pix` (within its tile) a shape covers, from its
// entry there.
float covered(uint entry, uint2 pix, bool even_odd) {
    uint piece = uint(B1[entry * 2]);
    int sum = B1[entry * 2 + 1] * int(ACC_SCALE);
    float x = float(pix.x);
    float y = float(pix.y);
    while (piece != 0) {
        uint r = (piece - 1) * 3;
        uint a = B3[r];
        uint b = B3[r + 1];
        uint n = B3[r + 2];
        float y0 = float(a >> 16) / STEPS;
        float y1 = float(b >> 16) / STEPS;
        uint left = n & 3;
        if (left == 1) sum -= int(round(saturate(y + 1.0 - y0) * ACC_SCALE));
        if (left == 2) sum += int(round(saturate(y + 1.0 - y1) * ACC_SCALE));
        float ya = clamp(y0, y, y + 1.0);
        float yb = clamp(y1, y, y + 1.0);
        if (ya != yb) {
            float x0 = float(a & 0xffff) / STEPS;
            float x1 = float(b & 0xffff) / STEPS;
            float k = (x1 - x0) / (y1 - y0);
            float xlo = min(x0, x1);
            float xhi = max(x0, x1);
            float xa = clamp(x0 + (ya - y0) * k, xlo, xhi);
            float xb = clamp(x0 + (yb - y0) * k, xlo, xhi);
            sum += int(round((yb - ya) * right_of(min(xa, xb), max(xa, xb), x) * ACC_SCALE));
        }
        piece = n >> 2;
    }
    float a = abs(float(sum)) / ACC_SCALE;
    return even_odd ? 1.0 - abs(1.0 - (a - 2.0 * floor(a * 0.5))) : min(a, 1.0);
}

// ---------------------------------------------------------------- pictures

float4 picture(uint b, int2 pix) {
    switch (b) {
    case 0: return load_t(T0, pix, 16);
    case 1: return load_t(T1, pix, 19);
    case 2: return load_t(T2, pix, 22);
    case 3: return load_t(T3, pix, 25);
    case 4: return load_t(T4, pix, 28);
    case 5: return load_t(T5, pix, 31);
    case 6: return load_t(T6, pix, 34);
    case 7: return load_t(T7, pix, 37);
    case 8: return load_t(T8, pix, 40);
    case 9: return load_t(T9, pix, 43);
    case 10: return load_t(T10, pix, 46);
    case 11: return load_t(T11, pix, 49);
    case 12: return load_t(T12, pix, 52);
    case 13: return load_t(T13, pix, 55);
    case 14: return load_t(T14, pix, 58);
    case 15: return load_t(T15, pix, 61);
    default: return float4(0.0);
    }
}

// -------------------------------------------------------------------- items

struct Place {
    int2 tile;
    uint2 pix;    // within the tile
    int2 frame;   // on the frame's grid
};

// What item `it` shows here at sample `s`.
float4 shown(uint it, uint flags, uint s, Place at) {
    uint k = (flags & HELD) != 0 ? 0 : s;
    uint o = fd(it + 2) + (sample0() + k) * fd(it + 3);
    if ((flags & PICTURE) != 0) return picture((flags >> 8) & 255, at.frame) * ff(o);
    if ((flags & FILL) != 0) return float4(ff(o), ff(o + 1), ff(o + 2), ff(o + 3));
    int2 t = at.tile - int2(int(fd(it + 4) & 0xffff), int(fd(it + 4) >> 16));
    uint size = fd(it + 5);
    if (t.x < 0 || t.y < 0 || t.x >= int(size & 0xffff) || t.y >= int(size >> 16)) return float4(0.0);
    uint e = entry_of(it, flags, k) + uint(t.y) * (size & 0xffff) + uint(t.x);
    float c = covered(e, at.pix, (flags & EVEN_ODD) != 0);
    if (c <= 0.0) return float4(0.0);
    return float4(ff(o), ff(o + 1), ff(o + 2), ff(o + 3)) * c;
}

// Color so far (and, in alpha, how much of what lies below shows through:
// nothing hides more than all of it).
float4 under(float4 u, float4 c) { return float4(u.rgb + u.a * c.rgb, u.a * max(1.0 - c.a, 0.0)); }

static const float4 NOTHING = float4(0.0, 0.0, 0.0, 1.0);

#ifdef SCOPED
// A scope: what it does, how deep it is, the scopes it is in at each depth
// (itself last), its opacity.
static const uint SCOPE = 8;
static const uint DEPTH = 5;   // scopes inside one another, and the whole
static const uint FADE = 0;
static const uint MASK = 1;
static const uint MATTE = 2;
static const uint SOURCE = 3;
static const uint INVERTED = 256;

struct Pixel {
    float4 at[DEPTH];
    float lets[DEPTH];   // what a mask lets through
    uint path[DEPTH];
    uint depth;
    uint scope;
};

void leave(inout Pixel p, uint s, uint to) {
    while (p.depth > to) {
        uint d = p.depth;
        uint o = at_scopes() + p.path[d] * SCOPE;
        uint kind = fd(o) & 255;
        float4 g = p.at[d];
        p.depth = d - 1;
        if (kind == MATTE) {
            float a = 1.0 - g.a;
            p.lets[d - 1] = (fd(o) & INVERTED) != 0 ? 1.0 - a : a;
            continue;
        }
        float k = 1.0;
        if (kind == FADE) k = ff(fd(o + 6) + (sample0() + s) * fd(o + 7));
        if (kind == SOURCE) k = p.lets[d - 1];
        p.at[d - 1] = under(p.at[d - 1], float4(g.rgb, 1.0 - g.a) * k);
    }
}

// Into scope `to`.
void go(inout Pixel p, uint s, uint to) {
    if (p.scope == to) return;
    uint o = at_scopes() + to * SCOPE;
    uint deep = fd(o + 1);
    uint common = 0;
    while (common < p.depth && common < deep && p.path[common + 1] == fd(o + 2 + common)) common += 1;
    leave(p, s, common);
    for (uint d = common + 1; d <= deep; d++) {
        uint id = fd(o + 1 + d);
        p.path[d] = id;
        p.at[d] = NOTHING;
        // With no matte here, nothing is let through (or everything).
        p.lets[d] = (fd(at_scopes() + id * SCOPE) & INVERTED) != 0 ? 1.0 : 0.0;
        p.depth = d;
    }
    p.scope = to;
}

bool full(Pixel p) { return p.depth == 0 && p.at[0].a <= 0.0; }

void lay(inout Pixel p, uint it, uint s, Place at) {
    uint flags = fd(it + 7);
    uint only = only_in(flags);
    if (only != 0 && only - 1 != sample0() + s) return;
    go(p, s, fd(it + 8));
    if (p.at[p.depth].a <= 0.0) return;
    p.at[p.depth] = under(p.at[p.depth], shown(it, flags, s, at));
}

float4 finish(inout Pixel p, uint s) {
    leave(p, s, 0);
    return p.at[0];
}

void start(out Pixel p) {
    p.depth = 0;
    p.scope = 0;
    for (uint d = 0; d < DEPTH; d++) {
        p.at[d] = NOTHING;
        p.lets[d] = 0.0;
        p.path[d] = 0;
    }
}
#else
struct Pixel {
    float4 at;
};

bool full(Pixel p) { return p.at.a <= 0.0; }

void lay(inout Pixel p, uint it, uint s, Place at) {
    uint flags = fd(it + 7);
    uint only = only_in(flags);
    if (only != 0 && only - 1 != sample0() + s) return;
    p.at = under(p.at, shown(it, flags, s, at));
}

float4 finish(inout Pixel p, uint s) { return p.at; }

void start(out Pixel p) { p.at = NOTHING; }
#endif

[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint li: SV_GroupIndex) {
    Place at;
    at.tile = int2(int(gid.x), int(gid.y) + int(first_row()));
    at.pix = ltid.xy;
    int2 pix = int2(gid.xy) * TILE + int2(ltid.xy) + int2(0, int(P[6]));
    at.frame = pix + int2(pf2(7));
    uint marks = (gid.y * tiles_w() + gid.x) * n_words();
    uint pages = (n_words() + PAGE - 1) / PAGE;
    bool one = pages <= 1;
    if (one) list(0, marks, li);
    // Round 0 draws what holds still at the bottom: the same in every sample.
    // Then one round a sample (one for all where nothing moves).
    uint rounds = !one || g_moving > 0 ? samples() : 1;
    float4 below = NOTHING;
    float4 total = float4(0.0);
    for (uint r = 0; r <= rounds; r++) {
        uint s = r == 0 ? 0 : r - 1;
        Pixel p;
        start(p);
        for (uint k = 0; k < pages; k++) {
            uint page = pages - 1 - k;
            if (!one) list(page, marks, li);
            uint still = one ? g_moving : g_count;
            uint from = r == 0 ? still : 0;
            uint to = r == 0 ? g_count : still;
            for (uint i = from; i < to; i++) {
                if (full(p)) break;
                lay(p, item(page * LISTED + listed(i)), s, at);
            }
        }
        float4 v = finish(p, s);
        if (r == 0) {
            below = v;
        } else {
            total += under(v, float4(below.rgb, 1.0 - below.a));
        }
    }
    total /= float(rounds);
    uint w, h;
    OUT.GetDimensions(w, h);
    if (uint(pix.x) < w && uint(pix.y) < h) OUT.Store(uint2(pix), float4(total.rgb, 1.0 - total.a));
}
