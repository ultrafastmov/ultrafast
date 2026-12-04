// One threadgroup per block of up to 64 lines and sample.
// Block: item, first line, lines, first piece, pieces it has room for (per
// sample it shows in). A first line of 2^31 or more is in the frame's data
// instead.
static const uint BLOCK = 5;

groupshared uint g_need[64];

float2 moved(uint xf, float2 p) {
    precise float x = ff(xf) * p.x + ff(xf + 2) * p.y + ff(xf + 4);
    precise float y = ff(xf + 1) * p.x + ff(xf + 3) * p.y + ff(xf + 5);
    return float2(x, y);
}

int tile_of(float v) { return int(floor(v / float(TILE))); }

uint step_of(float v, int tile) {
    return uint(clamp(round((v - float(tile * TILE)) * STEPS), 0.0, float(TILE) * STEPS));
}

// Where on the line through `a` and `b` (a left or right of x, b on the
// other side) x is crossed.
float cross_y(float2 a, float2 b, float x) { return a.y + (x - a.x) * ((b.y - a.y) / (b.x - a.x)); }

struct Hook {
    uint entry;   // of the item's first tile at this sample
    int tx, ty;   // the item's first tile
    int tw, th;
    uint next;    // the next piece's place
    uint end;     // past the last
};

// Hangs the piece from `a` to `b` on tile (c, k). `left`: 1 where `a` came
// in over the tile's left edge, 2 where `b` goes out over it.
void hang(inout Hook h, int c, int k, float2 a, float2 b, uint left) {
    if (c < h.tx || c >= h.tx + h.tw) return;
    uint ay = step_of(a.y, k);
    uint by = step_of(b.y, k);
    if (ay == by && left == 0) return;
    if (h.next >= h.end) return;
    uint at = h.next;
    h.next += 1;
    uint e = h.entry + uint(k - h.ty) * uint(h.tw) + uint(c - h.tx);
    int before;
    InterlockedExchange(B1[e * 2], int(at + 1), before);
    B3[at * 3] = step_of(a.x, c) | (ay << 16);
    B3[at * 3 + 1] = step_of(b.x, c) | (by << 16);
    B3[at * 3 + 2] = (uint(before) << 2) | left;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint li: SV_GroupIndex) {
    uint o = at_blocks() + (gid.x + uint(P[6])) * BLOCK;
    uint s = gid.y;
    uint it = item(fd(o));
    uint count = fd(o + 2);
    uint flags = fd(it + 7);
    bool on = li < count && (only_in(flags) == 0 || only_in(flags) - 1 == sample0() + s);
    Hook h;
    h.tx = int(fd(it + 4) & 0xffff);
    h.ty = int(fd(it + 4) >> 16);
    h.tw = int(fd(it + 5) & 0xffff);
    h.th = int(fd(it + 5) >> 16);
    h.entry = entry_of(it, flags, s);
    float2 a = float2(0.0);
    float2 b = float2(0.0);
    if (on) {
        uint line = fd(o + 1);
        float4 v;
        if (line >= 0x80000000u) {
            uint w = (line & 0x7fffffffu) + li * 4;
            v = float4(ff(w), ff(w + 1), ff(w + 2), ff(w + 3));
        } else {
            v = B2[line + li];
        }
        uint xf = fd(it) + (sample0() + s) * fd(it + 1);
        a = moved(xf, v.xy);
        b = moved(xf, v.zw);
        on = all(abs(a) < 1e9) && all(abs(b) < 1e9);
    }
    // From the top down; `up`: the outline runs the other way.
    bool up = b.y < a.y;
    float2 p = up ? b : a;
    float2 q = up ? a : b;
    int r0 = tile_of(p.y);
    int r1 = tile_of(q.y);
    float xlo = min(p.x, q.x);
    float xhi = max(p.x, q.x);
    int k0 = max(r0, h.ty);
    int k1 = min(r1, h.ty + h.th - 1);
    int c0 = max(tile_of(xlo), h.tx);
    int c1 = min(tile_of(xhi), h.tx + h.tw - 1);
    on = on && k0 <= k1;
    // Room for its pieces: a straight line through these rows and columns
    // visits at most so many tiles.
    g_need[li] = on && c0 <= c1 ? uint((k1 - k0) + (c1 - c0) + 1) : 0;
    GroupMemoryBarrierWithGroupSync();
    if (!on) return;
    uint before = 0;
    for (uint i = 0; i < li; i++) before += g_need[i];
    uint room = fd(o + 4);
    // (What shows in one sample only has room for that one.)
    uint first = fd(o + 3) + (only_in(flags) != 0 ? 0 : s) * room;
    h.next = min(first + before, first + room);
    h.end = min(h.next + g_need[li], first + room);
    float slope = q.y > p.y ? (q.x - p.x) / (q.y - p.y) : 0.0;
    int dir = up ? -1 : 1;
    float xa = k0 == r0 ? p.x : clamp(p.x + (float(k0 * TILE) - p.y) * slope, xlo, xhi);
    for (int k = k0; k <= k1; k++) {
        float ya = k == r0 ? p.y : float(k * TILE);
        float yb = k == r1 ? q.y : float((k + 1) * TILE);
        float xb = q.x;
        if (k != r1) {
            xb = clamp(p.x + (float((k + 1) * TILE) - p.y) * slope, xlo, xhi);
            xb = slope >= 0.0 ? max(xb, xa) : min(xb, xa);
        }
        // Over the top of this row: every tile to the right has it on its
        // left.
        if (k > r0) {
            int c = max(tile_of(xa) + 1, h.tx);
            if (c < h.tx + h.tw) {
                uint e = h.entry + uint(k - h.ty) * uint(h.tw) + uint(c - h.tx);
                InterlockedAdd(B1[e * 2 + 1], dir);
            }
        }
        float2 from = float2(xa, ya);
        float2 to = float2(xb, yb);
        int ca = tile_of(xa);
        int cb = tile_of(xb);
        bool right = cb >= ca;
        int c = ca;
        float2 cur = from;
        // Straight to the shape's own tiles.
        bool here = true;
        if (right && c < h.tx) {
            here = cb >= h.tx;
            c = h.tx;
            if (here) cur = float2(float(c * TILE), clamp(cross_y(from, to, float(c * TILE)), ya, yb));
        } else if (!right && c >= h.tx + h.tw) {
            here = cb < h.tx + h.tw;
            c = h.tx + h.tw - 1;
            if (here) cur = float2(float((c + 1) * TILE), clamp(cross_y(from, to, float((c + 1) * TILE)), ya, yb));
        }
        while (here) {
            bool last = c == cb;
            float2 nxt = to;
            if (!last) {
                float x = float((right ? c + 1 : c) * TILE);
                nxt = float2(x, clamp(cross_y(from, to, x), cur.y, yb));
            }
            // Crossings of the tile's left edge.
            bool came = right && c > ca;
            bool goes = !right && !last;
            if (up) {
                hang(h, c, k, nxt, cur, came ? 2 : goes ? 1 : 0);
            } else {
                hang(h, c, k, cur, nxt, came ? 1 : goes ? 2 : 0);
            }
            cur = nxt;
            c += right ? 1 : -1;
            here = !last && c >= h.tx && c < h.tx + h.tw;
        }
        xa = xb;
    }
}
