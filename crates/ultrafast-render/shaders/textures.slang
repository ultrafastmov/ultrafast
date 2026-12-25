// ------------------------------------------------------------ path textures
// Textures of drawn shapes: how much a point is darkened (-1) or lightened
// (+1). Points are px in the shape's own space, so a texture moves, turns
// and zooms with its shape and is drawn again at each size; `px` is how many
// of them a device texel covers, and detail finer than that fades out.

static const uint2 TX_CELL = uint2(0x9E3779B9u, 0x85EBCA6Bu);
uint2 tx_cell(float2 p) { return uint2(int2(floor(p)) + int2(32768)) * TX_CELL; }

float tx_mixed(uint h) {
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h);
}

float tx_hash(float2 p) {
    uint2 c = tx_cell(p);
    return tx_mixed(c.x ^ c.y) / 4294967296.0;
}

float2 tx_hash2(float2 p) { return float2(tx_hash(p), tx_hash(p + float2(157.0, 89.0))); }

// Value noise, 0..1, one cell a unit.
float tx_noise(float2 p) {
    float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    // (`tx_hash` at its four corners.)
    uint2 c = tx_cell(i);
    uint2 d = c + TX_CELL;
    float a = lerp(tx_mixed(c.x ^ c.y), tx_mixed(d.x ^ c.y), f.x);
    float b = lerp(tx_mixed(c.x ^ d.y), tx_mixed(d.x ^ d.y), f.x);
    return lerp(a, b, f.y) / 4294967296.0;
}

// How much detail of this size (px) shows at `px` to a texel.
float tx_shown(float size, float px) { return saturate(1.5 - 1.5 * px / size); }

// Noise of this cell size, -1..1.
float tx_grainy(float2 p, float2 cell, float px) {
    return (tx_noise(p / cell) * 2.0 - 1.0) * tx_shown(min(cell.x, cell.y), px);
}

// Coverage of the inside of a distance (px), one texel soft.
float tx_in(float d, float px) { return saturate(0.5 - d / max(px, 1e-4)); }

float tx_paper(float2 p, float px) {
    return 0.5 * tx_grainy(p, float2(2.2), px) + 0.25 * tx_grainy(p + 71.0, float2(9.0, 5.0), px)
        + 0.3 * tx_grainy(p + 37.0, float2(64.0), px);
}

// Specks 1.5 px across, one random shade each. Over two texels wide they
// would show as squares, so by four they are drawn as smooth noise of the
// same size, as strong.
float tx_grain(float2 p, float px) {
    float s = tx_hash(p / 1.5) * 2.0 - 1.0;
    float k = smoothstep(2.0, 4.0, 1.5 / max(px, 1e-4));
    if (k > 0.0) {
        // Two lattices turned apart, so no square shows through.
        float2 q = p / 1.5;
        float a = tx_noise(q + 17.0);
        float b = tx_noise(float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) + 41.0);
        // (Halfway, two unrelated patterns mixed are weaker than either.)
        s = (s * (1.0 - k) + (a + b - 1.0) * 1.9 * k) / sqrt((1.0 - k) * (1.0 - k) + k * k);
    }
    return s * tx_shown(1.5, px) * 0.8 + 0.2 * tx_grainy(p, float2(5.0), px);
}

// Streaks along x, broken now and then.
float tx_brush(float2 p, float px) {
    float bend = (tx_noise(p / 130.0) - 0.5) * 14.0;
    float2 q = float2(p.x, p.y + bend);
    float s = 0.6 * tx_grainy(q, float2(150.0, 4.0), px) + 0.4 * tx_grainy(q + 13.0, float2(60.0, 1.8), px);
    return (s + 0.35 * tx_grainy(q + 5.0, float2(220.0, 22.0), px)) * 1.1;
}

// Pen strokes along x, each a little off and thicker here and there.
float tx_hatch(float2 p, float px) {
    float gap = 9.0;
    float y = p.y / gap + (tx_noise(float2(p.x / 60.0, floor(p.y / gap))) - 0.5) * 0.35;
    float row = floor(y);
    float w = gap * (0.07 + 0.16 * tx_noise(float2(p.x / 34.0, row * 7.0)));
    float off = abs(y - row - 0.5) * gap;
    return -tx_in(off - w, px);
}

// Dots, one a cell at most, of many sizes. (`squash` is 1 at most.)
float tx_dots(float2 p, float cell, float least, float most, float2 squash, float share, float px) {
    float2 c = floor(p / cell);
    float m = 0.0;
    // Those of the cells around it whose dots can be this far away. (Their
    // middles are 0.15 of a cell or more from its edges.)
    float far = most + 0.5 * max(px, 1e-4) / cell + 0.001;
    float2 f = p / cell - c;
    int2 lo = -int2(f + 0.15 < far);
    int2 hi = int2(1.15 - f < far);
    for (int j = lo.y; j <= hi.y; j++) {
        for (int i = lo.x; i <= hi.x; i++) {
            float2 at = c + float2(i, j);
            if (tx_hash(at + 311.0) > share) continue;
            float2 o = (at + 0.15 + 0.7 * tx_hash2(at)) * cell;
            float2 d = p - o;
            if (dot(d, d) > far * far * cell * cell) continue;
            float r = cell * lerp(least, most, tx_hash(at + 53.0));
            float a = (tx_hash(at + 91.0) - 0.5) * 1.1;
            d = float2(cos(a) * d.x + sin(a) * d.y, cos(a) * d.y - sin(a) * d.x) / squash;
            m = max(m, tx_in(length(d) - r, px));
        }
    }
    return m;
}

float tx_stipple(float2 p, float px) { return -tx_dots(p, 7.0, 0.08, 0.2, float2(1.0), 0.8, px); }

// Flat spots of two sizes, as on stone, earth or hide.
float tx_mottle(float2 p, float px) {
    float big = tx_dots(p, 46.0, 0.12, 0.36, float2(1.0, 0.66), 0.75, px);
    if (big >= 0.7) return -big;
    float small = tx_dots(p + 400.0, 20.0, 0.1, 0.28, float2(1.0, 0.7), 0.5, px);
    return -max(big, small * 0.7);
}

// Threads over and under one another.
float tx_weave(float2 p, float px) {
    float cell = 9.0;
    float2 c = floor(p / cell);
    float2 f = p / cell - c - 0.5;
    bool over = (int(c.x + c.y) & 1) == 0;
    float across = over ? f.y : f.x;
    float along = over ? f.x : f.y;
    float s = (0.42 - abs(across) * 1.9) + 0.25 * cos(along * 3.14159) - 0.25;
    s += 0.25 * tx_grainy(over ? p : p.yx, float2(14.0, 1.6), px);
    return clamp(s, -1.0, 1.0) * tx_shown(cell, px * 2.0);
}

// Short hairs along x, thick at the root and thin at the tip.
float tx_fur(float2 p, float px) {
    float m = 0.0;
    float lean = (tx_noise(p / 90.0) - 0.5) * 10.0;
    float2 q = float2(p.x, p.y + lean);
    float row_h = 5.0;
    float row0 = floor(q.y / row_h);
    for (int j = -1; j <= 1; j++) {
        float row = row0 + float(j);
        float len = 22.0;
        float x = q.x / len + tx_hash(float2(row, 3.0)) * 7.0;
        float col = floor(x);
        float u = x - col;
        float h = tx_hash(float2(row, col) + 17.0);
        float mid = (row + 0.2 + 0.6 * h) * row_h;
        float w = row_h * (0.1 + 0.22 * tx_hash(float2(row, col))) * (1.0 - u);
        float bow = (u * u - u) * row_h * (h - 0.3);
        float d = abs(q.y - mid - bow) - w;
        float cov = tx_in(d, px) * step(0.08, u);
        m += cov * (h > 0.62 ? 0.55 : -0.9);
    }
    return clamp(m, -1.0, 1.0);
}

// Round dots on a turned grid.
float tx_halftone(float2 p, float px) {
    float cell = 8.0;
    float2 q = float2(p.x + p.y, p.y - p.x) * 0.70710678 / cell;
    float2 f = q - floor(q) - 0.5;
    return -tx_in((length(f) - 0.3) * cell, px);
}

float tx_value(int kind, float2 p, float px) {
    switch (kind) {
    case 1: return tx_paper(p, px);
    case 2: return tx_grain(p, px);
    case 3: return tx_brush(p, px);
    case 4: return tx_hatch(p, px);
    case 5: return tx_stipple(p, px);
    case 6: return tx_mottle(p, px);
    case 7: return tx_weave(p, px);
    case 8: return tx_fur(p, px);
    default: return tx_halftone(p, px);
    }
}

// `c` (premultiplied) with a texture on it. Params from `o`: [0] kind,
// [1] amount, [2..4] and [4..6] and [6..8] device texels to the shape's own
// px (x axis, y axis, origin), [8] px a texel covers, [9..13] color of its
// marks, straight (alpha 0: darker and lighter paint).
float4 textured(float4 c, float2 at, int o) {
    float2 p = pf2(o + 2) * at.x + pf2(o + 4) * at.y + pf2(o + 6);
    float s = tx_value(int(P[o] + 0.5), p, P[o + 8]);
    float k = P[o + 1];
    float4 ink = pf4(o + 9);
    if (ink.a > 0.0) return float4(lerp(c.rgb, ink.rgb * c.a, saturate(abs(s) * k * ink.a)), c.a);
    return float4(c.rgb * exp2(1.5 * k * s), c.a);
}
