// ---------------------------------------------------------------- coverage

// The mean over x in [lo, hi] of how much of [px, px + 1] is right of it.
float right_of(float lo, float hi, float px) {
    float u0 = px + 1.0 - hi;
    float u1 = px + 1.0 - lo;
    if (u0 >= 1.0) return 1.0;
    if (u1 <= 0.0) return 0.0;
    float w = u1 - u0;
    if (w < 1e-3) return saturate(0.5 * (u0 + u1));
    float a = u0 <= 0.0 ? 0.0 : (u0 < 1.0 ? 0.5 * u0 * u0 : u0 - 0.5);
    float b = u1 <= 0.0 ? 0.0 : (u1 < 1.0 ? 0.5 * u1 * u1 : u1 - 0.5);
    return (b - a) / w;
}

// How much of a texel a sum of signed areas covers.
float ruled(int sum, bool even_odd) {
    float a = abs(float(sum)) / ACC_SCALE;
    return even_odd ? 1.0 - abs(1.0 - (a - 2.0 * floor(a * 0.5))) : min(a, 1.0);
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
    return ruled(sum, even_odd);
}

// The entry of an item's tile that holds the texel (x, y) of the picture, at
// a sample; -1 outside its tiles.
int entry_at(uint it, uint first, int2 t) {
    int2 o = t - int2(low(fd(it)), high(fd(it)));
    int w = low(fd(it + 1));
    if (o.x < 0 || o.y < 0 || o.x >= w || o.y >= high(fd(it + 1))) return -1;
    return int(first) + o.y * w + o.x;
}

// Whether a tile without edges is inside the shape, by how many times that winds
// around it.
bool within(int wind, bool even_odd) { return even_odd ? (wind & 1) != 0 : wind != 0; }
