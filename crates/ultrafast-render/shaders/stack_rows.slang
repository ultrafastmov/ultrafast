// One thread per row of an item's tiles: adds up the windings from the left,
// and marks the tiles the item may show in.
[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    uint r = id.x;
    if (r >= n_rows()) return;
    uint i = fd(at_rows() + r);
    uint it = item(i);
    uint flags = fd(it + 7);
    uint tx = fd(it + 4) & 0xffff;
    uint ty = fd(it + 4) >> 16;
    uint tw = fd(it + 5) & 0xffff;
    uint y = r - fd(it + 9);
    uint words = n_words();
    uint mark = ((ty + y - first_row()) * tiles_w() + tx) * words + (i >> 5);
    uint bit = 1u << (i & 31);
    if ((flags & (PICTURE | FILL)) != 0) {
        for (uint x = 0; x < tw; x++) {
            InterlockedOr(B4[mark + x * words], bit);
        }
        return;
    }
    bool even_odd = (flags & EVEN_ODD) != 0;
    uint only = only_in(flags);
    uint n = (flags & HELD) != 0 ? 1 : samples();
    for (uint s = 0; s < n; s++) {
        if (only != 0 && only - 1 != sample0() + s) continue;
        uint e = entry_of(it, flags, s) + y * tw;
        int wind = 0;
        for (uint x = 0; x < tw; x++) {
            int change = B1[(e + x) * 2 + 1];
            wind += change;
            if (wind != change) B1[(e + x) * 2 + 1] = wind;
            bool inside = even_odd ? (wind & 1) != 0 : wind != 0;
            if (inside || B1[(e + x) * 2] != 0) {
                uint w = mark + x * words;
                if ((B4[w] & bit) == 0) InterlockedOr(B4[w], bit);
            }
        }
    }
}
