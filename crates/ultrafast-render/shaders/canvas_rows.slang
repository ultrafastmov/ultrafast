// One thread per row of an item's tiles, and set of these: adds up the windings from
// the left, and marks the tiles the item may show in.

// Entries looked at at a time: what is read of them is all on its way at once.
static const int AT_ONCE = 16;

[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    uint r = id.x;
    if (r >= n_rows()) return;
    uint i = fd(at_rows() + r);
    uint it = item(i);
    uint flags = fd(it + 3);
    uint s = id.y;
    // (What has no edges is looked at once.)
    if (stop_of(flags, s) == NEVER || (s > 0 && (flags & KIND) > HIDDEN)) return;
    int tx = low(fd(it));
    int tw = int(fd(it + 1) & 0xffff);
    uint y = r - fd(it + 12);
    int row = high(fd(it)) + int(y);
    // The part of the row that is in the picture.
    bool seen = row >= int(first_row()) && row < int(last_row()) && (flags & KIND) != HIDDEN;
    int c0 = seen ? max(-tx, 0) : 0;
    int c1 = seen ? min(tw, int(tiles_w()) - tx) : 0;
    seen = c0 < c1;
    int words = int(n_words());
    // (Where it is not in the picture this is not read.)
    int mark = ((row - int(first_row())) * int(tiles_w()) + tx) * words + int(i >> 5);
    uint bit = 1u << (i & 31);
    if ((flags & KIND) > HIDDEN) {
        for (int x = c0; x < c1; x++) {
            InterlockedOr(B4[uint(mark + x * words)], bit);
        }
        return;
    }
    bool even_odd = (flags & EVEN_ODD) != 0;
    uint e = entry_of(it, s) + y * uint(tw);
    int wind = 0;
    for (int x = 0; x < tw; x += AT_ONCE) {
        int first[AT_ONCE];
        int change[AT_ONCE];
        uint marks[AT_ONCE];
        [ForceUnroll]
        for (int k = 0; k < AT_ONCE; k++) {
            int c = min(x + k, tw - 1);
            uint at = (e + uint(c)) * 2;
            first[k] = B1[at];
            change[k] = B1[at + 1];
            marks[k] = B4[seen ? uint(mark + clamp(c, c0, c1 - 1) * words) : 0];
        }
        [ForceUnroll]
        for (int k = 0; k < AT_ONCE; k++) {
            int c = x + k;
            if (c < tw) {
                wind += change[k];
                if (wind != change[k]) B1[(e + uint(c)) * 2 + 1] = wind;
                bool inside = even_odd ? (wind & 1) != 0 : wind != 0;
                if (c >= c0 && c < c1 && (inside || first[k] != 0) && (marks[k] & bit) == 0) {
                    InterlockedOr(B4[uint(mark + c * words)], bit);
                }
            }
        }
    }
}
