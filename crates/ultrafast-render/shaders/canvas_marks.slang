// ------------------------------------------------- the items a tile shows
// (GROUP: the threads of a threadgroup, 32 or more. SLOTS: how many tiles it
// looks at, at most: some next to each other.)

static const uint KEPT = 512;   // words of marks kept at hand
groupshared uint g_words[KEPT];
groupshared uint g_some[KEPT / 32];   // which of them have any
// The items drawn for every sample in a tile: from the first, to before the
// last.
groupshared uint g_first[SLOTS];
groupshared uint g_last[SLOTS];

// Words from one tile's marks at hand to the next one's.
uint kept_words() { return (n_words() + 31) & ~31u; }

// The marks of `n` tiles, the first one's are at `marks`. (More than one only
// where there is room for all of them.)
void gather(uint marks, uint n, uint li) {
    uint words = n_words();
    bool keep = words <= KEPT;
    if (li < SLOTS) {
        g_first[li] = 0xffffffffu;
        g_last[li] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint w = li; w < words * n; w += GROUP) {
        uint t = w / words;
        uint at = w - t * words;
        uint v = B4[marks + w];
        if (keep) g_words[t * kept_words() + at] = v;
        while (v != 0) {
            uint i = at * 32 + uint(firstbitlow(v));
            v &= v - 1;
            uint it = item(i);
            if ((fd(it + 3) & HELD) == 0) {
                InterlockedMin(g_first[t], fd(it + 13));
                InterlockedMax(g_last[t], fd(it + 14));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (keep && li * 32 < n * kept_words()) {
        uint some = 0;
        for (uint b = 0; b < 32; b++) {
            uint w = li * 32 + b;
            if (w % kept_words() < words && g_words[w] != 0) some |= 1u << b;
        }
        g_some[li] = some;
    }
    GroupMemoryBarrierWithGroupSync();
}

// The topmost item marked in tile `t` of these (its marks are at `marks`)
// below number `i`, plus one (0: none).
uint below(uint marks, uint t, uint i) {
    if (i == 0) return 0;
    uint w = (i - 1) >> 5;
    uint keep = ((i - 1) & 31) == 31 ? 0xffffffffu : (1u << (((i - 1) & 31) + 1)) - 1;
    if (n_words() > KEPT) {
        // (More than are kept at hand: looked up one by one.)
        uint v = B4[marks + w] & keep;
        while (v == 0) {
            if (w == 0) return 0;
            w -= 1;
            v = B4[marks + w];
        }
        return w * 32 + uint(firstbithigh(v)) + 1;
    }
    uint z = t * kept_words();
    uint v = g_words[z + w] & keep;
    if (v != 0) return w * 32 + uint(firstbithigh(v)) + 1;
    uint a = w >> 5;
    uint m = g_some[z / 32 + a] & ((1u << (w & 31)) - 1);
    while (m == 0) {
        if (a == 0) return 0;
        a -= 1;
        m = g_some[z / 32 + a];
    }
    w = a * 32 + uint(firstbithigh(m));
    return w * 32 + uint(firstbithigh(g_words[z + w])) + 1;
}
