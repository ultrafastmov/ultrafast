// Works out the masks the steps want (canvas_steps.slang): how much of each
// texel of a tile a shape covers, the same as `covered` says of one. Two of
// them at a time by a threadgroup of 32, a thread for each row of texels. The
// first one also gives the tiles of rows that had too many steps to the painter
// that needs none; all of them, when there are more masks than room for them.

groupshared int g_cells[32 * 18];

uint share_of(int sum, bool even_odd) { return min(uint(ruled(sum, even_odd) * 65536.0 + 0.5), 65535); }

[shader("compute")]
[numthreads(32, 1, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint li: SV_GroupIndex) {
    if (gid.x == 0) {
        bool most = uint(B1[at_counts()]) > room_masks();
        for (uint r = li; r < last_row() - first_row(); r += 32) {
            if (most) B1[at_counts() + 1 + r] = 0x7fffffff;
            if (!late(r)) continue;
            for (uint t = r * tiles_w(); t < (r + 1) * tiles_w(); t++) {
                if (B8[t].y != REST) give(REST, t);
            }
        }
    }
    uint n = min(uint(B1[at_counts()]), room_masks());
    uint all = MASKERS + 1;
    uint row = li & 15;
    uint cells = li * 18;
    uint out0 = at_masks();
    float y = float(row);
    for (uint m = gid.x * 2 + (li >> 4); m < n; m += all * 2) {
        uint job = B9[m];
        uint entry = job & 0x7fffffff;
        bool even_odd = (job >> 31) != 0;
        for (uint x = 0; x < 18; x++) g_cells[cells + x] = 0;
        uint piece = uint(B1[entry * 2]);
        int sum = B1[entry * 2 + 1] * int(ACC_SCALE);
        while (piece != 0) {
            uint r = (piece - 1) * 3;
            uint a = B3[r];
            uint b = B3[r + 1];
            uint next = B3[r + 2];
            float y0 = float(a >> 16) / STEPS;
            float y1 = float(b >> 16) / STEPS;
            uint left = next & 3;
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
                float lo = min(xa, xb);
                float hi = max(xa, xb);
                // What each texel has more than the one on its left: from the
                // first it reaches to the one it is all left of.
                int before = 0;
                uint c = uint(lo);
                for (; c < 16 && float(c) + 1.0 - hi < 1.0; c++) {
                    int v = int(round((yb - ya) * right_of(lo, hi, float(c)) * ACC_SCALE));
                    g_cells[cells + c] += v - before;
                    before = v;
                }
                g_cells[cells + c] += int(round((yb - ya) * ACC_SCALE)) - before;
            }
            piece = next >> 2;
        }
        uint to = out0 + m * MASK + row * 8;
        for (uint x = 0; x < 8; x++) {
            sum += g_cells[cells + x * 2];
            uint v = share_of(sum, even_odd);
            sum += g_cells[cells + x * 2 + 1];
            B9[to + x] = v | share_of(sum, even_odd) << 16;
        }
    }
}
