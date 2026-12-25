// Draws what soft pictures are blurred from, many at once, one threadgroup a
// tile: outlines that each have the tiles they are in to themselves, in one
// color or with a texture. Params: [6] the first row of texels, [7], [8] texels
// across and down.
[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint li: SV_GroupIndex) {
    uint marks = (gid.y * tiles_w() + gid.x) * n_words();
    gather(marks, 1, li);
    int2 pix = int2(gid.xy) * TILE + int2(ltid.xy) + int2(0, int(P[6]));
    int2 size = int2(int(P[7]), int(P[8]));
    if (pix.x >= size.x || pix.y >= size.y) return;
    float4 v = float4(0.0);
    uint i = below(marks, 0, n_items());
    if (i != 0) {
        uint it = item(i - 1);
        uint flags = fd(it + 3);
        int e = entry_at(it, entry_of(it, 0), pix >> 4);
        float c = e < 0 ? 0.0 : covered(uint(e), uint2(pix & 15), (flags & EVEN_ODD) != 0);
        if (c > 0.0) {
            v = cv::pf4(fd(it + 5));
            // (As it would be drawn at any other place.)
            if ((flags & TEXTURED) != 0) v = cv::textured(v, float2(pix - own_tile(it) * TILE) + 0.5, int(fd(it + 9)));
            v *= c;
        }
    }
    uint a = (uint(pix.y) * uint(size.x) + uint(pix.x)) * 2;
    B7[a] = packHalf2x16(v.rg);
    B7[a + 1] = packHalf2x16(v.ba);
}
