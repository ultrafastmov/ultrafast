// Blurs soft pictures, many at once, one threadgroup a tile of where they
// were drawn. Params: [4] 0: across, from where they were drawn (B7) into B3;
// 1: down, from there to where they are kept (OUT). [5], [6]: tiles across and
// down.
// The run's data: [0] texels across what they were drawn in; [1] where the
// pictures are; from [2] on, per tile, which picture has it (plus one; 0:
// none). A picture: [0], [1] its first texel there, [2], [3] its size, [4]
// where it is kept (x, y: sixteen bits each), [5] what its weights fall by, [6]
// how many texels far they go, [7] whether one number a texel does (its
// coverage).
static const uint SOFT_WORDS = 8;
// (As in paint.rs.)
static const int FAR = 12;
static const int LONG = 16 + 2 * FAR;

// The texels a tile's look at: along the way they are blurred, and across it.
groupshared float4 g_all[LONG * 16];
groupshared float g_one[LONG * 16];

float4 four(uint v, uint w) {
    return float4(unpackHalf2x16ToFloat(v), unpackHalf2x16ToFloat(w));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lane: SV_GroupIndex) {
    uint across = uint(P[5]);
    if (gid.x >= across || gid.y >= uint(P[6])) return;
    uint owner = fd(2 + gid.y * across + gid.x);
    if (owner == 0) return;
    uint pic = fd(1) + (owner - 1) * SOFT_WORDS;
    int2 from = int2(int(fd(pic)), int(fd(pic + 1)));
    int2 size = int2(int(fd(pic + 2)), int(fd(pic + 3)));
    int2 tile = int2(gid.xy * 16) - from;
    int far = int(fd(pic + 6));
    bool one = fd(pic + 7) != 0;
    bool second = P[4] > 0.5;
    for (uint k = lane; k < uint(LONG * 16); k += 256) {
        int along = int(k) % LONG - FAR;
        int2 p = tile + (second ? int2(int(k) / LONG, along) : int2(along, int(k) / LONG));
        bool there = along >= -far && along < 16 + far && all(p >= 0) && all(p < size);
        uint a = uint((from.y + p.y) * int(fd(0)) + from.x + p.x) * 2;
        if (one) {
            float v = 0.0;
            if (there) v = second ? asfloat(B3[a]) : unpackHalf2x16ToFloat(B7[a + 1]).y;
            g_one[k] = v;
        } else {
            float4 v = float4(0.0);
            if (there) v = second ? four(B3[a], B3[a + 1]) : four(B7[a], B7[a + 1]);
            g_all[k] = v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    int2 here = int2(ltid.xy);
    int at = second ? here.x * LONG + here.y + FAR : here.y * LONG + here.x + FAR;
    float fall = ff(pic + 5);
    float sum = 1.0;
    float alone = one ? g_one[at] : 0.0;
    float4 all4 = one ? float4(0.0) : g_all[at];
    for (int i = 1; i <= far; i++) {
        float w = exp(-float(i * i) * fall);
        sum += 2.0 * w;
        if (one) {
            alone += (g_one[at - i] + g_one[at + i]) * w;
        } else {
            all4 += (g_all[at - i] + g_all[at + i]) * w;
        }
    }
    alone /= sum;
    all4 /= sum;
    int2 p = tile + here;
    bool inside = all(p < size);
    if (!inside) return;
    if (second) {
        uint to = fd(pic + 4);
        OUT.Store(uint2(to & 0xffff, to >> 16) + uint2(p), one ? float4(alone) : all4);
        return;
    }
    uint a = uint((from.y + p.y) * int(fd(0)) + from.x + p.x) * 2;
    if (one) {
        B3[a] = asuint(alone);
    } else {
        B3[a] = packHalf2x16(all4.rg);
        B3[a + 1] = packHalf2x16(all4.ba);
    }
}
