// ---------------------------------------------------------------- toon light
// Flat light on paths. A lit path's coverage is kept in the accumulator
// (k_toon_cover), then looked up a little toward and away from the light
// (k_toon): the part of a shape whose neighbor toward the light is outside
// it is lit, the part whose neighbor away from the light is outside it is
// in shade.

groupshared float toon_sums[256];

// Prefix-sums the rows of one plane of the accumulator into coverage, kept
// in place (ACC_SCALE fixed point). One threadgroup of 256 per row.
// Params: [4] fill rule, [5..7] region size, [7] plane.
[shader("compute")]
[numthreads(256, 1, 1)]
void k_toon_cover(uint3 gtid: SV_GroupThreadID, uint3 gid: SV_GroupID) {
    bool even_odd = P[4] > 0.5;
    int rw = int(P[5]);
    int rh = int(P[6]);
    int y = int(gid.y);
    if (y >= rh) return;
    int base = int(P[7] + 0.5) * (rw + 2) * rh + y * (rw + 2);
    int chunk = (rw + 255) / 256;
    int start = min(int(gtid.x) * chunk, rw);
    int end = min(start + chunk, rw);
    float local = 0.0;
    for (int x = start; x < end; x++) local += float(B1[base + x]);
    toon_sums[gtid.x] = local;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1; off < 256; off <<= 1) {
        float v = gtid.x >= off ? toon_sums[gtid.x - off] : 0.0;
        GroupMemoryBarrierWithGroupSync();
        toon_sums[gtid.x] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    float acc = gtid.x > 0 ? toon_sums[gtid.x - 1] : 0.0;
    GroupMemoryBarrierWithGroupSync();
    for (int x = start; x < end; x++) {
        acc += float(B1[base + x]);
        float a = abs(acc) / ACC_SCALE;
        float cov = even_odd ? 1.0 - abs(1.0 - (a - 2.0 * floor(a * 0.5))) : min(a, 1.0);
        B1[base + x] = int(round(cov * ACC_SCALE));
    }
}
