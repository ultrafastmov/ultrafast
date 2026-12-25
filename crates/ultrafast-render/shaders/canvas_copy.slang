// Copies what the picture T0 shows of the frame into B3, as a soft picture.
// Params: [4], [5] the first texel of the frame, [6], [7] texels across and
// down, [8], [9] where to, as two numbers (millions and the rest), [10..12]
// where the picture sits (frame px) and its texel size.
[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    uint2 size = uint2(uint(P[6]), uint(P[7]));
    if (id.x >= size.x || id.y >= size.y) return;
    uint to = (uint(P[8]) * 1048576 + uint(P[9]) + id.y * size.x + id.x) * 2;
    float4 v = load_t(T0, int2(id.xy) + int2(int(P[4]), int(P[5])), 10);
    // (Nothing hides more than all that lies below it.)
    v.a = min(v.a, 1.0);
    B3[to] = packHalf2x16(v.rg);
    B3[to + 1] = packHalf2x16(v.ba);
}
