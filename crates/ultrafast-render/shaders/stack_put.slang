// Copies B2 into B3 from float4 [5] on. Params: [4] how many float4s, [5]
// where to, as two numbers (millions and the rest).
[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    uint n = uint(P[4]);
    if (id.x >= n) return;
    uint to = (uint(P[5]) * 1048576 + uint(P[6]) + id.x) * 4;
    uint4 v = asuint(B2[id.x]);
    B3[to] = v.x;
    B3[to + 1] = v.y;
    B3[to + 2] = v.z;
    B3[to + 3] = v.w;
}
