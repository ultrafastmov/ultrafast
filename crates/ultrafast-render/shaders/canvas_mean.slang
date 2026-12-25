// Adds up pictures of a canvas that are the average of some of a frame's
// samples each: the sum so far (T1; [4]: how much it counts), one more (T0; [5]:
// how many samples it is of), divided by [6]. (Whole numbers, divided at the
// end: what is opaque in all of them is opaque.)
[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 at: SV_DispatchThreadID) {
    uint w, h;
    OUT.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    int3 p = int3(int2(at.xy), 0);
    OUT.Store(at.xy, (T1.Load(p) * P[4] + T0.Load(p) * P[5]) / P[6]);
}
