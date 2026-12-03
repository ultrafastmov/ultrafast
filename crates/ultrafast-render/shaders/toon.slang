// Paints a lit path from the coverage k_toon_cover kept.

// Coverage of plane `base` at region texel (x, y); nothing outside it.
float toon_at(int base, int x, int y, int rw, int rh) {
    if (x < 0 || y < 0 || x >= rw || y >= rh) return 0.0;
    return float(B1[base + y * (rw + 2) + x]) / ACC_SCALE;
}

// The same between texels (p: texel centers at whole numbers).
float toon_cov(int base, float2 p, int rw, int rh) {
    float2 f = floor(p);
    float2 u = p - f;
    int x = int(f.x);
    int y = int(f.y);
    float a = lerp(toon_at(base, x, y, rw, rh), toon_at(base, x + 1, y, rw, rh), u.x);
    float b = lerp(toon_at(base, x, y + 1, rw, rh), toon_at(base, x + 1, y + 1, rw, rh), u.x);
    // Coverage is already a pixel's average; averaged again between texels
    // an edge would be two pixels soft. Steepened, it is about one.
    return saturate((lerp(a, b, u.y) - 0.5) * 1.7 + 0.5);
}

// Paints a lit path. Params: [4..6] region size, [6..8] region origin
// (device texels), [8] plane the light's edges are cut from, [9] 1 for a
// point light, [10..12] the light (a point, or the direction toward it), in
// device texels, [12] lit width, [13] shade width, [14] lit strength, [15]
// shade strength, [16] reach (0: none), [17..21] base, [21..25] shade,
// [25..29] lit (linear premultiplied), [29] the light's px per device texel
// (for its reach). With a texture: [30..43], as `textured` reads them.
[shader("compute")]
[numthreads(8, 8, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    uint tw, th;
    OUT.GetDimensions(tw, th);
    if (id.x >= tw || id.y >= th) return;
    int rw = int(P[4]);
    int rh = int(P[5]);
    int x = int(id.x);
    int y = int(id.y);
    if (x >= rw || y >= rh) {
        OUT.Store(id.xy, float4(0.0));
        return;
    }
    float cov = toon_at(0, x, y, rw, rh);
    if (cov <= 0.0) {
        OUT.Store(id.xy, float4(0.0));
        return;
    }
    int edge = int(P[8] + 0.5) * (rw + 2) * rh;
    float2 p = float2(x, y);
    float2 d = float2(P[10], P[11]);
    float lit_k = P[14];
    if (P[9] > 0.5) {
        d -= p + 0.5 + float2(P[6], P[7]);
        float dist = length(d);
        d = dist > 1e-3 ? d / dist : float2(0.0);
        if (P[16] > 0.0) lit_k *= 1.0 - smoothstep(0.6, 1.0, dist * P[29] / P[16]);
    }
    float lit = P[12] > 0.0 ? lit_k * (1.0 - toon_cov(edge, p + d * P[12], rw, rh)) : 0.0;
    float shade = P[13] > 0.0 ? P[15] * (1.0 - toon_cov(edge, p - d * P[13], rw, rh)) : 0.0;
    float4 c = lerp(pf4(17), pf4(21), shade);
    c = lerp(c, pf4(25), lit);
#ifdef TEXTURED
    c = textured(c, p + 0.5 + float2(P[6], P[7]), 30);
#endif
    OUT.Store(id.xy, c * cov);
}
