// ---------------------------------------------------------------- pictures

float4 picture(uint b, int2 pix) {
    switch (b) {
    case 0: return load_t(T0, pix, 16);
    case 1: return load_t(T1, pix, 19);
    case 2: return load_t(T2, pix, 22);
    case 3: return load_t(T3, pix, 25);
    case 4: return load_t(T4, pix, 28);
    case 5: return load_t(T5, pix, 31);
    case 6: return load_t(T6, pix, 34);
    case 7: return load_t(T7, pix, 37);
    case 8: return load_t(T8, pix, 40);
    case 9: return load_t(T9, pix, 43);
    case 10: return load_t(T10, pix, 46);
    case 11: return load_t(T11, pix, 49);
    case 12: return load_t(T12, pix, 52);
    case 13: return load_t(T13, pix, 55);
    case 14: return load_t(T14, pix, 58);
    case 15: return load_t(T15, pix, 61);
    default: return float4(0.0);
    }
}

// One of its texels.
float4 texel_of(uint b, int2 p) {
    switch (b) {
    case 0: return T0.Load(int3(p, 0));
    case 1: return T1.Load(int3(p, 0));
    case 2: return T2.Load(int3(p, 0));
    case 3: return T3.Load(int3(p, 0));
    case 4: return T4.Load(int3(p, 0));
    case 5: return T5.Load(int3(p, 0));
    case 6: return T6.Load(int3(p, 0));
    case 7: return T7.Load(int3(p, 0));
    case 8: return T8.Load(int3(p, 0));
    case 9: return T9.Load(int3(p, 0));
    case 10: return T10.Load(int3(p, 0));
    case 11: return T11.Load(int3(p, 0));
    case 12: return T12.Load(int3(p, 0));
    case 13: return T13.Load(int3(p, 0));
    case 14: return T14.Load(int3(p, 0));
    case 15: return T15.Load(int3(p, 0));
    default: return float4(0.0);
    }
}

// Nothing hides more than all that lies below it, whatever a shader says.
float4 at_most(float4 c) { return float4(c.rgb, min(c.a, 1.0)); }

// The same, between its texels: `at` in parts of the texture (nothing is around
// it).
float4 tap(uint b, float2 at) {
    switch (b) {
    case 0: return T0.SampleLevel(S, at, 0);
    case 1: return T1.SampleLevel(S, at, 0);
    case 2: return T2.SampleLevel(S, at, 0);
    case 3: return T3.SampleLevel(S, at, 0);
    case 4: return T4.SampleLevel(S, at, 0);
    case 5: return T5.SampleLevel(S, at, 0);
    case 6: return T6.SampleLevel(S, at, 0);
    case 7: return T7.SampleLevel(S, at, 0);
    case 8: return T8.SampleLevel(S, at, 0);
    case 9: return T9.SampleLevel(S, at, 0);
    case 10: return T10.SampleLevel(S, at, 0);
    case 11: return T11.SampleLevel(S, at, 0);
    case 12: return T12.SampleLevel(S, at, 0);
    case 13: return T13.SampleLevel(S, at, 0);
    case 14: return T14.SampleLevel(S, at, 0);
    case 15: return T15.SampleLevel(S, at, 0);
    default: return float4(0.0);
    }
}

// A picture that is moved is read by a curve that goes through its texels
// (Catmull's and Rom's), so that it stays as sharp as it was drawn. How much
// each of four texels in a row counts, `t` of the way from the second to the
// third:
float4 passing(float t) {
    return float4(t * (t * (1.0 - 0.5 * t) - 0.5), 1.0 + t * t * (1.5 * t - 2.5), t * (0.5 + t * (2.0 - 1.5 * t)),
                  t * t * (0.5 * t - 0.5));
}

// What that comes to, divided by all that counted: the curve overshoots at
// edges, and nothing is more than opaque, or less than nothing. (What is all but
// opaque is, or all that lies below it is drawn, too.)
float4 passed(float4 v, float all) {
    v = max(v / all, 0.0);
    v /= max(v.a, 1.0);
    v.a = v.a > 0.9998 ? 1.0 : v.a;
    return v;
}

// A picture at `q` (its texels, their centers at half numbers), between the four
// around that, or (`sharp`) by such a curve: of the sixteen texels that one goes
// by, the corners count next to nothing, and five places say what the others
// come to.
float4 picture_at(uint b, float2 q, bool sharp) {
    float2 per = 1.0 / float2(P[64 + b * 2], P[65 + b * 2]);
    float2 f = floor(q - 0.5);
    float4 x = passing(q.x - 0.5 - f.x);
    float4 y = passing(q.y - 0.5 - f.y);
    float2 in_two = float2(x.y + x.z, y.y + y.z);
    float2 mid = sharp ? f + 0.5 + float2(x.z, y.z) / in_two : q;
    float4 v = float4(0.0);
    float all = 0.0;
    // (In a loop: a GPU's compiler puts all of a function in wherever it is
    // called.)
    [loop]
    for (uint k = 0; k < (sharp ? 5 : 1); k++) {
        float2 at = mid;
        float w = in_two.x * in_two.y;
        if (k == 1) { at.x = f.x - 0.5; w = x.x * in_two.y; }
        if (k == 2) { at.x = f.x + 2.5; w = x.w * in_two.y; }
        if (k == 3) { at.y = f.y - 0.5; w = y.x * in_two.x; }
        if (k == 4) { at.y = f.y + 2.5; w = y.w * in_two.x; }
        if (w == 0.0) continue;
        v += at_most(tap(b, at * per)) * w;
        all += w;
    }
    return sharp ? passed(v, all) : v / all;
}

// Where the texel `pix` is on a picture put on a quad (its map is at `m`), and
// how much of the texel the quad covers.
float3 on_quad(uint m, int2 pix) {
    float3 p = float3(float2(pix) + 0.5, 1.0);
    float inside = 1e30;
    for (uint e = m + 9; e < m + 21; e += 3) {
        inside = min(inside, dot(float3(ff(e), ff(e + 1), ff(e + 2)), p));
    }
    float z = dot(float3(ff(m + 6), ff(m + 7), ff(m + 8)), p);
    // (Behind the projection there is nothing.)
    if (inside <= -0.5 || z <= 1e-6) return float3(0.0);
    float x = dot(float3(ff(m), ff(m + 1), ff(m + 2)), p);
    float y = dot(float3(ff(m + 3), ff(m + 4), ff(m + 5)), p);
    return float3(x / z, y / z, saturate(0.5 + inside));
}

float4 soft_texel(uint first, int2 size, int2 p) {
    if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y) return float4(0.0);
    uint a = (first + uint(p.y * size.x + p.x)) * 2;
    uint v = B6[a];
    uint w = B6[a + 1];
    return float4(unpackHalf2x16ToFloat(v), unpackHalf2x16ToFloat(w));
}

// A copied one at `q` (its texels, their centers at half numbers).
float4 soft_at(uint first, int2 size, float2 q) {
    q -= 0.5;
    if (q.x <= -1.0 || q.y <= -1.0 || q.x >= float(size.x) || q.y >= float(size.y)) return float4(0.0);
    float2 f = floor(q);
    float2 u = q - f;
    int2 i = int2(f);
    float4 a = soft_texel(first, size, i);
    if (u.x == 0.0 && u.y == 0.0) return a;
    a = lerp(a, soft_texel(first, size, i + int2(1, 0)), u.x);
    float4 b = lerp(soft_texel(first, size, i + int2(0, 1)), soft_texel(first, size, i + 1), u.x);
    return lerp(a, b, u.y);
}

// The same by a curve through its texels.
float4 shifted_at(uint first, int2 size, float2 q) {
    if (any(q <= -1.5) || any(q >= float2(size) + 1.5)) return float4(0.0);
    float2 f = floor(q - 0.5);
    float4 x = passing(q.x - 0.5 - f.x);
    float4 y = passing(q.y - 0.5 - f.y);
    float4 v = float4(0.0);
    float all = 0.0;
    [loop]
    for (int k = 0; k < 16; k++) {
        int2 o = int2(k & 3, k >> 2);
        float w = x[o.x] * y[o.y];
        // (Not the corners.)
        if (w == 0.0 || (o.x % 3 == 0 && o.y % 3 == 0)) continue;
        v += soft_texel(first, size, int2(f) - 1 + o) * w;
        all += w;
    }
    return passed(v, all);
}

// A soft picture is read by curves (a cubic spline's: they blur a little, it is
// blurred that much less): as large as its texels are, none of them shows. Four
// places between them say what all sixteen it takes come to.
struct Curve {
    float2 a;
    float2 b;
    float2 k;   // how much the second ones count
};

// (Just as finely as a texture is read between two texels: what lies between
// such steps goes to one or the other by how large the texture is. So a picture
// reads the same wherever it is kept.)
float2 step_near(float2 at) { return floor(at * 256.0 + 0.5) / 256.0; }

// `q`: its texels, their centers at half numbers; `spot`: where its first one
// is; `per`: how much of the texture a texel is (one part of a power of two).
Curve curve(uint spot, int2 size, float2 q, float2 per) {
    q -= 0.5;
    float2 f = floor(q);
    float2 t = q - f;
    float2 s = 1.0 - t;
    float2 w0 = s * s * s / 6.0;
    float2 w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0;
    float2 w3 = t * t * t / 6.0;
    Curve c;
    c.k = 1.0 - w0 - w1;
    // (Its outermost two columns and rows are empty, or nothing reads past
    // them: which of them stands for what lies outside doesn't matter.)
    float2 far = float2(size) - 0.5;
    float2 first = float2(float(spot & 0xffff), float(spot >> 16));
    c.a = (first + step_near(clamp(f - 0.5 + w1 / (w0 + w1), float2(0.5), far))) * per;
    c.b = (first + step_near(clamp(f + 1.5 + w3 / c.k, float2(0.5), far))) * per;
    return c;
}

bool off_soft(int2 size, float2 q) { return any(q <= -1.5) || any(q >= float2(size) + 1.5); }

float4 smooth_at(uint spot, int2 size, float2 q) {
    if (off_soft(size, q)) return float4(0.0);
    Curve c = curve(spot, size, q, float2(ff(30), ff(31)));
    float4 a = lerp(A0.SampleLevel(S, c.a, 0), A0.SampleLevel(S, float2(c.b.x, c.a.y), 0), c.k.x);
    float4 b = lerp(A0.SampleLevel(S, float2(c.a.x, c.b.y), 0), A0.SampleLevel(S, c.b, 0), c.k.x);
    return lerp(a, b, c.k.y);
}

// The same of one with one number a texel.
float single_at(uint spot, int2 size, float2 q) {
    if (off_soft(size, q)) return 0.0;
    Curve c = curve(spot, size, q, float2(ff(28), ff(29)));
    float a = lerp(A1.SampleLevel(S, c.a, 0), A1.SampleLevel(S, float2(c.b.x, c.a.y), 0), c.k.x);
    float b = lerp(A1.SampleLevel(S, float2(c.a.x, c.b.y), 0), A1.SampleLevel(S, c.b, 0), c.k.x);
    return lerp(a, b, c.k.y);
}

// What is worked out per texel, by its kind; [0] of its paint is how much of
// it shows, the rest what the op reads.
float4 made(uint kind, Ctx c, uint o) {
    float k = ff(o);
    o += 1;
    switch (kind) {
    case 0: return cv::g_gradient_linear(c, o) * k;
    case 1: return cv::g_gradient_radial(c, o) * k;
    case 2: return cv::g_gradient_conic(c, o) * k;
    case 3: return cv::g_shape(c, o) * k;
    case 4: return cv::g_checker(c, o) * k;
    case 5: return cv::g_noise(c, o) * k;
    default: return float4(0.0);
    }
}

// -------------------------------------------------------------------- items

struct Place {
    int2 pix;     // texel of the picture
    int2 frame;   // on the frame's grid
};

// What item `it`, which is no outline, shows here at its stop `k`.
float4 shown_there(uint it, uint flags, uint k, Place at) {
    uint o = fd(it + 5) + k * fd(it + 6);
    uint kind = flags & KIND;
    if (kind == FILL) return cv::pf4(o);
    // (Which of those that follow each other its picture is.)
    uint own = own_at(it, flags, k);
    if (kind == PICTURE) return at_most(picture(which(flags) + own, at.frame) * ff(o));
    uint m = fd(it + 7) + k * fd(it + 8);
    bool moved = kind == MOVED || kind == SHIFTED;
    if (kind == PIN || kind == PINNED || moved) {
        float3 q = moved ? float3(own_place(m, at.frame).pos, 1.0) : on_quad(m, at.frame);
        if (q.z <= 0.0) return float4(0.0);
        q.z *= ff(o);
        if (kind == PIN || kind == MOVED) {
            uint b = which(flags) + own;
            uint p = 16 + b * 3;
            return picture_at(b, (q.xy - float2(P[p], P[p + 1])) / P[p + 2], moved) * q.z;
        }
        uint size = fd(it + 11);
        uint first = fd(fd(it + 2) + own);
        int2 across = int2(low(size), high(size));
        return (moved ? shifted_at(first, across, q.xy) : soft_at(first, across, q.xy)) * q.z;
    }
    Ctx c = own_place(m, at.frame);
    if (kind == SOFT) {
        uint size = fd(it + 11);
        uint first = fd(fd(it + 2) + own);
        int2 across = int2(low(size), high(size));
        if ((flags & SINGLE) != 0) return single_at(first, across, c.pos) * cv::pf4(o);
        float4 v = (flags & SMOOTH) != 0 ? smooth_at(first, across, c.pos) : soft_at(first, across, c.pos);
        return v * cv::pf4(o);
    }
    if (kind == MADE) return made(which(flags), c, o);
    return float4(0.0);
}

