// Paints tiles by their steps (canvas_steps.slang): one threadgroup each.
// Params: as for canvas_paint, [9] the first of its tiles. CLASS: which painter
// this is. What it keeps for each texel decides how many tiles are painted at
// once, so each can do no more than its tiles need (painter.rs):
// ASIDE: how many things may be drawn aside, one in another. SHARED: how many
// shares of what lies below may be put aside at a time. FRONTS: how many fronts
// of pairs whose rest is drawn. SAMPLED: samples. FULLY: all that a step may lay,
// not only flat and lit shapes and gradients. MIXES: some of what is laid is
// blended with what lies below, where all of that is opaque in the end (EVERY: in
// any case).

// (Where the masks' texels start.)
static uint s_masks;

float masked(uint mask, uint2 pix) {
    uint v = B9[s_masks + mask * MASK + pix.y * 8 + (pix.x >> 1)];
    v = (pix.x & 1) != 0 ? v >> 16 : v & 0xffff;
    return v == 65535 ? 1.0 : float(v) / 65536.0;
}

// How much of a texel of its tile a shape covers, by what a step says of it.
float cover_at(uint cover, uint2 pix) {
    if (cover == ALL) return 1.0;
    if (cover >= LATER) cover = uint(B1[at_slots() + cover - LATER] - 2);
    return masked(cover, pix);
}

float4 color_of(uint2 v) { return float4(unpackHalf2x16ToFloat(v.x), unpackHalf2x16ToFloat(v.y)); }

// How much of what cuts a light is at `p` (texels, their centers at whole
// numbers); `e`: the second step of what it is on. Coverage is already a
// texel's average; averaged again between texels an edge would be two texels
// soft. Steepened, it is about one.
float edge_cover(uint4 e, float2 p) {
    float2 f = floor(p);
    float2 u = p - f;
    int2 at = int2(low(e.z), high(e.z));
    int2 size = int2(low(e.w), high(e.w));
    // (All that is read of one kind is on its way at once.)
    int slot[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++) {
        int2 o = ((int2(f) + int2(k & 1, k >> 1)) >> 4) - at;
        bool there = o.x >= 0 && o.y >= 0 && o.x < size.x && o.y < size.y;
        slot[k] = there ? B1[at_slots() + e.y + uint(o.y * size.x + o.x)] : -3;
    }
    float c = 0.0;
    [ForceUnroll]
    for (int k = 0; k < 4; k++) {
        uint2 q = uint2(int2(f) + int2(k & 1, k >> 1)) & 15;
        float v = slot[k] > 1 ? masked(uint(slot[k] - 2), q) : (slot[k] == -2 ? 1.0 : 0.0);
        c += v * ((k & 1) != 0 ? u.x : 1.0 - u.x) * ((k >> 1) != 0 ? u.y : 1.0 - u.y);
    }
    return saturate((c - 0.5) * 1.7 + 0.5);
}

// The colour of a lit shape (`e`: its second step): its paint is its base,
// shade and lit colours. Light: [0] 1 for a point light, [1..3] the light (a
// point, or the direction toward it), texels, [3] lit width, [4] shade width,
// [5] lit strength, [6] shade strength, [7] reach (0: none), [8] the light's px
// per texel (for its reach).
float4 lit_colour(uint sides, uint paint, uint4 e, Place at) {
    uint l = e.x;
    float2 p = float2(at.pix);
    float2 d = float2(ff(l + 1), ff(l + 2));
    float lit_k = ff(l + 5);
    if (ff(l) > 0.5) {
        d -= float2(at.frame) + 0.5;
        float dist = length(d);
        d = dist > 1e-3 ? d / dist : float2(0.0);
        float reach = ff(l + 7);
        if (reach > 0.0) lit_k *= 1.0 - smoothstep(0.6, 1.0, dist * ff(l + 8) / reach);
    }
    float4 c = cv::pf4(paint);
    if ((sides & SHADE_SIDE) != 0) c = lerp(c, cv::pf4(paint + 4), ff(l + 6) * (1.0 - edge_cover(e, p - d * ff(l + 4))));
    if ((sides & LIT_SIDE) != 0) c = lerp(c, cv::pf4(paint + 8), lit_k * (1.0 - edge_cover(e, p + d * ff(l + 3))));
    return c;
}

// What a step that lays one thing shows, at a texel of its tile (`second`: where
// the rest of it is).
float4 shown(uint4 w, uint second, uint2 of, int2 pix, int2 frame) {
    uint what = w.x & 15;
    uint by = how(w.x);
    Place at;
    at.pix = pix;
    at.frame = frame;
    if (what == DRAW) {
        float k = cover_at(w.y, of);
        if (k == 0.0) return float4(0.0);
        float4 v;
        if ((w.x & PAINT) == 0) v = color_of(w.zw);
        else if ((w.x & (LIT_SIDE | SHADE_SIDE)) == 0) v = cv::pf4(w.z);
        else v = lit_colour(w.x, w.z, B8[second], at);
#ifdef FULLY
        if ((w.x & TEXTURE) != 0) v = cv::textured(v, float2(frame) + 0.5, int(w.w));
#endif
        return v * k;
    }
#ifdef FULLY
    if (what == THING) {
        if (by >= IN_ONE) {
            uint4 m = B8[second];
            float4 to = asfloat(B8[second + 1]);
            float2 q = asfloat(m.xy) + to.xy * float(of.x) + to.zw * float(of.y);
            int2 size = int2(low(m.z), high(m.z));
            float4 v = color_of(w.yz);
            if (by == IN_ONE) v *= single_at(w.w, size, q);
            else v *= smooth_at(w.w, size, q);
            return v;
        }
        if (by == AS_IT_LIES) {
            int2 q = frame - int2(low(w.z), high(w.z));
            if (any(q < 0) || any(q >= int2(low(w.w), high(w.w)))) return float4(0.0);
            return at_most(texel_of(w.y, q));
        }
        return shown_there(w.y, w.z, w.w, at);
    }
#endif
    Ctx x = own_place(w.y, frame);
    float4 v;
    if (by == 0) v = cv::g_gradient_linear(x, w.z + 1);
    else v = cv::g_gradient_radial(x, w.z + 1);
    return v * ff(w.z);
}

// How much of what lies below a matte shows: by its alpha, 1 the inverse, 2 by
// luma, 3 the inverse.
float shows_by(float4 v, uint by) {
    float k = by >= 2 ? saturate(luma(unpremul(v))) * v.a : v.a;
    return (by & 1) != 0 ? 1.0 - k : k;
}

// What shows of what lies below.
struct Below {
    // How much of its alpha. (Without MIXES of its colour, too.)
    float a;
#ifdef MIXES
    float3 rgb;
#endif
#ifdef EVERY
    // Of its alpha, in its colour.
    float3 v;
#endif
};

Below all_of(bool on) {
    Below b;
    // (What is behind other things need not be drawn.)
    b.a = on ? 1.0 : 0.0;
#ifdef MIXES
    b.rgb = float3(b.a);
#endif
#ifdef EVERY
    b.v = float3(0.0);
#endif
    return b;
}

Below part(Below b, float k) {
    b.a *= k;
#ifdef MIXES
    b.rgb *= k;
#endif
#ifdef EVERY
    b.v *= k;
#endif
    return b;
}

Below add(Below b, Below c) {
    b.a += c.a;
#ifdef MIXES
    b.rgb += c.rgb;
#endif
#ifdef EVERY
    b.v += c.v;
#endif
    return b;
}

bool none(Below b) {
    bool n = b.a == 0.0;
#ifdef MIXES
    n = n && all(b.rgb == 0.0);
#endif
#ifdef EVERY
    n = n && all(b.v == 0.0);
#endif
    return n;
}

// What was laid down so far.
struct Laid {
    float4 c;
    Below b;
};

Laid laid_none(bool on) {
    Laid l;
    l.c = float4(0.0);
    l.b = all_of(on);
    return l;
}

void lay(inout Laid l, float4 v, uint by) {
#ifdef MIXES
    float a = 1.0 - v.a;
    float k = max(a, 0.0);
    l.c.a += l.b.a * v.a;
#ifdef EVERY
    l.c.rgb += l.b.rgb * v.rgb + l.b.v * v.a;
    // (As `under` does it in canvas_state.slang.)
    if (by == 4) return;
    l.b.a *= a;
    l.b.v *= a;
    if (by == 1) {
        l.b.v -= l.b.rgb * v.rgb;
        l.b.rgb *= k + v.rgb;
        return;
    }
#else
    if (by == 1) {
        // (What it adds of its own, where what is below isn't opaque, is
        // nothing in the end.)
        l.b.a *= a;
        l.b.rgb *= k + v.rgb;
        return;
    }
    l.c.rgb += l.b.rgb * v.rgb;
    if (by == 4) return;
    l.b.a *= a;
#endif
    if (by == 0) l.b.rgb *= k;
    if (by == 2) l.b.rgb *= max(1.0 - v.rgb, 0.0);
#else
    // (What is below counts less than nothing under something more than opaque,
    // for the alpha alone.)
    if (l.b.a < 0.0) v.a = min(v.a, 1.0);
    l.c += float4(float3(max(l.b.a, 0.0)), l.b.a) * v;
    if (by == 0) l.b.a *= 1.0 - v.a;
#endif
}

#if ASIDE > 0
// What was laid before what is drawn aside now, per texel, the outermost first.
// It lies in the group's shared memory: in registers it would make for fewer
// tiles at a time. Where all of it is kept its numbers are halves, as those of
// pictures are, so that three of them fit any card's shared memory.
#ifdef MIXES
struct Kept {
    uint2 c;
    uint2 b;
#ifdef EVERY
    uint2 v;
#endif
};
#else
struct Kept {
    float4 c;
    float a;
};
#endif
groupshared Kept g_kept[TILE * TILE * ASIDE];

#ifdef MIXES
// The nearest halves. (Rounded here to numbers a half holds: some drivers cut
// off what doesn't fit, which adds up.)
uint2 halves(float4 v) {
    v = asfloat((asuint(min(v, 65504.0)) + 0x1000u) & 0xffffe000u);
    return uint2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}
#endif

Kept packed(Laid l) {
    Kept k;
#ifdef MIXES
    k.c = halves(l.c);
    k.b = halves(float4(l.b.rgb, l.b.a));
#ifdef EVERY
    k.v = halves(float4(l.b.v, 0.0));
#endif
#else
    k.c = l.c;
    k.a = l.b.a;
#endif
    return k;
}

Laid unpacked(Kept k) {
    Laid l;
#ifdef MIXES
    l.c = color_of(k.c);
    float4 b = color_of(k.b);
    l.b.rgb = b.rgb;
    l.b.a = b.a;
#ifdef EVERY
    l.b.v = color_of(k.v).rgb;
#endif
#else
    l.c = k.c;
    l.b.a = k.a;
#endif
    return l;
}
#endif

[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint li: SV_GroupIndex) {
    uint tile = uint(B1[at_painted() + CLASS * n_tiles() + uint(P[9]) + gid.x]);
    int2 pix = int2(int(tile % tiles_w()), int(tile / tiles_w()));
    if (late(uint(pix.y))) return;
    pix = pix * TILE + int2(ltid.xy) + int2(0, int(P[6]));
    int2 frame = pix + origin();
    s_masks = at_masks();
    Laid now = laid_none(true);
#if ASIDE > 0
    // How many of its `g_kept` there are.
    uint pushed = 0;
#endif
#if SHARED > 0
    // Shares of what lies below that the scopes it is in put aside, the
    // innermost first.
    Below aside[SHARED];
    for (uint k = 0; k < SHARED; k++) aside[k] = all_of(false);
#endif
#if SHARED > 1
    uint opened = 0;
#endif
#ifdef SAMPLED
    // How much of what lies below showed before, and after the samples that are
    // done; where this one's steps end (0: there are none), and what was aside
    // before it.
    Below whole = now.b;
    Below after = all_of(false);
    uint end = 0;
    uint before = 0;
#endif
#if FRONTS > 0
    // The front of a pair whose rest is being drawn, one in another.
    float4 front[FRONTS];
    for (uint k = 0; k < FRONTS; k++) front[k] = float4(0.0);
#endif
    uint i = B8[tile].x;
    for (;;) {
        uint4 w = B8[i];
        uint what = w.x & 15;
        // (Most steps lay one thing.)
        while (what == JUMP) {
            i = w.y;
            w = B8[i];
            what = w.x & 15;
        }
        if (what == STOP) break;
        uint second = i + 1;
        i += places(w.x);
        // What it shows, or what was drawn aside came to.
        float4 v = float4(0.0);
        if (what <= THING) {
            // (What takes this one finds that nothing shows, too.)
            if (now.b.a == 0.0 && none(now.b)) continue;
            v = shown(w, second, uint2(ltid.xy), pix, frame);
        } else {
#if SHARED > 0
            if (what == CLIP) {
                uint by = how(w.x);
                float k;
                if (by < 4) {
                    k = shows_by(color_of(w.zw) * cover_at(w.y, uint2(ltid.xy)) * share_of(w.x), by);
                } else {
                    k = by == 4 ? asfloat(w.z) : (by == 5 ? 0.0 : 1.0);
                }
#if SHARED > 1
                if ((w.x & OPEN) != 0) {
                    for (uint k = SHARED - 1; k > 0; k--) aside[k] = aside[k - 1];
                    aside[0] = all_of(false);
                    opened += 1;
                }
#endif
                aside[0] = add(aside[0], part(now.b, 1.0 - k));
                now.b = part(now.b, k);
                continue;
            }
            if (what == CLOSE) {
                now.b = add(now.b, aside[0]);
#if SHARED > 1
                for (uint k = 0; k + 1 < SHARED; k++) aside[k] = aside[k + 1];
                opened -= 1;
#else
                aside[0] = all_of(false);
#endif
                continue;
            }
#endif
#ifdef SAMPLED
            if (what == NEXT || what == BEGIN) {
                if (what == BEGIN) {
                    whole = now.b;
                    after = all_of(false);
#if SHARED > 1
                    before = opened << 8;
#elif SHARED > 0
                    before = none(aside[0]) ? 0 : 256;
#endif
#if ASIDE > 0
                    before |= pushed;
#endif
                } else {
                    after = add(after, now.b);
#if SHARED > 1
                    opened = before >> 8;
#endif
                }
                now.b = part(whole, asfloat(w.z));
                i = w.y;
                end = w.w;
                continue;
            }
            if (what == JOIN) {
                now.b = add(after, now.b);
#if SHARED > 1
                opened = before >> 8;
#endif
                i = w.y;
                end = 0;
                continue;
            }
#endif
#if ASIDE > 0
            if (what == PUSH) {
                g_kept[li * ASIDE + pushed] = packed(now);
                now = laid_none(!none(now.b));
                pushed += 1;
                continue;
            }
            if ((w.x & HELD_ONE) == 0) {
                // POP, or from TURN on: what was drawn aside is over.
                v = now.c;
                pushed -= 1;
                now = unpacked(g_kept[li * ASIDE + pushed]);
            }
#endif
        }
        // What becomes of it. (Some steps leave it to the next one.)
#if ASIDE > 0 || SHARED > 0 || FRONTS > 0 || defined(FULLY)
        bool done = false;
        while (what > THING || laid(w.x) == HOLD) {
            if (what <= THING) {
                v *= share_of(w.x);
                w = B8[i];
                if ((w.x & 15) == JUMP) {
                    i = w.y;
                    w = B8[i];
                }
                i += 1;
                what = w.x & 15;
            }
            uint by = how(w.x);
#if SHARED > 0
            if (what == POP) {
                // (Where nothing shows it may not have been worked out.)
                float k = none(now.b) ? 0.0 : shows_by(v, by);
#if SHARED > 1
                if ((w.x & OPEN) != 0) {
                    for (uint k = SHARED - 1; k > 0; k--) aside[k] = aside[k - 1];
                    aside[0] = all_of(false);
                    opened += 1;
                }
#endif
                aside[0] = add(aside[0], part(now.b, 1.0 - k));
                now.b = part(now.b, k);
                done = true;
                break;
            }
#endif
#if FRONTS > 0
            if (what == SIDE) {
                for (uint k = FRONTS; k > 1; k--) front[k - 1] = front[k - 2];
                front[0] = v;
                if (w.y != 0 && v.a <= 0.0) now.b = all_of(false);
                done = true;
                break;
            }
            if (what == PAIR) {
                float4 f = float4(0.0);
                if (w.z != 0) {
                    f = front[0];
                    for (uint k = 0; k + 1 < FRONTS; k++) front[k] = front[k + 1];
                }
                if (none(now.b)) {
                    done = true;
                    break;
                }
                v = joined(by, f, v, w.y);
            }
#endif
#ifdef FULLY
            if (what == TURN) {
                if (none(now.b)) {
                    done = true;
                    break;
                }
                Ctx x;
                x.pos = float2(0.0);
                x.px = 1.0;
                if (by == 7) x = own_place(w.z, frame);
                v = changed(by, v, x, w.y);
            }
#endif
            if (laid(w.x) != HOLD) break;
            what = THING;
        }
        if (done) continue;
#endif
        lay(now, v * share_of(w.x), laid(w.x));
        // Nothing below shows: that was all, of this sample or at all.
        if (now.b.a != 0.0 || !none(now.b)) continue;
        bool rest = true;
#if SHARED > 0
        for (uint k = 0; k < SHARED; k++) rest = rest && none(aside[k]);
#endif
#ifdef SAMPLED
        if (end != 0) {
#if SHARED > 1
            rest = rest || opened == before >> 8;
#elif SHARED > 0
            rest = rest || before >= 256;
#endif
#if ASIDE > 0
            rest = rest && pushed == (before & 255);
#endif
            if (rest) i = end;
            continue;
        }
#endif
#if ASIDE > 0
        rest = rest && pushed == 0;
#endif
        if (rest) break;
    }
    uint width, height;
    OUT.GetDimensions(width, height);
    if (uint(pix.x) < width && uint(pix.y) < height) OUT.Store(uint2(pix), now.c);
}
