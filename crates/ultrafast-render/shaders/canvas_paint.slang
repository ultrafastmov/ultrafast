// Paints a tile without steps, one threadgroup each: every texel goes through
// the tile's items itself. For tiles that are left by the painters that go by
// steps (LEFT; canvas_steps.slang): those with more things in one another than
// they keep track of, and those there was no more room for.
// Params: [4] first sample, [5] samples, [6] the first row of texels, [9] the
// first of its tiles, [16..] where each input texture sits (frame px) and its
// texel size, three each.
//
// Every part of it is there once, in one loop. (A GPU's compiler puts a
// function in wherever it is called. With what an item shows and what becomes
// of a scope in a loop for what moves, one for what doesn't and at the end of
// each, it took six seconds, on the first run of every film.)

// ------------------------------------------------------------------- light

// Coverage between texels (p: texel centers at whole numbers). Coverage is
// already a texel's average; averaged again between texels an edge would be
// two texels soft. Steepened, it is about one.
float edge_cover(uint it, uint first, bool even_odd, float2 p) {
    float2 f = floor(p);
    float2 u = p - f;
    float c = 0.0;
    [loop]
    for (int k = 0; k < 4; k++) {
        int2 q = int2(f) + int2(k & 1, k >> 1);
        int e = entry_at(it, first, q >> 4);
        float v = e < 0 ? 0.0 : covered(uint(e), uint2(q & 15), even_odd);
        c += v * ((k & 1) != 0 ? u.x : 1.0 - u.x) * ((k >> 1) != 0 ? u.y : 1.0 - u.y);
    }
    return saturate((c - 0.5) * 1.7 + 0.5);
}

// The colour of a lit shape at its stop `k`, at sample `s`: its paint is its
// base, shade and lit colours.
// Light: [0] 1 for a point light, [1..3] the light (a point, or the direction
// toward it), texels, [3] lit width, [4] shade width, [5] lit strength, [6]
// shade strength, [7] reach (0: none), [8] the light's px per texel (for its
// reach).
float4 lit_colour(uint it, uint k, uint s, uint paint, Place at) {
    uint l = fd(it + 7) + k * fd(it + 8);
    uint edge = item(fd(it + 11));
    uint how = fd(edge + 3);
    uint first = entry_of(edge, set_at(how, s));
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
    // Its shaded side, then its lit one.
    [loop]
    for (uint side = 0; side < 2; side++) {
        float wide = ff(l + 4 - side);
        float most = side == 0 ? ff(l + 6) : lit_k;
        if (wide <= 0.0 || most <= 0.0) continue;
        float v = edge_cover(edge, first, (how & EVEN_ODD) != 0, float2(at.pix) + d * (side == 0 ? -wide : wide));
        c = lerp(c, cv::pf4(paint + 4 + side * 4), most * (1.0 - v));
    }
    return c;
}

// -------------------------------------------------------------------- items

// What item `it` shows here at sample `s`.
float4 shown(uint it, uint flags, uint s, Place at) {
    uint k = stop_at(flags, sample0() + s);
    if ((flags & KIND) != SHAPE) return shown_there(it, flags, k, at);
    uint o = fd(it + 5) + k * fd(it + 6);
    int e = entry_at(it, entry_of(it, set_at(flags, s)), at.pix >> 4);
    if (e < 0) return float4(0.0);
    float c = covered(uint(e), uint2(at.pix & 15), (flags & EVEN_ODD) != 0);
    if (c <= 0.0) return float4(0.0);
    float4 v = (flags & LIT) != 0 ? lit_colour(it, k, s, o, at) : cv::pf4(o);
    if ((flags & TEXTURED) != 0) {
        v = cv::textured(v, float2(at.frame) + 0.5, int(fd(it + 9) + k * fd(it + 10)));
    }
    return v * c;
}

// ------------------------------------------------------------------ scopes

struct Pixel {
    // What was laid down so far in each of the scopes it is in, the front of
    // those that are pairs, and which scopes these are.
    State at[SCOPED];
    float4 front[SCOPED];
    uint path[SCOPED];
    uint depth;
    uint scope;
};

// Out of the scopes deeper than `to`: what each came to is laid down in the one
// it is in.
void leave(inout Pixel p, uint s, uint to, Place at) {
    while (p.depth > to) {
        uint d = p.depth;
        uint o = scope_at(p.path[d]);
        uint kind = fd(o) & 127;
        float4 v = value(p.at[d]);
        p.depth = d - 1;
        if (kind == FRONT) {
            p.front[d - 1] = v;
            if (v.a <= 0.0 && (fd(scope_at(p.path[d - 1])) & WANTS) != 0) p.at[d - 1] = closed(p.at[d - 1]);
            continue;
        }
        if (kind == MATTE) {
            uint mode = fd(o) >> 8;
            float k = mode >= 2 ? saturate(luma(unpremul(v))) * v.a : v.a;
            if ((mode & 1) != 0) k = 1.0 - k;
            p.at[d - 1] = only(p.at[d - 1], k);
            continue;
        }
        // (What is hidden is not worked out.)
        if (shut(p.at[d - 1])) continue;
        uint k = stop_at(fd(o + 7), sample0() + s);
        uint a = fd(o + 3) + k * fd(o + 4);
        uint how = 0;
        if (kind == FADE) {
            v *= ff(a);
        } else if (kind == BLEND) {
            v *= ff(a);
            how = fd(o) >> 8;
        } else if (kind == CHANGE) {
            uint f = fd(o) >> 8;
            Ctx c;
            c.pos = float2(0.0);
            c.px = 1.0;
            if (f == 7) c = own_place(fd(o + 5) + k * fd(o + 6), at.frame);
            v = changed(f, v, c, a);
        } else {
            v = joined(fd(o) >> 8, p.front[d], v, a);
        }
        p.at[d - 1] = under(p.at[d - 1], v, how);
    }
}

// Into scope `to`, for what is in scope `next` in it (0: in none).
void go(inout Pixel p, uint s, uint to, uint next, Place at) {
    if (p.scope == to) return;
    // The innermost scope both are in.
    uint a = to;
    uint d = fd(scope_at(a) + 2);
    while (d > p.depth || p.path[d] != a) {
        a = fd(scope_at(a) + 1);
        d = fd(scope_at(a) + 2);
    }
    leave(p, s, d, at);
    bool lets = !shut(p.at[d]);
    uint x = to;
    uint deep = fd(scope_at(to) + 2);
    uint inner = next == 0 ? 0 : fd(scope_at(next)) & 127;
    // (Each deeper place is set as it is gone into: they are kept in memory,
    // which is slow to fill for every texel.)
    for (uint k = deep; k > d; k--) {
        uint kind = fd(scope_at(x)) & 255;
        // (In what is hidden, all is; so is what wants a front that has
        // nothing here: fronts and mattes come first.)
        bool shows = lets && ((kind & WANTS) == 0 || inner == FRONT || inner == MATTE);
        p.path[k] = x;
        p.at[k] = nothing();
        if (!shows) p.at[k] = closed(p.at[k]);
        p.front[k] = float4(0.0);
        inner = kind & 127;
        x = fd(scope_at(x) + 1);
    }
    // (And all that is in it.)
    for (uint k = d + 1; k <= deep; k++) {
        if (!lets) p.at[k] = closed(p.at[k]);
        if (shut(p.at[k])) lets = false;
    }
    p.depth = deep;
    p.scope = to;
}

// The scope in `top` that item `it` is in (0: in none).
uint inside(uint top, uint it) {
    uint next = 0;
    for (uint x = fd(it + 4); x != top && x != 0; x = fd(scope_at(x) + 1)) next = x;
    return next;
}

// What is next: an item is laid; what moves begins, a scope is gone into for it,
// one of its samples is over; all is.
static const uint LAYS_ONE = 0;
static const uint BEGINS = 1;
static const uint GOES_IN = 2;
static const uint ENDS = 3;
static const uint FINISHED = 4;

[shader("compute")]
[numthreads(16, 16, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint li: SV_GroupIndex) {
#ifdef LEFT
    uint tile = uint(B1[at_painted() + REST * n_tiles() + uint(P[9]) + gid.x]);
    gid.xy = uint2(tile % tiles_w(), tile / tiles_w());
#endif
    Place at;
    at.pix = int2(gid.xy) * TILE + int2(ltid.xy) + int2(0, int(P[6]));
    at.frame = at.pix + origin();
    uint marks = (gid.y * tiles_w() + gid.x) * n_words();
    gather(marks, 1, li);
    // From the top down. What moves is drawn for every sample, and averaged
    // where it lies; what holds still above and below it once.
    uint first = g_first[0];
    uint last = g_last[0];
    uint top = moving_scope();
    uint deep = fd(scope_at(top) + 2);
    Pixel p;
    p.depth = 0;
    p.scope = 0;
    p.at[0] = nothing();
    p.path[0] = 0;
    // The next item, plus one, and below which one it is looked for.
    uint i = 0;
    uint under_it = n_items();
    bool look = true;
    // While the samples are drawn: the topmost item (0: they aren't), what lay
    // above them, what those that are done add up to, and the scope the next one
    // begins in.
    uint from = 0;
    State above;
    State total;
    uint enter = 0;
    uint s = 0;
    for (;;) {
        if (look) i = below(marks, 0, under_it);
        look = false;
        uint what = LAYS_ONE;
        uint to = 0;
        uint next = 0;
        uint it = 0;
        uint flags = 0;
        if (from != 0 && enter != 0) {
            what = GOES_IN;
            to = enter;
            enter = 0;
        } else if (from != 0 && (i <= first || shut(p.at[deep]))) {
            what = ENDS;
            to = top;
        } else if (from == 0 && (i == 0 || shut(p.at[0]))) {
            what = FINISHED;
        } else {
            it = item(i - 1);
            flags = fd(it + 3);
            to = fd(it + 4);
            if (from == 0 && i > first && i <= last) {
                what = BEGINS;
                to = top;
                next = inside(top, it);
            } else {
                look = true;
                under_it = i - 1;
                if (only_in(flags) != 0 && only_in(flags) - 1 != stop_at(flags, sample0() + s)) continue;
            }
        }
        go(p, s, to, next, at);
        if (what == FINISHED) break;
        if (what == LAYS_ONE) {
            uint d = p.depth;
            if (!shut(p.at[d])) p.at[d] = under(p.at[d], shown(it, flags, s, at), 0);
            continue;
        }
        if (what == GOES_IN) continue;
        if (what == BEGINS) {
            if (shut(p.at[deep])) {
                // (Nothing of it shows.)
                look = true;
                under_it = first;
                continue;
            }
            from = i;
            above = p.at[deep];
        } else {
            total = s == 0 ? p.at[deep] : add(total, p.at[deep]);
            s += 1;
            if (s == samples()) {
                p.at[deep] = under(above, part(total, 1.0 / float(s)));
                from = 0;
                s = 0;
                look = true;
                under_it = first;
                continue;
            }
        }
        // The next sample. (A front or a matte that has nothing in it still is
        // one.)
        p.at[deep] = nothing();
        i = from;
        next = inside(top, item(from - 1));
        uint kind = next == 0 ? FADE : fd(scope_at(next)) & 127;
        if (kind == FRONT || kind == MATTE) enter = next;
    }
    uint w, h;
    OUT.GetDimensions(w, h);
    if (uint(at.pix.x) < w && uint(at.pix.y) < h) OUT.Store(uint2(at.pix), value(p.at[0]));
}
