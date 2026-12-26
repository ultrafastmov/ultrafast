// Works out the steps each tile is painted in (canvas_steps.slang). A thread
// for each sample of what moves in a tile, and one, the tile's first, for what
// holds still above and below that; a threadgroup has [9] tiles next to each
// other, as many as it has threads for.
//
// Going through a tile's items from the top down: what does not reach into it
// is left out, and so is all below something opaque that fills it. A scope
// that only fades is no step of its own: what lies below shows less while it
// lasts. A matte that is one shape is a step, one that is more is drawn aside.
// A scope with one thing in it isn't drawn aside either: that is laid the way
// the scope is.

// Which words of each of its tiles' marks have any, a bit each. (The words
// themselves are read where they are: each thread goes through another tile's,
// and there is room here for more tiles that way.)
groupshared uint g_some[SOME];
// The items drawn for every sample in a tile: from the first, to before the
// last. (None, where there is one sample: they are all the tile's.)
groupshared uint g_first[SLOTS];
groupshared uint g_last[SLOTS];

uint somes() { return (n_words() + 31) >> 5; }   // of a tile

// Looks through the marks of `n` tiles next to each other; the first one's are
// at `marks`.
void gather(uint marks, uint n, uint li) {
    uint words = n_words();
    if (li < SLOTS) {
        g_first[li] = 0xffffffffu;
        g_last[li] = 0;
    }
    for (uint k = li; k < SOME; k += GROUP) g_some[k] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = li; w < words * n; w += GROUP) {
        uint t = w / words;
        uint at = w - t * words;
        uint v = B4[marks + w];
        if (v == 0) continue;
        uint k = t * somes() + (at >> 5);
        if (k < SOME) InterlockedOr(g_some[k], 1u << (at & 31));
        while (v != 0 && samples() > 1) {
            uint i = at * 32 + uint(firstbitlow(v));
            v &= v - 1;
            uint it = item(i);
            if ((fd(it + 3) & HELD) == 0) {
                InterlockedMin(g_first[t], fd(it + 13));
                InterlockedMax(g_last[t], fd(it + 14));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// The topmost item marked in tile `t` of these (its marks are at `marks`)
// below number `i`, plus one (0: none).
uint below(uint marks, uint t, uint i) {
    if (i == 0) return 0;
    uint w = (i - 1) >> 5;
    uint v = B4[marks + w] & (0xffffffffu >> (31 - ((i - 1) & 31)));
    if (somes() > SOME) {
        // (There is no room to say it of all of them.)
        while (v == 0) {
            if (w == 0) return 0;
            w -= 1;
            v = B4[marks + w];
        }
    }
    if (v == 0) {
        uint z = t * somes();
        uint a = w >> 5;
        uint m = g_some[z + a] & ((1u << (w & 31)) - 1);
        while (m == 0) {
            if (a == 0) return 0;
            a -= 1;
            m = g_some[z + a];
        }
        w = a * 32 + uint(firstbithigh(m));
        v = B4[marks + w];
    }
    return w * 32 + uint(firstbithigh(v)) + 1;
}

static const uint LEVELS = DEEP + 1;
static const uint LANES = GROUP;
static const uint MANY = 100;
static const uint UNKNOWN = 0xffffffffu;

// The scopes a thread is in, by how deep they are: which, and (from 16 on) what
// is known of it. (Its own: shared, they take twice as long on some cards.)
static uint s_scopes[LEVELS];
static const uint VOID = 1 << 16;     // nothing in it shows
static const uint SHUT = 2 << 16;     // nothing more does: it is behind what was drawn
static const uint OPENED = 4 << 16;   // a CLIP put a share of what is below it aside
static const uint PUSHED = 8 << 16;   // it is drawn aside
static const uint FADED = 16 << 16;   // that CLIP is how much of it shows
static const uint FRONTED = 32 << 16; // it has the front it is a pair with
static const uint FILLED = 64 << 16;  // and that has an alpha of 1 in all of the tile

// And, for each scope whose first step it wrote, the innermost last: where that
// is (times two, and one when nothing was laid before it in the one it is in),
// and the sum before it.
static uint s_starts[LEVELS];
static uint2 s_before[LEVELS];

// What moves here starts below this item (0: it does not show), in the scope
// that holds it all, so many of whose outer ones have a share aside. (Per tile,
// as what follows its samples.)
groupshared uint g_from[SLOTS];
groupshared uint g_open[SLOTS];
groupshared uint g_clips[SLOTS];
groupshared uint g_pushed[SLOTS];
groupshared uint g_fronts[SLOTS];
// Per sample: the end of its steps, what they add up to, whether they fill the
// tile, the first sample with the same steps, how many have them.
groupshared uint g_end[LANES];
groupshared uint2 g_sum[LANES];
groupshared uint g_full[LANES];
groupshared uint g_like[LANES];
groupshared uint g_count[LANES];
// What the painter needs that all of them add up to, and where they blended.
groupshared uint g_needs[SLOTS];
groupshared uint g_mixed[SLOTS];
groupshared uint g_added[SLOTS];
groupshared uint g_high[SLOTS];

struct Lane {
    uint row;      // of tiles, in the band
    int2 tile;
    uint s;        // the sample
    uint base;     // how deep the scope is its steps start in
    uint at;       // where its next step goes
    uint2 sum;     // of all it wrote, to tell whether two are the same
    uint scope;
    uint depth;
    uint ready;    // how deep the scopes are that steps were written for
    // What was laid since the scope it is in began a PUSH or a CLIP: one thing
    // so far, by the step at `last`, nothing, or MANY.
    uint since;
    uint last;
    uint cover;    // (the entry its cover is by: masks are numbered as they come)
    uint clips;    // shares kept aside now
    uint pushed;   // what is drawn aside, one in another
    uint fronts;   // fronts of pairs whose rest is still to come
    // For each of what is drawn aside, and for what isn't: whether something was
    // multiplied there with what lies below (a bit), whether its alpha may be
    // more than 1 (the same), and how many things are drawn aside in it, one in
    // another (four bits).
    uint mixed;
    uint added;
    uint high[LEVELS / 8 + 1];
    uint begun;    // how many scopes `s_starts` has
    uint needs;    // what its painter has to do
};

// Where the steps of the scope it is in start, or (1) of the one around that.
uint start(Lane l, uint n) {
    return l.begun > n ? s_starts[l.begun - 1 - n] : UNKNOWN;
}

uint2 mixed(uint2 h, uint v) {
    h.x = (h.x ^ v) * 0x9E3779B1u;
    h.y = (h.y ^ v) * 0x85EBCA77u;
    return h ^ (h >> 15);
}

// Room for a step of `n` places in one chunk. (The last place of each is for
// where it goes on.)
void room(inout Lane l, uint n) {
    if ((l.at & (CHUNK - 1)) + n < CHUNK) return;
    int taken;
    InterlockedAdd(B1[at_counts() + 1 + l.row], 1, taken);
    uint pool = at_pools() + l.row * 2;
    uint c = uint(taken) < fd(pool + 1) ? fd(pool) + uint(taken) * CHUNK : spare();
    B8[l.at] = uint4(JUMP, c, 0, 0);
    l.at = c;
}

// (`own`: what tells its [1] from another's.)
void write(inout Lane l, uint4 w, uint own) {
    B8[l.at] = w;
    l.at += 1;
    l.sum = mixed(mixed(mixed(mixed(l.sum, w.x), own), w.z), w.w);
}

void write(inout Lane l, uint4 w) { write(l, w, w.y); }

void put(inout Lane l, uint4 w) {
    room(l, 1);
    write(l, w);
    l.since = MANY;
}

// A step that lays something. (What it has in more places is written next.)
void put_one(inout Lane l, uint4 w, uint own) {
    room(l, places(w.x));
    l.last = l.at;
    l.cover = own;
    write(l, w, own);
    l.since = l.since == 0 ? 1 : MANY;
}

void put_one(inout Lane l, uint4 w) { put_one(l, w, w.y); }

uint mode(Lane l, uint d) { return s_scopes[d]; }

void know(Lane l, uint d, uint v) { s_scopes[d] |= v; }

// What lies below in the scope at depth `d` shows less.
void clip(inout Lane l, uint d, uint4 w, uint own) {
    if ((mode(l, d) & OPENED) == 0) {
        w.x |= OPEN;
        know(l, d, OPENED);
        l.clips += 1;
        l.needs |= many(l.clips, SHARES);
    }
    room(l, 1);
    write(l, w, own);
    l.since = MANY;
}

void clip(inout Lane l, uint d, uint4 w) { clip(l, d, w, w.y); }

// Nothing more shows in the scope at depth `d`: its matte has nothing here.
void hide(inout Lane l, uint d) {
    // (In the scope that holds all that moves, that is so for this sample.)
    if (d == l.base && (mode(l, d) & OPENED) != 0) clip(l, d, uint4(CLIP | ZERO, ALL, 0, 0));
    know(l, d, VOID);
}

// The next step is the first one of a scope.
void begin(inout Lane l) {
    room(l, 1);
    s_starts[l.begun] = l.at * 2 + (l.since == 0 ? 1 : 0);
    s_before[l.begun] = l.sum;
    l.begun += 1;
}

// It is over. `one`: it came to one thing, laid by the step at `last`.
void over(inout Lane l, bool one) {
    uint at = start(l, 0);
    l.since = one && at != UNKNOWN && (at & 1) != 0 ? 1 : MANY;
    if (l.begun > 0) l.begun -= 1;
}

// A step that lays what was drawn aside, or changes it: the scope that is over
// with it came to one thing.
void put_whole(inout Lane l, uint4 w) {
    room(l, 1);
    l.last = l.at;
    l.cover = w.y;
    write(l, w);
    over(l, true);
}

// As if it had never begun. (Where it did is known.)
void undo(inout Lane l) {
    l.at = start(l, 0) >> 1;
    l.sum = s_before[l.begun - 1];
}

// The step at `at` does nothing. (Others follow it.)
void nothing(uint at) {
    bool end = ((at + 1) & (CHUNK - 1)) == CHUNK - 1;
    B8[at] = end ? B8[at + 1] : uint4(JUMP, at + 1, 0, 0);
}

// The one thing in a scope that is over (whose first step is known) is laid
// `as` that is, and as much of it shows, instead.
void instead(inout Lane l, uint by, float share) {
    uint4 w = B8[l.last];
    share *= unpackHalf2x16ToFloat(w.x >> 16).x;
    w.x = (w.x & 0x1fff) | by << 13 | packHalf2x16(float2(share, 0.0)) << 16;
    uint n = places(w.x);
    // (In the first step's place, if all of it fits there and it isn't what
    // came of others.)
    uint at = start(l, 0) >> 1;
    bool alone = (w.x & 15) < TURN;
    if (alone && (at & (CHUNK - 1)) + n < CHUNK) {
        uint was = l.last;
        undo(l);
        l.last = l.at;
        for (uint k = 0; k < n; k++) {
            if (k > 0) w = B8[was + k];
            write(l, w, k > 0 ? w.y : l.cover);
        }
    } else {
        if (alone) B8[at] = uint4(JUMP, l.last, 0, 0);
        else nothing(at);
        B8[l.last] = w;
        l.sum = mixed(l.sum, w.x);
    }
}

// What it takes to keep so many things aside, or shares, or fronts.
uint many(uint n, uint what) {
    if (n > MOST[what / 4]) return TOO_MUCH;
    if (n > OTHERS[what / 4]) return DEEPER | DEEPEST;
    return n > (what == PAIRS ? 3 : 4) ? DEEPER : ((1u << n) - 1) << what;
}

// In what is drawn aside now (or isn't) there are `n` more, one in another.
void raise(inout Lane l, uint n) {
    uint at = (l.pushed & 7) * 4;
    uint k = l.pushed >> 3;
    l.high[k] = (l.high[k] & ~(15u << at)) | max(l.high[k] >> at & 15, min(n, 15)) << at;
}

uint raised(Lane l) { return l.high[l.pushed >> 3] >> (l.pushed & 7) * 4 & 15; }

// What is laid is blended with what is below it, in the way `by`.
void mix(inout Lane l, uint by) {
    l.needs |= BLENDS_IN;
    if (by == 1) l.mixed |= 1u << l.pushed;
    if (by == 4) l.added |= 1u << l.pushed;
}

// All that is multiplied with what lies below in this one has gone by: whether
// that has an alpha of 1. (What a multiplied layer shows of its own goes by how
// much of it has less, or more. Whatever else is blended is the same over
// anything.)
void blended(inout Lane l, uint known) {
    uint here = 1u << l.pushed;
    bool one = (known & (SHUT | OPENED)) == SHUT && (l.added & here) == 0;
    if ((l.mixed & here) != 0 && !one) l.needs |= BLENDS_ALL;
    l.mixed &= here - 1;
}

// What was drawn aside is over. `kept`: it still is.
void popped(inout Lane l, bool kept) {
    uint n = raised(l) + (kept ? 1 : 0);
    l.high[l.pushed >> 3] &= (1u << (l.pushed & 7) * 4) - 1;
    l.added &= (1u << l.pushed) - 1;
    l.pushed -= 1;
    raise(l, n);
}

// What was just drawn hides all below it: in its scope, and in those around
// that show all of what is in them.
void shut(inout Lane l) {
    for (uint d = l.depth; ; d--) {
        uint known = mode(l, d);
        know(l, d, SHUT);
        if (d == l.base || (known & (OPENED | PUSHED)) != 0) break;
    }
}

// Where the params of a scope are.
uint factor(Lane l, uint o) { return fd(o + 3) + stop_at(fd(o + 7), sample0() + l.s) * fd(o + 4); }
// And where its own space is.
uint space(Lane l, uint o) { return fd(o + 5) + stop_at(fd(o + 7), sample0() + l.s) * fd(o + 6); }

// Whether the pair at `o`, whose front is the thing the last step lays, is what
// that cuts out of the rest: a white shape multiplied with it.
bool cuts(Lane l, uint o) {
    if ((fd(o) >> 8) != 1 || (fd(o + 7) & BLENDED) != 0 || uint(ff(factor(l, o)) + 0.5) != 6) return false;
    // (Where its first step is has to be known, and that nothing else is there
    // so far.)
    if (start(l, 1) == UNKNOWN || (start(l, 0) & 1) == 0) return false;
    uint4 w = B8[l.last];
    uint other = LIT_SIDE | SHADE_SIDE | TEXTURE | PAINT;
    return (w.x & 15) == DRAW && (w.x & other) == 0 && w.z == 0x3c003c00 && w.w == 0x3c003c00;
}

// Whether function `by`, with its params at `f`, leaves an alpha of 1 as it is.
bool keeps(uint by, uint f) {
    if (by == 7) return false;
    if (by != 2) return true;
    // (Its fourth row: what alpha is made of.)
    return ff(f + 15) == 0.0 && ff(f + 16) == 0.0 && ff(f + 17) == 0.0 && ff(f + 18) == 1.0 && ff(f + 19) == 0.0;
}

// Whether a pair has an alpha of 1 in all of the tile, by which of the two do:
// its front, the rest.
bool filled(uint by, uint f, bool front, bool rest) {
    if (front && rest) {
        uint how = uint(ff(f) + 0.5);
        if (by == 0) return how == 0;
        if (by == 1) return how != 1 && how != 3 && how != 4;
        return true;
    }
    if (by == 1) {
        uint how = uint(ff(f) + 0.5);
        return rest ? how == 2 || how == 5 : front && how == 5;
    }
    if (by == 2) return rest || (front && ff(f + 1) == 1.0);
    if (by == 3) return rest || (front && ff(f) == 1.0);
    return false;
}

// Out of all scopes deeper than `to`. `last`: nothing is laid below them.
void leave(inout Lane l, uint to, bool last) {
    while (l.depth > to) {
        uint d = l.depth;
        uint known = mode(l, d);
        uint kind = fd(scope_at(known & 0xffff));
        // (Whether any step was written for it.)
        bool there = l.ready >= d;
        l.depth = d - 1;
        l.ready = min(l.ready, d - 1);
        uint by = kind >> 8;
        uint what = kind & 127;
        // It is one thing, and where its steps start is known.
        bool one = l.since == 1 && start(l, 0) != UNKNOWN;
        if ((known & OPENED) != 0) {
            l.clips -= 1;
            if ((known & FADED) != 0) {
                if (one) instead(l, 0, ff(factor(l, scope_at(known & 0xffff))));
                else put(l, uint4(CLOSE, 0, 0, 0));
                over(l, one);
            } else {
                put(l, uint4(CLOSE, 0, 0, 0));
            }
        }
        if ((known & PUSHED) != 0) blended(l, known);
        if (what == FRONT) {
            uint o = scope_at(mode(l, d - 1) & 0xffff);
            bool wants = (fd(o) & WANTS) != 0;
            if (there && one && cuts(l, o)) {
                // A white shape that the rest is multiplied with cuts it out:
                // no pair is needed for that.
                uint4 w = B8[l.last];
                uint cover = l.cover;
                undo(l);
                over(l, false);
                l.pushed -= 1;
                undo(l);
                over(l, true);
                l.pushed -= 1;
                l.since = l.since == 1 ? 0 : MANY;
                s_scopes[d - 1] &= ~PUSHED;
                if (w.y != ALL || (w.x & ~0xffffu) != OVER) {
                    clip(l, d - 1, uint4((w.x & 0xffffu << 16) | CLIP, w.yzw), cover);
                }
            } else if (there) {
                uint x = SIDE;
                if (one) {
                    instead(l, HOLD, 1.0);
                    x |= HELD_ONE;
                }
                put(l, uint4(x, wants ? 1 : 0, 0, 0));
                over(l, false);
                // (Where that is, in the step the pair begins with. What
                // follows is the rest.)
                if (start(l, 0) != UNKNOWN) B8[start(l, 0) >> 1].y = l.at - 1;
                l.since = 0;
                if ((known & (SHUT | OPENED)) == SHUT) know(l, d - 1, FILLED);
                bool more = (l.added >> l.pushed & 1) != 0;
                popped(l, !one);
                if (more) l.added |= 1u << l.pushed;
                l.fronts += 1;
                l.needs |= many(l.fronts, PAIRS);
                know(l, d - 1, FRONTED);
            } else if (wants) {
                know(l, d - 1, VOID);
            }
        } else if (what != MATTE && (known & PUSHED) != 0) {
            uint o = scope_at(known & 0xffff);
            uint f = factor(l, o);
            // Whether what filled the tile, in it, still does. (Most functions
            // leave alpha as it is.)
            bool fills = (known & (SHUT | OPENED)) == SHUT;
            bool kept = true;
            if (what == CHANGE) {
                uint x = TURN | by << 8 | OVER;
                if (one) {
                    // (It needn't be drawn aside.)
                    instead(l, HOLD, 1.0);
                    x |= HELD_ONE;
                    kept = false;
                }
                put_whole(l, uint4(x, f, space(l, o), 0));
                fills = fills && keeps(by, f);
                l.needs |= THINGS;
            } else if (what == BOTH) {
                bool fronted = (known & FRONTED) != 0;
                uint x = PAIR | by << 8 | OVER;
                if (one) {
                    // (The rest is one thing: it needn't be drawn aside. What
                    // is below shows on where the front is nothing.)
                    uint at = start(l, 0) >> 1;
                    if (fronted) B8[B8[at].y].y = 0;
                    nothing(at);
                    B8[l.last].x = (B8[l.last].x & ~(7u << 13)) | HOLD << 13;
                    l.sum = mixed(l.sum, x);
                    x |= HELD_ONE;
                    kept = false;
                }
                put_whole(l, uint4(x, f, fronted ? 1 : 0, 0));
                if (fronted) l.fronts -= 1;
                fills = filled(by, f, (known & FILLED) != 0, fills);
                l.needs |= many(1, PAIRS);
            } else {
                // (Over nothing they all come to the same.)
                by = what == BLEND && !last ? by : 0;
                fills = fills && by == 0 && ff(f) == 1.0;
                if (one) {
                    instead(l, by, ff(f));
                    over(l, true);
                    kept = false;
                } else if ((fills || (last && ff(f) == 1.0)) && start(l, 0) != UNKNOWN) {
                    // It hides all below it, if anything is: that need not be
                    // kept from it.
                    nothing(start(l, 0) >> 1);
                    over(l, false);
                    kept = false;
                } else {
                    put_whole(l, uint4(LAY | by << 13 | packHalf2x16(float2(ff(f), 0.0)) << 16, 0, 0, 0));
                }
            }
            bool more = (l.added >> l.pushed & 1) != 0;
            popped(l, kept);
            if (what == BLEND && by != 0) mix(l, by);
            if (fills) shut(l);
            if (fills && more) l.added |= 1u << l.pushed;
        }
        if (what != MATTE) continue;
        if (!there) {
            if ((by & 1) == 0) hide(l, d - 1);
            continue;
        }
        uint4 w = one ? B8[l.last] : uint4(0);
        bool kept = false;
        if ((known & SHUT) != 0 && by < 2 && start(l, 0) != UNKNOWN) {
            // It is all of the tile.
            undo(l);
            if (by == 1) hide(l, d - 1);
            over(l, false);
        } else if (one && (w.x & 15) == DRAW && (w.x & PAINT) == 0) {
            uint cover = l.cover;
            undo(l);
            over(l, false);
            clip(l, d - 1, uint4((w.x & 0xffffu << 16) | CLIP | by << 8, w.yzw), cover);
        } else {
            uint x = POP | by << 8;
            if (one) {
                instead(l, HOLD, 1.0);
                x |= HELD_ONE;
            } else {
                kept = true;
            }
            over(l, false);
            clip(l, d - 1, uint4(x, 0, 0, 0));
        }
        popped(l, kept);
    }
}

// Into scope `to`, for what is in scope `next` in it (0: in none): whether
// anything in there shows.
bool go(inout Lane l, uint to, uint next) {
    if (l.scope != to) {
        // The innermost scope both are in.
        uint a = to;
        uint d = fd(scope_at(a) + 2);
        while (d > l.depth || (mode(l, d) & 0xffff) != a) {
            a = fd(scope_at(a) + 1);
            d = fd(scope_at(a) + 2);
        }
        leave(l, d, false);
        uint deep = fd(scope_at(to) + 2);
        uint x = to;
        uint inner = next == 0 ? FADE : fd(scope_at(next)) & 127;
        for (uint k = deep; k > d; k--) {
            uint o = scope_at(x);
            uint kind = fd(o);
            // (What wants a front or a matte that has nothing here is nothing:
            // they come first.)
            bool none = (kind & WANTS) != 0 && inner != FRONT && inner != MATTE;
            inner = kind & 127;
            if ((inner == FADE || inner == BLEND) && ff(factor(l, o)) == 0.0) none = true;
            s_scopes[k] = x | (none ? VOID : 0);
            x = fd(o + 1);
        }
        // (And all that is in it.)
        for (uint k = d + 1; k <= deep; k++) {
            if ((mode(l, k - 1) & (VOID | SHUT)) != 0) know(l, k, VOID);
        }
        l.depth = deep;
        l.scope = to;
    }
    return (mode(l, l.depth) & (VOID | SHUT)) == 0;
}

// How many items there are before the outermost scope it is in in which nothing
// more shows, if there is one.
uint before(Lane l) {
    uint d = l.depth;
    if ((mode(l, d) & (VOID | SHUT)) == 0) return UNKNOWN;
    while (d > l.base && (mode(l, d - 1) & (VOID | SHUT)) != 0) d--;
    return fd(scope_at(mode(l, d) & 0xffff) + 8);
}

// Writes the steps the scopes it is in start with.
void ready(inout Lane l) {
    while (l.ready < l.depth) {
        uint d = l.ready + 1;
        l.ready = d;
        uint o = scope_at(mode(l, d) & 0xffff);
        uint kind = fd(o);
        uint what = kind & 127;
        bool plain = what == FADE || (what == BLEND && (kind >> 8) == 0);
        if (plain && (fd(o + 7) & BLENDED) == 0) {
            float f = ff(factor(l, o));
            if (f == 1.0) continue;
            begin(l);
            clip(l, d, uint4(CLIP | NUMBER, ALL, asuint(f), 0));
            know(l, d, FADED);
            l.since = 0;
            continue;
        }
        begin(l);
        l.pushed += 1;
        know(l, d, PUSHED);
        put(l, uint4(PUSH, 0, 0, 0));
        l.since = 0;
    }
}

// The cover of an entry: the number of its mask, where that is known by now.
uint want(uint entry, bool even_odd) {
    uint slot = at_slots() + entry;
    int number = B1[slot];
    if (number == 0) {
        // (Only where nothing is: another thread may have put its number there
        // by now.)
        InterlockedCompareExchange(B1[slot], 0, 1, number);
        if (number == 0) {
            int n;
            InterlockedAdd(B1[at_counts()], 1, n);
            if (uint(n) < room_masks()) {
                B9[uint(n)] = entry | (even_odd ? 1u << 31 : 0);
                B1[slot] = n + 2;
                number = n + 2;
                // (A threadgroup works out two.)
                if ((n & 1) == 0 && uint(n) < MASKERS * 2) InterlockedAdd(B1[at_groups() + PAINTERS * n_runs() * 3], 1);
            }
        }
    }
    return number > 1 ? uint(number - 2) : LATER | entry;
}

// How far along x a direction goes, at least and at most, toward the places
// from `x.x` to `x.y` (across) and `y.x` to `y.y` (down): the more, the less
// far off the other way.
float2 along(float2 x, float2 y) {
    float2 off = float2(y.x <= 0.0 && y.y >= 0.0 ? 0.0 : min(abs(y.x), abs(y.y)), max(abs(y.x), abs(y.y)));
    float2 least = float2(x.x, x.x > 0.0 ? off.y : off.x);
    float2 most = float2(x.y, x.y > 0.0 ? off.x : off.y);
    return float2(least.x / max(length(least), 1e-6) - 1e-4, most.x / max(length(most), 1e-6) + 1e-4);
}

// Which tiles the light at `a` looks at from this one, `way` texels along its
// direction: the first and the last (x, y).
int4 looked(Lane l, uint a, float way) {
    int2 pix = l.tile * TILE;
    float2 d = float2(ff(a + 1), ff(a + 2));
    float2 lo = d;
    float2 hi = d;
    if (ff(a) > 0.5) {
        // Toward a point: every way when that is in this tile.
        float2 p = d - (float2(pix + origin()) + 0.5);
        float2 q = p - float(TILE - 1);
        lo = float2(-1.0);
        hi = float2(1.0);
        if (any(q > 0.5) || any(p < -0.5)) {
            float2 x = along(float2(q.x, p.x), float2(q.y, p.y));
            float2 y = along(float2(q.y, p.y), float2(q.x, p.x));
            lo = float2(x.x, y.x);
            hi = float2(x.y, y.y);
        }
    }
    float2 from = float2(pix) + min(lo * way, hi * way) - 0.01;
    float2 to = float2(pix + TILE - 1) + max(lo * way, hi * way) + 0.01;
    // (A place is between four texels.)
    return int4(int2(floor(from)) >> 4, (int2(floor(to)) + 1) >> 4);
}

// Whether all of these tiles are inside a shape.
bool inside(uint edge, uint first, bool even_odd, int4 r) {
    for (int y = r.y; y <= r.w; y++) {
        for (int x = r.x; x <= r.z; x++) {
            int e = entry_at(edge, first, int2(x, y));
            if (e < 0 || B1[uint(e) * 2] != 0 || !within(B1[uint(e) * 2 + 1], even_odd)) return false;
        }
    }
    return true;
}

// The slots of those that there are say how much of them it covers.
void want_all(uint edge, uint first, bool even_odd, int4 r) {
    int2 o = int2(low(fd(edge)), high(fd(edge)));
    int2 n = int2(low(fd(edge + 1)), high(fd(edge + 1)));
    r = int4(max(r.xy, o), min(r.zw, o + n - 1));
    for (int y = r.y; y <= r.w; y++) {
        for (int x = r.x; x <= r.z; x++) {
            uint e = uint(entry_at(edge, first, int2(x, y)));
            if (B1[e * 2] != 0) want(e, even_odd);
            else B1[at_slots() + e] = within(B1[e * 2 + 1], even_odd) ? -2 : -3;
        }
    }
}

// Whether picture `b` has an alpha of 1 in all of a tile that starts at its texel
// `from`.
bool opaque(uint b, int2 from, int2 size) {
    if (any(from < 0) || any(from + TILE > size)) return false;
    // (The corners first: most that isn't shows it there.)
    for (int k = -4; k < TILE * TILE; k++) {
        int2 p = k < 0 ? int2(-k & 1, -k >> 1 & 1) * (TILE - 1) : int2(k % TILE, k / TILE);
        if (!(texel_of(b, from + p).a >= 1.0)) return false;
    }
    return true;
}

// Item `i`, below all it went through before.
void lay(inout Lane l, uint i) {
    uint it = item(i);
    uint flags = fd(it + 3);
    uint only = only_in(flags);
    uint k = stop_at(flags, sample0() + l.s);
    if (only != 0 && only - 1 != k) return;
    uint kind = flags & KIND;
    // (Its entry here, where it has an edge.)
    uint entry = ALL;
    bool even_odd = (flags & EVEN_ODD) != 0;
    if (kind == SHAPE) {
        uint e = uint(entry_at(it, entry_of(it, set_at(flags, l.s)), l.tile));
        if (B1[e * 2] != 0) entry = e;
        else if (!within(B1[e * 2 + 1], even_odd)) return;
    }
    // (A picture that lies as it is: where, and how large it is.)
    uint n = kind == PICTURE || kind == MOVED ? which(flags) + own_at(it, flags, k) : 0;
    int2 at = int2(0);
    int2 size = int2(0);
    bool lies = kind == PICTURE && P[16 + n * 3 + 2] == P[1];
    if (lies) {
        at = int2(round(float2(P[16 + n * 3], P[17 + n * 3]) / P[1]));
        size = int2(int(P[64 + n * 2]), int(P[65 + n * 2]));
        int2 here = l.tile * TILE + origin();
        if (any(here + TILE <= at) || any(here >= at + size)) return;
    }
    uint map = fd(it + 7) + k * fd(it + 8);
    if (kind == MOVED || kind == SHIFTED) {
        // Where the tile's texels are on it now: none of them near it?
        float far = float(TILE - 1);
        float2 from = own_place(map, l.tile * TILE + origin()).pos;
        float2 across = float2(ff(map), ff(map + 1)) * far;
        float2 down = float2(ff(map + 2), ff(map + 3)) * far;
        float2 lo = from + min(across, 0.0) + min(down, 0.0);
        float2 hi = from + max(across, 0.0) + max(down, 0.0);
        float2 first = float2(0.0);
        float2 of = float2(low(fd(it + 11)), high(fd(it + 11)));
        float texel = 1.0;
        if (kind == MOVED) {
            uint p = 16 + n * 3;
            texel = P[p + 2];
            first = float2(P[p], P[p + 1]);
            of = float2(P[64 + n * 2], P[65 + n * 2]) * texel;
        }
        if (any(hi <= first - 1.5 * texel) || any(lo >= first + of + 1.5 * texel)) return;
    }
    if (!go(l, fd(it + 4), 0)) return;
    ready(l);
    uint o = fd(it + 5) + k * fd(it + 6);
    if (kind != SHAPE && kind != FILL) {
        if (kind == MADE && which(flags) < 2) {
            put_one(l, uint4(GRADIENT | which(flags) << 8 | OVER, map, o, 0));
            if ((flags & SOLID) != 0) shut(l);
            return;
        }
        l.needs |= THINGS;
        if (kind == SOFT && (flags & (SMOOTH | SINGLE)) != 0) {
            float4 c = float4(ff(o), ff(o + 1), ff(o + 2), ff(o + 3));
            uint2 color = uint2(packHalf2x16(min(c.rg, 65504.0)), packHalf2x16(min(c.ba, 65504.0)));
            uint spot = fd(fd(it + 2));
            float2 p = own_place(map, l.tile * TILE + origin()).pos;
            put_one(l, uint4(THING | ((flags & SINGLE) != 0 ? IN_ONE : IN_COLORS) << 8 | 2 * MORE | OVER, color, spot));
            write(l, uint4(asuint(p.x), asuint(p.y), fd(it + 11), 0));
            write(l, uint4(fd(map), fd(map + 1), fd(map + 2), fd(map + 3)));
            return;
        }
        if (lies) {
            uint x = THING | AS_IT_LIES << 8 | packHalf2x16(float2(ff(o), 0.0)) << 16;
            put_one(l, uint4(x, n, (uint(at.x) & 0xffff) | uint(at.y) << 16, uint(size.x) | uint(size.y) << 16));
            if (ff(o) == 1.0 && opaque(n, l.tile * TILE + origin() - at, size)) shut(l);
            return;
        }
        put_one(l, uint4(THING | LOOKED_UP << 8 | OVER, it, flags, k));
        if (kind == MADE && (flags & SOLID) != 0) shut(l);
        return;
    }
    uint x = DRAW | OVER;
    float4 color = float4(ff(o), ff(o + 1), ff(o + 2), ff(o + 3));
    float solid = color.a;
    uint4 light = uint4(0);
    if (kind == SHAPE && (flags & LIT) != 0) {
        solid = min(solid, min(ff(o + 7), ff(o + 11)));
        uint a = fd(it + 7) + k * fd(it + 8);
        uint edge = item(fd(it + 11));
        uint by = fd(edge + 3);
        uint first = entry_of(edge, set_at(by, l.s));
        bool odd = (by & EVEN_ODD) != 0;
        // (Where no edge is near on that side, that side has no part in it.)
        float lit = ff(a + 5) > 0.0 ? ff(a + 3) : 0.0;
        float shade = ff(a + 6) > 0.0 ? ff(a + 4) : 0.0;
        for (uint k = 0; k < 2; k++) {
            float way = k == 0 ? lit : -shade;
            if (way == 0.0) continue;
            int4 r = looked(l, a, way);
            if (inside(edge, first, odd, r)) continue;
            x |= k == 0 ? LIT_SIDE : SHADE_SIDE;
            want_all(edge, first, odd, r);
        }
        light = uint4(a, first, fd(edge), fd(edge + 1));
    }
    bool lit = (x & (LIT_SIDE | SHADE_SIDE)) != 0;
    // (Its color itself, where that is all there is to it.)
    uint4 w = uint4(x, 0, packHalf2x16(min(color.rg, 65504.0)), packHalf2x16(min(color.ba, 65504.0)));
    if (kind == SHAPE && (flags & TEXTURED) != 0) {
        w = uint4(x | PAINT | TEXTURE, 0, o, fd(it + 9) + k * fd(it + 10));
        l.needs |= THINGS;
    } else if (lit) {
        w = uint4(x | PAINT, 0, o, 0);
    }
    w.y = entry == ALL ? ALL : want(entry, even_odd);
    if (lit) w.x |= MORE;
    put_one(l, w, entry);
    if (lit) write(l, light);
    if (entry == ALL && solid == 1.0) shut(l);
}

// The scope in `top` that item `it` is in (0: in none).
uint inside_of(uint top, uint it) {
    uint next = 0;
    for (uint x = fd(it + 4); x != top && x != 0; x = fd(scope_at(x) + 1)) next = x;
    return next;
}

uint list(uint tile, uint n) { return at_lists() + (tile * n_lists() + n) * CHUNK; }

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void ENTRY_POINT(uint3 gid: SV_GroupID, uint li: SV_GroupIndex) {
    // (One sample is as what holds still.)
    uint n = samples() > 1 ? samples() : 0;
    uint slots = uint(P[9]);
    // Which of its tiles this thread is for, and which of that one's it is;
    // the first one's place among all of them.
    uint t = li / (n + 1);
    uint k0 = t * (n + 1);
    uint me = li - k0;
    uint2 at_tile = uint2(gid.x * slots + t, gid.y);
    bool used = t < slots && at_tile.x < tiles_w();
    uint tile = at_tile.y * tiles_w() + at_tile.x;
    uint marks = tile * n_words();
    uint x0 = gid.x * slots;
    gather((gid.y * tiles_w() + x0) * n_words(), min(slots, tiles_w() - x0), li);
    t = min(t, SLOTS - 1);
    uint top = moving_scope();
    uint deep = fd(scope_at(top) + 2);
    Lane l;
    l.row = gid.y;
    l.tile = int2(int(at_tile.x), int(gid.y + first_row()));
    l.s = 0;
    l.base = 0;
    l.at = list(tile, 0);
    l.sum = uint2(0x811C9DC5u, 0x2545F491u);
    l.scope = 0;
    l.depth = 0;
    l.ready = 0;
    l.since = MANY;
    l.last = 0;
    l.cover = 0;
    l.clips = 0;
    l.pushed = 0;
    l.fronts = 0;
    l.mixed = 0;
    l.added = 0;
    for (uint k = 0; k < LEVELS / 8 + 1; k++) l.high[k] = 0;
    l.begun = 0;
    l.needs = 0;
    uint i = 0;
    uint last = 0;
    bool first = used && me == 0;
    s_scopes[0] = 0;
    g_count[li] = 0;
    if (first) {
        g_from[t] = 0;
        g_needs[t] = 0;
        g_mixed[t] = 0;
        g_added[t] = 0;
        g_high[t] = 0;
        i = below(marks, t, n_items());
        last = g_last[t];
    }
    uint2 none = l.sum;
    // Where its steps start, and where those for what moves end, if they are
    // the same at every sample.
    uint head = l.at;
    uint joined = 0;
    // First what lies above all that moves, then that at each sample, then what
    // lies below.
    for (uint phase = 0; phase < 3; phase++) {
        bool mine = first;
        if (phase == 1) {
            GroupMemoryBarrierWithGroupSync();
            mine = used && me > 0 && g_from[t] != 0;
            if (mine) {
                i = g_from[t];
                last = g_first[t];
                l.s = me - 1;
                l.at = list(tile, me);
                l.base = deep;
                l.depth = deep;
                l.ready = deep;
                l.scope = top;
                l.clips = g_clips[t];
                l.pushed = g_pushed[t];
                l.fronts = g_fronts[t];
                s_scopes[deep] = top | g_open[t];
                // (A matte that has nothing at this sample still is one.)
                uint next = inside_of(top, item(i - 1));
                if (next != 0 && (fd(scope_at(next)) & 127) == MATTE) go(l, next, 0);
            }
        }
        if (mine) {
            while (i > last && (l.needs & TOO_MUCH) == 0 && (mode(l, l.base) & (VOID | SHUT)) == 0) {
                lay(l, i - 1);
                i = below(marks, t, min(i - 1, before(l)));
            }
        }
        if (phase == 0 && first && g_last[t] > 0 && i <= g_last[t] && (l.needs & TOO_MUCH) == 0) {
            // Into the scope of all that moves.
            if (i > g_first[t] && (mode(l, 0) & (VOID | SHUT)) == 0 && go(l, top, inside_of(top, item(i - 1)))) {
                ready(l);
                if ((fd(scope_at(top) + 7) & MATTED) != 0) clip(l, deep, uint4(CLIP | WHOLE, ALL, 0, 0));
                g_from[t] = i;
                g_open[t] = mode(l, deep) & OPENED;
                g_clips[t] = l.clips;
                g_pushed[t] = l.pushed;
                g_fronts[t] = l.fronts;
            }
            i = min(i, below(marks, t, g_first[t]));
            last = 0;
        }
        if (phase == 1) {
            if (mine) {
                leave(l, deep, false);
                g_full[li] = (mode(l, deep) & SHUT) != 0 ? 1 : 0;
                g_end[li] = l.at;
                g_sum[li] = l.sum;
                InterlockedOr(g_mixed[t], l.mixed);
                InterlockedOr(g_added[t], l.added);
                InterlockedMax(g_high[t], raised(l));
            }
            // (The tile's first thread writes where the others may have written
            // steps they took back.)
            AllMemoryBarrierWithGroupSync();
            if (mine) {
                // Those with the same steps are drawn once.
                uint like = li;
                for (uint k = k0 + 1; k < li; k++) {
                    if (all(g_sum[k] == g_sum[li])) {
                        like = k;
                        break;
                    }
                }
                g_like[li] = like;
                InterlockedAdd(g_count[like], 1);
            }
            GroupMemoryBarrierWithGroupSync();
            if (first && g_from[t] != 0) {
                uint full = 1;
                l.mixed |= g_mixed[t];
                l.added |= g_added[t];
                raise(l, g_high[t]);
                if (g_count[k0 + 1] == n) {
                    full = g_full[k0 + 1];
                    // (Or not at all.)
                    if (any(g_sum[k0 + 1] != none)) {
                        if (l.at == head) head = list(tile, 1);
                        else B8[l.at] = uint4(JUMP, list(tile, 1), 0, 0);
                        l.at = list(tile, n + 1);
                        joined = g_end[k0 + 1];
                        B8[joined] = uint4(JUMP, l.at, 0, 0);
                        l.sum = mixed(l.sum, 1);
                    }
                } else {
                    uint what = BEGIN;
                    l.needs |= SAMPLES;
                    for (uint k = 1; k <= n; k++) {
                        full &= g_full[k0 + k];
                        if (g_count[k0 + k] == 0) continue;
                        float share = float(g_count[k0 + k]) / float(n);
                        B8[l.at] = uint4(what, list(tile, k), asuint(share), g_end[k0 + k]);
                        l.at = g_end[k0 + k];
                        what = NEXT;
                    }
                    B8[l.at] = uint4(JOIN, list(tile, n + 1), 0, 0);
                    l.at = list(tile, n + 1);
                    l.sum = mixed(l.sum, 1);
                }
                l.since = MANY;
                if (full != 0) shut(l);
            }
        }
    }
    if (first) {
        leave(l, 0, true);
        blended(l, mode(l, 0));
        l.needs |= many(raised(l), ASIDES);
    }
    InterlockedOr(g_needs[t], l.needs);
    GroupMemoryBarrierWithGroupSync();
    if (first) {
        B8[joined != 0 && l.at == list(tile, n + 1) ? joined : l.at] = uint4(STOP, 0, 0, 0);
        uint by = 0;
        while (by < REST && ((painters() >> by & 1) == 0 || (g_needs[t] & ~CAN[by]) != 0)) by++;
        B8[tile] = uint4(head, by, 0, 0);
        give(by, tile);
        if (tile == 0) {
            // Tiles are counted in one direction, the threadgroups it takes
            // for each in the other.
            uint n = PAINTERS * n_runs();
            for (uint k = 0; k <= n; k++) {
                uint by = k / n_runs();
                B1[at_groups() + k * 3 + 1] = by < REST ? int(PARTS[by]) : 1;
                B1[at_groups() + k * 3 + 2] = 1;
            }
            InterlockedAdd(B1[at_groups() + n * 3], 1);
        }
    }
}
