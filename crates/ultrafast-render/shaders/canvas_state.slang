// ------------------------------------------------------- one over another
// What has been laid down so far, from the top: of what lies below (colour D
// and alpha A) it makes the colour rgb + t D + v A and the alpha a + b A.
struct State {
    float3 rgb;
    float a;
    float3 t;
    float b;
    float3 v;
};

State nothing() {
    State u;
    u.rgb = float3(0.0);
    u.a = 0.0;
    u.t = float3(1.0);
    u.b = 1.0;
    u.v = float3(0.0);
    return u;
}

// `c` below it: how (0 over what is below that, 1 multiplied with it, 2
// screened, 3 its light added, 4 added, alpha too). It hides no more than all
// that lies below it.
State under(State u, float4 c, uint how) {
    State r;
    r.rgb = u.rgb + u.t * c.rgb + u.v * c.a;
    r.a = u.a + u.b * c.a;
    float k = max(1.0 - c.a, 0.0);
    r.t = u.t * k;
    r.b = u.b * (1.0 - c.a);
    r.v = u.v * (1.0 - c.a);
    if (how == 1) {
        r.t = u.t * (k + c.rgb);
        r.v -= u.t * c.rgb;
    }
    // (Light past white takes nothing away.)
    if (how == 2) r.t = u.t * max(1.0 - c.rgb, 0.0);
    if (how >= 3) r.t = u.t;
    if (how == 4) {
        r.b = u.b;
        r.v = u.v;
    }
    return r;
}

// One over the other.
State under(State u, State w) {
    State r;
    r.rgb = u.rgb + u.t * w.rgb + u.v * w.a;
    r.a = u.a + u.b * w.a;
    r.t = u.t * w.t;
    r.b = u.b * w.b;
    r.v = u.t * w.v + u.v * w.b;
    return r;
}

State add(State u, State w) {
    u.rgb += w.rgb;
    u.a += w.a;
    u.t += w.t;
    u.b += w.b;
    u.v += w.v;
    return u;
}

State part(State u, float k) {
    u.rgb *= k;
    u.a *= k;
    u.t *= k;
    u.b *= k;
    u.v *= k;
    return u;
}

// Of what lies below, `k` shows.
State only(State u, float k) {
    u.t *= k;
    u.b *= k;
    u.v *= k;
    return u;
}

// Nothing below it shows. (Where light was added up past an alpha of 1, what
// is below is taken away.)
bool shut(State u) { return u.b == 0.0 && all(u.t == 0.0) && all(u.v == 0.0); }

State closed(State u) {
    u.t = float3(0.0);
    u.b = 0.0;
    u.v = float3(0.0);
    return u;
}

float4 value(State u) { return float4(u.rgb, u.a); }


// ------------------------------------------------------------------ scopes

// A scope: [0] what it does with what is in it (and, from 256 on, which
// function), [1] the scope it is in, [2] how deep it is, [3], [4] its params,
// [5], [6] the map to its own space, [7] below, [8] the first item in it (all
// that are follow that one). SCOPED is how deep they may be, and one for the
// whole.
static const uint SCOPE = 9;
static const uint FADE = 0;     // shows [0] of its params of it
static const uint CHANGE = 1;   // a function of its colour
static const uint BOTH = 2;     // a function of its front and the rest of it
static const uint FRONT = 3;    // the front of a BOTH
static const uint BLEND = 4;    // faded, and blended with what lies below
static const uint MATTE = 5;    // what lies below, in its scope, shows where
                                // it is (by alpha, 1 the inverse, 2 by luma,
                                // 3 the inverse)
static const uint WANTS = 128;  // (added) it is nothing where its FRONT or its
                                // MATTE is nothing
// [7] of a scope: some matte is right in it, something that is blended with
// what lies below that; and how many stops it has (as `stop_at` reads it).
static const uint MATTED = 1;
static const uint BLENDED = 2;

uint scope_at(uint id) { return at_scopes() + id * SCOPE; }

#if defined(SCOPED) || defined(FULLY)
float4 changed(uint f, float4 v, Ctx c, uint o) {
    switch (f) {
    case 0: return cv::f_adjust(c, v, o);
    case 1: return cv::f_levels(c, v, o);
    case 2: return cv::f_color_matrix(c, v, o);
    case 3: return cv::f_invert(c, v, o);
    case 4: return cv::f_tint(c, v, o);
    case 5: return cv::f_relight(c, v, o);
    case 6: return cv::f_threshold(c, v, o);
    case 7: return cv::f_crop(c, v, o);
    default: return v;
    }
}

#endif

#if defined(SCOPED) || FRONTS > 0
float4 joined(uint f, float4 front, float4 rest, uint o) {
    Ctx c;
    c.pos = float2(0.0);
    c.px = 1.0;
    switch (f) {
    case 0: return cv::f_mask(c, rest, front, o);
    case 1: return cv::f_composite(c, front, rest, o);
    case 2: return cv::f_blend(c, front, rest, o);
    case 3: return cv::f_over(c, front, rest, o);
    case 4: return cv::f_mix(c, rest, front, o);
    default: return rest;
    }
}
#endif
