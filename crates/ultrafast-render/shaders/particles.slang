// ultrafast particles: instanced sprite quads, vertex-pulled from per-frame
// particle data computed on the CPU in closed form (deterministic: any frame
// can be rendered in any order).
//
// Draw ABI: P params, V particles (12 floats each), T0 sprite, S sampler.
// Params: [1] frame px per texel, [4..6] region origin, [6..8] target size (frame px),
// [8] shutter span in seconds under motion blur (0: none), then three affine
// maps from the particles' space to frame px, (x, y) -> (a x + c y + e,
// b x + d y + f) as a b c d e f: [9] at the frame's time, [15] as the shutter
// opens, [21] as it closes.
// For copies (shape 4 and up), the sheet they are stamped from: [27] columns,
// [28] a cell's size, [30] half a picture's, [32] where the texture begins
// from its first cell, all frame px, [34] frame px per texel, [35] its size in
// texels.
// Particle: center (2), half size (1), rotation (1), color premultiplied
// linear (4), velocity in px/s (2), stretch (1), shape (1: 0 circle,
// 1 square, 2 spark, 3 sprite, 4 + picture of the sheet).
//
// Under motion blur a particle draws its own blur: the quad covers its path
// over the shutter (centered on where it is at the frame's time) and the
// fragment averages the shape at taps along that path, about every 1.5 px.

StructuredBuffer<float> P;
StructuredBuffer<float> V;
Texture2D<float4> T0;
SamplerState S;

float2 map_dir(uint o, float2 v) {
    return float2(P[o] * v.x + P[o + 2] * v.y, P[o + 1] * v.x + P[o + 3] * v.y);
}
float2 map_point(uint o, float2 v) { return map_dir(o, v) + float2(P[o + 4], P[o + 5]); }

struct POut {
    float4 pos : SV_Position;
    float2 off : TEXCOORD0;    // px from the particle's center, its own space
    float4 color : COLOR0;
    float4 axes : TEXCOORD1;   // the shape's own x axis (xy) and its half extents (zw)
    float3 motion : TEXCOORD2; // path over the shutter (xy, px, its own space) and tap count
    float shape : TEXCOORD3;
};

[shader("vertex")]
POut vs_particle(uint vid: SV_VertexID) {
    uint p = vid / 6;
    uint corner = vid % 6;
    float2 c = float2(corner == 1 || corner == 2 || corner == 4 ? 1.0 : -1.0,
                      corner == 2 || corner == 4 || corner == 5 ? 1.0 : -1.0);
    uint b = p * 12;
    float2 center = float2(V[b], V[b + 1]);
    float half_size = V[b + 2];
    float rot = V[b + 3];
    float2 vel = float2(V[b + 8], V[b + 9]);
    float stretch = V[b + 10];
    float shape = V[b + 11];
    // Sparks stretch along their velocity; others rotate.
    float2 sx = shape > 1.5 && shape < 2.5 ? normalize(vel + float2(1e-6, 0.0)) : float2(cos(rot), sin(rot));
    float2 ext = float2(half_size * (1.0 + stretch), half_size);
    // Its path over the shutter in the frame, and that back in its own space.
    float det = P[9] * P[12] - P[10] * P[11];
    float zoom = sqrt(max(abs(det), 1e-12));
    float2 moved = float2(0.0);
    if (P[8] > 0.0) {
        float2 half_path = vel * P[8] * 0.5;
        moved = map_point(21, center + half_path) - map_point(15, center - half_path);
    }
    float len = length(moved);
    float2 path = float2(P[12] * moved.x - P[11] * moved.y, P[9] * moved.y - P[10] * moved.x) / (abs(det) > 1e-12 ? det : 1e-12);
    // The quad: the shape's own when still; its path's when moving (aligned
    // with the motion, as long as the path plus the shape's reach). One
    // texel and more around it, in the shape's own px.
    float around = max(1.0, P[1]) / zoom;
    float2 ax, half2;
    if (len > 0.5) {
        float long = length(path);
        ax = path / long;
        float reach = length(ext);
        half2 = float2(reach + long * 0.5, reach) + around;
    } else {
        ax = sx;
        half2 = ext + around;
        path = float2(0.0);
        len = 0.0;
    }
    float2 ay = float2(-ax.y, ax.x);
    float2 off = ax * c.x * half2.x + ay * c.y * half2.y;
    float2 local = map_point(9, center + off) - float2(P[4], P[5]);
    float2 size = float2(P[6], P[7]);
    POut o;
    o.pos = float4(local.x / size.x * 2.0 - 1.0, 1.0 - local.y / size.y * 2.0, 0.0, 1.0);
    o.off = off;
    o.color = float4(V[b + 4], V[b + 5], V[b + 6], V[b + 7]);
    o.axes = float4(sx, max(ext, float2(1e-3)));
    o.motion = float3(path, len > 0.5 ? clamp(ceil(len / 1.5), 2.0, 16.0) : 1.0);
    o.shape = shape;
    return o;
}

// Picture `shape - 4` of the sheet at `t` (-1..1 across it), over one texel
// of the frame (`aa` of the copy's own px).
float4 picture_at(float2 t, float2 ext, float shape, float aa) {
    float2 edge = 1.0 + aa / ext;
    if (any(abs(t) > edge)) return float4(0.0);
    int k = int(shape - 3.5);
    int cols = max(int(P[27] + 0.5), 1);
    float2 cell = float2(P[28], P[29]);
    float2 mid = (float2(k % cols, k / cols) + 0.5) * cell;
    float2 half_px = float2(P[30], P[31]);
    float2 most = cell * 0.5 - 0.5 * P[34];
    // (Without room around it in its cell it is cut out, softly.)
    float cut = 1.0;
    if (all(cell < 2.0 * half_px + 1e-3)) {
        float2 inside = saturate(0.5 + (1.0 - abs(t)) * ext / aa);
        cut = inside.x * inside.y;
    }
    // Smaller than it was drawn: the average of what a texel covers.
    float2 step_t = aa / ext;
    float2 ratio = step_t * half_px / P[34];
    int n = clamp(int(ceil(max(ratio.x, ratio.y) - 0.2)), 1, 4);
    float4 sum = float4(0.0);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            float2 o = (float2(i, j) + 0.5) / float(n) - 0.5;
            float2 at = mid + clamp((t + o * step_t) * half_px, -most, most) - float2(P[32], P[33]);
            float2 uv = at / P[34] / float2(P[35], P[36]);
            if (all(uv >= 0.0) && all(uv <= 1.0)) sum += T0.SampleLevel(S, uv, 0);
        }
    }
    return sum / float(n * n) * cut;
}

// The shape at `q` (px from its center, its own space): coverage with one
// texel (`aa` of those px) of antialiasing, or the sprite's color.
float4 shape_at(float2 q, float2 sx, float2 ext, float shape, float aa) {
    float2 uv = float2(dot(q, sx), dot(q, float2(-sx.y, sx.x)));
    if (shape < 0.5 || (shape > 1.5 && shape < 2.5)) {
        // Circle / spark (ellipse): signed distance in px.
        float d = (length(uv / ext) - 1.0) * min(ext.x, ext.y);
        return float4(saturate(0.5 - d / aa));
    }
    if (shape < 1.5) {
        float2 d = abs(uv) - ext;
        return float4(saturate(0.5 - max(d.x, d.y) / aa));
    }
    float2 t = uv / ext;
    if (shape > 3.5) return picture_at(t, ext, shape, aa);
    if (any(abs(t) > 1.0)) return float4(0.0);
    return T0.SampleLevel(S, t * 0.5 + 0.5, 0);
}

[shader("fragment")]
float4 fs_particle(POut i) : SV_Target {
    float2 sx = i.axes.xy;
    float2 ext = i.axes.zw;
    int n = int(i.motion.z + 0.5);
    float4 acc = float4(0.0);
    float aa = P[1] / sqrt(max(abs(P[9] * P[12] - P[10] * P[11]), 1e-12));
    for (int k = 0; k < n; k++) {
        float f = n > 1 ? (float(k) + 0.5) / float(n) - 0.5 : 0.0;
        acc += shape_at(i.off - i.motion.xy * f, sx, ext, i.shape, aa);
    }
    acc /= float(n);
    // Sprites carry their own color; other shapes their coverage.
    return i.shape > 2.5 ? acc * i.color : i.color * acc.x;
}
