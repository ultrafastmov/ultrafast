// u0 u1 top and bottom y, u2 size, u3 how full 0..1, u4 speed px/s, u5 color,
// u6 shade, u7 strength, u8 seed, u9 shade width.
static const int PUFFS = 7;
// Distance to the cloud of cell `id` (units of its own half width), or a lot.
float cloud(float2 q, float2 id) {
  float h = fx_hash(id + 3.0);
  float tall = 0.34 + 0.26 * h;
  if (abs(q.x) > 1.25 || q.y > 0.2 || q.y < -1.1) return 1.0;
  float d = 1e3;
  for (int i = 0; i < PUFFS; i++) {
    float u = (float(i) + 0.5) / float(PUFFS) * 2.0 - 1.0;
    float bulge = 1.0 - u * u;
    float j = fx_hash(id + float2(17.0 * float(i), 5.0));
    float r = (0.12 + 0.3 * bulge) * (0.75 + 0.45 * j) * (0.6 + tall);
    float2 c = float2(u * 0.8, -r * 0.35 - bulge * tall * (0.15 + 0.5 * fx_hash(id + float2(9.0, 23.0 * float(i)))));
    d = min(d, length(q - c) - r);
  }
  // A flat underside, its corners a little round.
  float under = q.y + 0.008 * sin(q.x * 7.0 + h * 20.0);
  return max(d, under);
}
float4 shade(float2 p, float px) {
  float top = param(0), bottom = max(param(1), param(0) + 1.0);
  float s = max(param(2), 0.05);
  float margin = 260.0 * s;
  if (p.y < top - margin * 1.6 || p.y > bottom + margin) return float4(0.0);
  float3 lit = fx_rgb(param(5)), dark = fx_rgb(param(6));
  float4 acc = float4(0.0);
  // Back rows first: smaller, slower and fainter.
  for (int row = 0; row < 3; row++) {
    float f = float(row) / 2.0;
    float z = s * (0.5 + 0.5 * f);
    float w = 250.0 * z;
    float cell = w * 3.1;
    float y0 = lerp(bottom, top, f);
    float x = p.x - time() * param(4) * (0.45 + 0.55 * f) + float(row) * 613.0 + param(8) * 977.0;
    float c0 = floor(x / cell);
    for (int dx = -1; dx <= 1; dx++) {
      float2 id = float2(c0 + float(dx), float(row) * 41.0 + param(8) * 13.0);
      if (fx_hash(id) > param(3)) continue;
      float wide = w * (0.65 + 0.5 * fx_hash(id + 7.0));
      float2 at = float2((c0 + float(dx) + 0.3 + 0.4 * fx_hash(id + 1.0)) * cell,
                         y0 + (fx_hash(id + 2.0) - 0.5) * (bottom - top) * 0.45);
      float2 q = (float2(x, p.y) - at) / wide;
      float d = cloud(q, id) * wide;
      if (d > px) continue;
      float a = fx_in(d, px);
      // Lit from above: what has cloud close below it is lit, the rest is shade.
      float e = cloud(q + float2(0.05, 0.16) * param(9), id) * wide;
      // (Rows behind are nearer the shade.)
      float3 c = lerp(dark, lit, fx_in(e, px * 1.4) * (0.55 + 0.45 * f));
      acc = float4(c * a, a) + acc * (1.0 - a);
    }
  }
  return acc * param(7);
}
