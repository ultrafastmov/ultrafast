// u0 y of its far edge, u1 far color, u2 near color, u3 light color, u4 dark
// color, u5 how choppy, u6 flow px/s, u7 depth of view px, u8 strength of
// the light marks, u9 seed, u10 u11 sun or moon x and how wide its path is.
float4 shade(float2 p, float px) {
  float d = p.y - param(0);
  if (d < -2.0) return float4(0.0);
  float t = time();
  float k0 = max(param(7), 4.0);
  float depth = saturate(d / (k0 * 6.0));
  float3 c = lerp(fx_rgb(param(1)), fx_rgb(param(2)), smoothstep(0.0, 1.0, depth));
  // Rows of lens shaped marks, farther apart and larger toward the viewer.
  float rows = log(1.0 + max(d, 0.0) / k0) * 9.0;
  float r0 = floor(rows);
  float light = 0.0, dark = 0.0;
  for (int i = -1; i <= 1; i++) {
    float r = r0 + float(i);
    if (r < 0.0) continue;
    float h = fx_hash(r, 3.0 + param(9) * 17.0);
    float y0 = k0 * (exp((r + 0.5) / 9.0) - 1.0);
    float scale = 0.35 + y0 / k0;
    float wide = 64.0 * scale;
    float x = p.x + t * param(6) * (0.35 + 0.65 * scale / (1.0 + scale)) * -1.0 + h * 1913.0;
    float bob = sin(t * (0.8 + 0.6 * h) + h * 30.0) * param(5) * 1.6 * scale;
    float ci = floor(x / wide);
    for (int j = -1; j <= 1; j++) {
      float2 id = float2(ci + float(j), r + param(9) * 101.0);
      float a = fx_hash(id);
      float life = 0.5 + 0.5 * sin(t * (0.7 + a) + a * 43.0);
      float w = wide * (0.18 + 0.34 * fx_hash(id + 5.0)) * (0.5 + 0.5 * life);
      float thick = max(scale * 1.5 * (0.4 + 0.6 * param(5)), 0.4) * life;
      float2 q = float2(x - (ci + float(j) + 0.5 + 0.35 * (fx_hash(id + 9.0) - 0.5)) * wide, d - y0 - bob);
      float u = q.x / max(w, 1e-3);
      float e = thick * (1.0 - u * u);
      float m = u * u < 1.0 ? saturate((e - abs(q.y)) / max(px, 0.3) + 0.5) * saturate(e / max(px * 0.6, 0.2)) : 0.0;
      if (a < 0.3) light = max(light, m); else if (a > 0.62) dark = max(dark, m);
    }
  }
  c = lerp(c, fx_rgb(param(4)), dark * 0.5);
  // Marks gather under a sun or moon.
  float path = 1.0;
  if (param(11) > 0.0) {
    float s = param(11) * (0.5 + d / (k0 * 3.0));
    path = 0.25 + 1.2 * exp(-pow((p.x - param(10)) / max(s, 1.0), 2.0));
  }
  c = lerp(c, fx_rgb(param(3)), saturate(light * param(8) * path));
  float a = saturate(d / max(px, 1e-3) + 0.5);
  return float4(c * a, a);
}
