// u0 u1 foot, u2 size, u3 lean px, u4 rise px, u5 color, u6 strength, u7 warm
// underside 0..1, u8 warm color, u9 speed, u10 seed, u11 puffs.
float4 shade(float2 pos, float px) {
  float s = max(param(2), 1e-3);
  float2 w = pos - float2(param(0), param(1));
  float rise = param(4) * s, lean = param(3) * s;
  float pad = 100.0 * s;
  if (fx_off(w, float2(min(lean, 0.0) - pad, -rise - pad), float2(max(lean, 0.0) + pad, pad)) > 0.0) return float4(0.0);
  float t = time() * param(9) + param(10) * 5.3;
  float aa = max(px * 1.2, 0.5);
  float acc = 0.0, warm = 0.0;
  int n = clamp(int(param(11) + 0.5), 1, 24);
  for (int i = 0; i < n; i++) {
    float fi = float(i) + param(10) * 31.0;
    float life = 3.2 + 1.2 * fx_hash(fi, 2.0);
    float age = frac(t / life + float(i) / float(n) + 0.3 * fx_hash(fi, 5.0));
    float2 c = float2(age * lean + (sin(t * 0.7 + fi) * 18.0 + (fx_hash(fi, 1.0) - 0.5) * 30.0) * s * (0.3 + age), -age * rise);
    float r = (16.0 + age * 62.0 * (0.8 + 0.4 * fx_hash(fi, 9.0))) * s;
    float a = fx_in(length(w - c) - r, aa) * smoothstep(0.0, 0.15, age) * (1.0 - smoothstep(0.5, 1.0, age));
    acc = max(acc, a);
    warm = max(warm, a * (1.0 - smoothstep(0.0, 0.3, age)));
  }
  float3 c = lerp(fx_rgb(param(5)), fx_rgb(param(8)), warm * param(7));
  float alpha = acc * param(6);
  return float4(c * alpha, alpha);
}
