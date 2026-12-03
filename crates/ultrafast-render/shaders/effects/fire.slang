// u0 u1 foot, u2 height, u3 size, u4 seed, u5 outer color, u6 middle, u7
// inner, u8 core, u9 glow strength, u10 glow color, u11 lean.
float h1(float n) { return fx_hash(n, 5.0); }
float field(float2 p, float t, float sc, float drop, float tall, float wide, float seed, float lean) {
  float f = -1e5;
  for (int i = 0; i < 26; i++) {
    float fi = float(i) + seed;
    float life = 0.7 + 0.6 * h1(fi + 1.0);
    float age = frac(t / life + h1(fi + 107.0));
    float rise = age * (0.55 + 0.45 * age);
    float x0 = (h1(fi + 203.0) - 0.5) * wide * 0.9;
    float sway = (sin(t * 2.1 + fi * 1.7) * 9.0 + sin(t * 5.3 + fi) * 3.0) * age * (wide / 132.0);
    float2 c = float2(x0 * (1.0 - 0.8 * age) + sway + lean * rise * tall * 0.6, -rise * tall + drop);
    float r = (0.3 + 0.2 * h1(fi + 305.0)) * wide * pow(max(1.0 - age, 0.0), 0.85) * sc;
    f = max(f, r - length(p - c));
  }
  return f;
}
float4 shade(float2 pos, float px) {
  float amp = max(param(2), 0.0), s = max(param(3), 1e-3);
  float tall = 250.0 * amp * s, wide = 132.0 * (0.8 + 0.2 * amp) * s;
  float2 p = pos - float2(param(0), param(1));
  float lean = param(11);
  float2 q = p * float2(0.9, 1.0) / s;
  float d2 = dot(q, q);
  float3 g = float3(0.0);
  if (param(9) > 0.0 && d2 < 1500.0 * 1500.0) {
    float3 warm = fx_rgb(param(10));
    g = param(9) * (warm * 0.22 * exp(-d2 / 180000.0) + lerp(warm, float3(1.0), 0.35) * 0.35 * exp(-d2 / 18050.0));
  }
  float reach = abs(lean) * tall;
  if (p.y < -tall * 1.2 - wide || p.y > wide || abs(p.x) > wide * 1.6 + reach) return float4(g, 0.0);
  float t = time() + param(4) * 3.7;
  float seed = param(4) * 131.0;
  float aa = max(px * 1.1, 0.4);
  float f1 = max(field(p, t, 1.0, -6.0 * s, tall, wide, seed, lean), wide * 0.42 - length((p - float2(0.0, -22.0 * s)) * float2(0.85, 1.15)));
  float a1 = saturate(f1 / aa + 0.5);
  if (a1 <= 0.0) return float4(g, 0.0);
  float f2 = max(field(p, t, 0.74, 6.0 * s, tall * 0.82, wide * 0.9, seed + 40.0, lean), wide * 0.33 - length((p - float2(0.0, -18.0 * s)) * float2(0.9, 1.2)));
  float f3 = max(field(p, t, 0.48, 16.0 * s, tall * 0.6, wide * 0.75, seed + 80.0, lean), wide * 0.25 - length((p - float2(0.0, -16.0 * s)) * float2(1.0, 1.2)));
  float fc = wide * 0.2 - length((p - float2(0.0, -14.0 * s)) * float2(1.0, 1.25));
  float3 c = lerp(fx_rgb(param(5)), fx_rgb(param(6)), saturate(f2 / aa + 0.5));
  c = lerp(c, fx_rgb(param(7)), saturate(f3 / aa + 0.5));
  c = lerp(c, fx_rgb(param(8)) * 1.6, saturate(fc / aa + 0.5));
  return float4(c * a1 + g * (1.0 - a1), a1);
}
