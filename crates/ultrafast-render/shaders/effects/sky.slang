// u0..u7 colors from the top (k = 0) past the horizon (k = 1), u8 horizon y,
// u9 u10 sun, u11 its radius, u12 its core, u13 its glow, u14 grain.
float3 stop_at(int i) { return fx_rgb(param(clamp(i, 0, 7))); }
float4 shade(float2 p, float px) {
  float k = p.y / max(param(8), 1.0);
  float f = saturate(k / 1.05) * 7.0;
  int i = min(int(f), 6);
  float3 a = stop_at(i - 1), b = stop_at(i), c = stop_at(i + 1), d = stop_at(i + 2);
  float u = f - float(i);
  float3 col = b + 0.5 * u * (c - a + u * (2.0 * a - 5.0 * b + 4.0 * c - d + u * (3.0 * (b - c) + d - a)));
  col = clamp(col, min(b, c), max(b, c));
  float r = param(11);
  if (r > 0.0) {
    float2 sun = float2(param(9), param(10));
    float3 core = fx_rgb(param(12)), glow = fx_rgb(param(13));
    float2 q = (p - sun) * float2(0.55, 1.0);
    float l = length(p - sun);
    col = lerp(col, glow, 0.4 * exp(-dot(q, q) / (r * r * 35.0)) * smoothstep(0.2, 1.0, k));
    col = lerp(col, glow, 0.08 * fx_in(l - r * 4.5, 6.0 * px + 2.0));
    col = lerp(col, glow, 0.15 * fx_in(l - r * 3.1, 3.0 * px + 1.0));
    col = lerp(col, glow, 0.26 * fx_in(l - r * 2.1, 1.5 * px));
    col = lerp(col, core, 0.42 * fx_in(l - r * 1.44, 1.2 * px));
    col = lerp(col, core, fx_in(l - r, 1.2 * px));
  }
  if (param(14) > 0.0) col *= 1.0 + param(14) * (snoise(float3(p * 0.0035, 1.3)) * 0.6 + snoise(float3(p * 0.018, 7.1)) * 0.3);
  return float4(col, 1.0);
}
