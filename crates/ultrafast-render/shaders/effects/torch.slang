// u0 u1 foot, u2 height, u3 sway, u4 lean, u5 outer color, u6 inner, u7 core,
// u8 glow strength, u9 glow color, u10 seed.
float4 shade(float2 pos, float px) {
  float h = max(param(2), 0.1);
  float2 p = (pos - float2(param(0), param(1))) / h;
  float d2 = dot(p, p);
  float3 g = float3(0.0);
  if (param(8) > 0.0 && d2 < 160.0) {
    float3 warm = fx_rgb(param(9));
    g = param(8) * warm * (0.2 * exp(-d2 / 18.0) + 0.35 * exp(-d2 / 2.4));
  }
  if (p.y < -1.3 || p.y > 0.2 || abs(p.x) > 1.2 + abs(param(4))) return float4(g, 0.0);
  float t = time() + param(10) * 7.31;
  float sway = param(3) * (0.07 * sin(t * 6.3) + 0.06 * snoise(float3(t * 2.7, 0.3, 1.0)));
  float y = -p.y;
  float x = p.x - (sway + param(4) * 0.8) * y * y;
  float aa = max(px, 0.4) / h;
  float yy = y / (1.0 + param(3) * (0.08 * sin(t * 9.0) + 0.06 * snoise(float3(t * 4.0, 1.7, 2.0))));
  float w = 0.3 * pow(saturate(yy + 0.1), 0.55) * pow(saturate(1.0 - yy), 0.9);
  float a = fx_in(abs(x) - w, aa) * step(-0.12, yy) * step(yy, 1.0);
  float ai = fx_in(abs(x) - w * 0.58, aa) * step(0.02, yy) * step(yy, 0.72);
  float ac = fx_in(abs(x) - w * 0.3, aa) * step(0.04, yy) * step(yy, 0.4);
  float3 c = lerp(fx_rgb(param(5)), fx_rgb(param(6)), ai);
  c = lerp(c, fx_rgb(param(7)) * 1.5, ac);
  return float4(c * a + g * (1.0 - a), a);
}
