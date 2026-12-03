// u0 u1 top and bottom y, u2 speed, u3 color, u4 strength, u5 steps, u6 seed.
float4 shade(float2 p, float px) {
  float top = param(0), bottom = max(param(1), param(0) + 1.0);
  float band = smoothstep(top, top + (bottom - top) * 0.55, p.y) * (1.0 - smoothstep(bottom - 10.0, bottom + 40.0, p.y));
  if (band <= 0.0) return float4(0.0);
  float t = time();
  float x = p.x - t * param(2) + param(6) * 733.0;
  float s = snoise(float3(x * 0.0035, p.y * 0.03, t * 0.4)) * 0.6 + snoise(float3(x * 0.011, p.y * 0.09, t * 0.9)) * 0.4;
  float a = band * smoothstep(0.18, 0.62, s);
  if (param(5) >= 1.0) a = floor(a * param(5) + 0.5) / param(5) * 0.7 + a * 0.3;
  a *= param(4);
  return float4(fx_rgb(param(3)) * a, a);
}
