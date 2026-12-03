// u0 u1 center, u2 angle degrees, u3 width, u4 strength, u5 color, u6 bright
// color, u7 y below which it fades (0: none), u8 turn about u9 u10.
float4 shade(float2 p, float px) {
  float low = param(7);
  float fade = low > 0.0 ? smoothstep(1.0, 0.6, p.y / low) : 1.0;
  if (fade <= 0.0) return float4(0.0);
  float2 pole = float2(param(9), param(10));
  float2 sp = pole + fx_turn(p - pole, radians(param(8)));
  float2 b = fx_turn(sp - float2(param(0), param(1)), -radians(param(2)));
  float w = max(param(3), 1.0);
  float across = b.y / w;
  if (abs(across) > 2.6) return float4(0.0);
  float band = exp(-across * across) * (0.75 + 0.25 * sin(b.x * 0.004 + 1.3));
  float n = snoise(float3(sp * 0.004, 3.1)) * 0.5 + snoise(float3(sp * 0.011, 8.2)) * 0.3 + snoise(float3(sp * 0.03, 1.7)) * 0.2;
  float dust = smoothstep(0.05, 0.45, snoise(float3(sp * 0.006 + 4.0, 2.2)) * 0.6 + snoise(float3(sp * 0.017, 5.5)) * 0.4) * exp(-across * across * 4.0);
  float k = band * (0.55 + 0.45 * n) * (1.0 - 0.75 * dust) * param(4) * fade;
  float3 c = lerp(fx_rgb(param(5)), fx_rgb(param(6)), saturate(n + 0.5));
  // (It adds light: no alpha of its own.)
  return float4(c * k * 0.55, 0.0);
}
