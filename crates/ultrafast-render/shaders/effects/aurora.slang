// u0 y of its lower edge, u1 height, u2 strength, u3 speed, u4 low color, u5
// middle, u6 high, u7 steps (0 smooth), u8 seed.
float4 shade(float2 p, float px) {
  float t = time() * param(3);
  float tall = max(param(1), 1.0);
  float3 acc = float3(0.0);
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    float x = p.x + t * 14.0 + fi * 413.0 + param(8) * 911.0;
    float base = param(0) + (fi * 44.0 - 40.0) * tall / 170.0
      + 52.0 * sin(x * 0.0019 + t * 0.10 + fi * 1.7) + 24.0 * sin(x * 0.0047 - t * 0.15 + fi * 2.9)
      + 10.0 * snoise(float3(x * 0.0022, t * 0.05, fi * 3.1));
    float up = base - p.y;
    float len = tall * (0.65 + 0.32 * sin(x * 0.0015 + fi + t * 0.06));
    if (up < -24.0 || up > len * 5.0) continue;
    float body = up > 0.0 ? exp(-up / len) : exp(-(up * up) / 36.0);
    float fold = 0.5 + 0.5 * sin(x * 0.0031 + t * 0.2 + fi * 4.0);
    float k = body * (0.35 + 0.65 * fold * fold) * (i == 0 ? 1.0 : (i == 1 ? 0.6 : 0.36));
    if (param(7) >= 1.0) k = lerp(k, floor(k * param(7) + 0.5) / param(7), 0.7);
    float rays = 0.8 + 0.2 * snoise(float3(x * 0.024, t * 0.3 + fi * 5.0, fi));
    float hi = saturate(up / (len * 1.7));
    float3 col = lerp(fx_rgb(param(4)), fx_rgb(param(5)), smoothstep(0.0, 0.45, hi));
    acc += lerp(col, fx_rgb(param(6)), smoothstep(0.45, 1.0, hi)) * k * rays;
  }
  acc *= param(2);
  // (It adds light, and hides a little of the stars behind it.)
  return float4(acc, saturate(max(acc.r, max(acc.g, acc.b)) * 0.35));
}
