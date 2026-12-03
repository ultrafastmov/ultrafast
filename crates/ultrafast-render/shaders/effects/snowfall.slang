// u0 size, u1 speed, u2 density, u3 wind px/s, u4 sway, u5 color, u6
// strength, u7 spacing, u8 softness 0..1, u9 seed.
float4 shade(float2 p, float px) {
  float cell = max(param(7), 4.0);
  float t = time() + 40.0;
  float acc = 0.0;
  for (int layer = 0; layer < 2; layer++) {
    float fl = float(layer);
    float spd = param(1) * (1.0 - 0.3 * fl);
    float2 q = p - float2(param(3) * (1.0 - 0.25 * fl), spd) * t + fl * float2(417.0, 233.0) + param(9) * 1301.0;
    float2 g = floor(q / cell);
    for (int oy = -1; oy <= 1; oy++) for (int ox = -1; ox <= 1; ox++) {
      float2 id = g + float2(ox, oy);
      float2 k = id + fl * 77.0;
      if (fx_hash(k) > param(2)) continue;
      float h = fx_hash(k + 13.0);
      float2 c = (id + 0.2 + 0.6 * fx_hash2(k + 29.0)) * cell;
      c.x += param(4) * sin(t * (0.5 + 0.8 * h) + h * 40.0);
      c.y += param(4) * 0.35 * sin(t * (0.7 + 0.5 * h) + h * 17.0);
      float r = param(0) * 0.5 * (0.45 + 0.55 * fx_hash(k + 61.0)) * (1.0 - 0.2 * fl);
      float d = length(q - c) - r;
      float a = saturate(0.5 - d / max(px, 0.4 + param(8) * r));
      // Finer than a texel, it dims rather than grows.
      acc = max(acc, a * saturate(r / max(px * 0.5, 1e-3)));
    }
  }
  float alpha = acc * param(6);
  return float4(fx_rgb(param(5)) * alpha, alpha);
}
