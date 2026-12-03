// u0 u1 top and bottom y, u2 color, u3 strength, u4 drift px/s, u5 levels
// (0 smooth), u6 seed.
float4 shade(float2 w, float px) {
  float y0 = param(0), y1 = max(param(1), param(0) + 1.0);
  float edge = (y1 - y0) * 0.35;
  float band = smoothstep(y0, y0 + edge, w.y) * (1.0 - smoothstep(y1 - edge, y1, w.y));
  if (band <= 0.0) return float4(0.0);
  float t = time();
  float x = w.x + param(6) * 1777.0;
  float n = snoise(float3(x * 0.0016 + t * param(4) * 0.001, w.y * 0.006, t * 0.05)) * 0.6
          + snoise(float3(x * 0.004 - t * param(4) * 0.0016, w.y * 0.012, 3.0 + t * 0.07)) * 0.4;
  float v = band * saturate(0.55 + 0.6 * n);
  float levels = param(5);
  if (levels >= 1.0) {
    float e = 0.02;
    float f = v * levels;
    float b = floor(f);
    v = (b + smoothstep(1.0 - e * levels, 1.0, f - b)) / levels;
  }
  float alpha = v * param(3);
  return float4(fx_rgb(param(2)) * alpha, alpha);
}
