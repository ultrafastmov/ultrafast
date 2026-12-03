// u0 spacing, u1 squash, u2 radius, u3 rate, u4 thickness, u5 color, u6
// strength, u7 seed.
float4 shade(float2 w, float px) {
  float cell = max(param(0), 4.0), squash = max(param(1), 0.02), rmax = param(2);
  float t = time() * param(3);
  float aa = max(px, 0.4);
  float2 q = float2(w.x, w.y / squash);
  float2 g = floor(q / cell);
  float acc = 0.0;
  for (int oy = -1; oy <= 1; oy++) for (int ox = -1; ox <= 1; ox++) {
    float2 at = g + float2(ox, oy);
    float2 id = at + param(7) * 501.0;
    float ph = t + fx_hash(id);
    float age = frac(ph), cyc = floor(ph);
    if (fx_hash(id + cyc * 7.0) > 0.75) continue;
    float2 c = (at + 0.2 + 0.6 * fx_hash2(id + cyc * 13.0)) * cell;
    float2 v = q - c;
    float l = length(v);
    float r = rmax * (0.15 + 0.85 * age);
    // The ring's width stays even across the flattening.
    float lean = sqrt((v.x * v.x + squash * squash * v.y * v.y) / max(l * l, 1e-6));
    float th = param(4) * (0.6 + 0.7 * (1.0 - age));
    acc = max(acc, saturate((th * 0.5 - abs(l - r) * lean) / aa + 0.5) * (1.0 - age));
  }
  float alpha = acc * param(6);
  return float4(fx_rgb(param(5)) * alpha, alpha);
}
