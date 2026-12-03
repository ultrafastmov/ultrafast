// u0 angle, u1 speed, u2 density, u3 length, u4 thickness, u5 strength, u6
// color, u7 spacing, u8 seed.
float4 shade(float2 w, float px) {
  float ang = radians(param(0));
  float speed = param(1), dens = param(2), len = max(param(3), 1.0), thick = param(4), cellw = max(param(7), 2.0);
  float t = time() + param(8) * 13.7;
  float aa = max(px, 0.35);
  float ca = cos(ang), sa = sin(ang);
  // Turned so streaks are upright, and fall along +y.
  float2 q = float2(ca * w.x - sa * w.y, sa * w.x + ca * w.y);
  float cellh = len * 2.6;
  float acc = 0.0;
  float col_i = floor(q.x / cellw);
  for (int dx = -1; dx <= 1; dx++) {
    float ci = col_i + float(dx) + param(8) * 4001.0;
    float spd = speed * (0.82 + 0.36 * fx_hash(ci, 1.0));
    float yy = q.y - t * spd - fx_hash(ci, 7.0) * 997.0;
    float ri = floor(yy / cellh);
    for (int dy = -1; dy <= 0; dy++) {
      float r = ri + float(dy);
      float2 id = float2(ci, r);
      if (fx_hash(id) > dens) continue;
      float x0 = (col_i + float(dx) + 0.15 + 0.7 * fx_hash(id + 31.0)) * cellw;
      float l = len * (0.55 + 0.45 * fx_hash(id + 57.0));
      float ly = yy - r * cellh - cellh * 0.5 * fx_hash(id + 73.0);
      float along = saturate(ly / l);
      float th = thick * (0.35 + 0.65 * along);
      float a = saturate((th * 0.5 - abs(q.x - x0)) / aa + 0.5) * saturate(min(ly, l - ly) / aa + 0.5);
      // Tails fade, so streaks read as drops on the move.
      acc = max(acc, a * (0.25 + 0.75 * along) * (0.6 + 0.4 * fx_hash(id + 91.0)));
    }
  }
  float alpha = acc * param(5);
  return float4(fx_rgb(param(6)) * alpha, alpha);
}
