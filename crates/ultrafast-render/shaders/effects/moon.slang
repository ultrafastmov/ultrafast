// u0 u1 center, u2 radius, u3 phase (0 full, 1 new), u4 tilt degrees, u5
// color, u6 halo strength, u7 strength.
float4 shade(float2 p, float px) {
  float r = param(2);
  float2 q = p - float2(param(0), param(1));
  float d = length(q);
  float far = r * 3.3 + 2.0;
  if (r <= 0.0 || d > far) return float4(0.0);
  float3 col = fx_rgb(param(5));
  float halo = param(6) * (0.1 * fx_in(d - r * 3.2, 2.0 + px) + 0.12 * fx_in(d - r * 1.95, 1.5 + px));
  float2 u = fx_turn(q, -radians(param(4))) / r;
  // The edge of the dark is half an ellipse across the disc.
  float ph = saturate(param(3));
  float edge = cos(ph * 3.14159265) * sqrt(max(1.0 - u.y * u.y, 0.0));
  float lit = ph >= 1.0 ? 0.0 : (ph <= 0.0 ? 1.0 : saturate((edge + u.x) * r / (px * 1.2) + 0.5));
  // Seas: flat and faint.
  float seas = smoothstep(0.25, 0.3, snoise(float3(u * 1.6, 4.2))) * 0.07;
  float a = fx_in(d - r, px * 1.2);
  float3 c = col * (1.0 - seas);
  float k = a * lerp(0.07, 1.0, lit);
  float4 outc = float4(c * k, k);
  outc = outc + float4(col * halo, halo) * (1.0 - k);
  return outc * param(7);
}
