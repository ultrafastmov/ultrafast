// u0 strength, u1 density 0..1, u2 size, u3 twinkle, u4 turn (degrees) about
// u5 u6, u7 y below which they fade (0: none), u8 seed.
float4 shade(float2 p, float px) {
  float2 pole = float2(param(5), param(6));
  float2 sp = pole + fx_turn(p - pole, radians(param(4)));
  float low = param(7);
  float fade = low > 0.0 ? smoothstep(1.02, 0.55, p.y / low) : 1.0;
  if (fade <= 0.0) return float4(0.0);
  float t = time();
  float3 st = float3(0.0);
  for (int layer = 0; layer < 3; layer++) {
    float cell = layer == 0 ? 34.0 : (layer == 1 ? 70.0 : 150.0);
    float share = (layer == 0 ? 0.5 : (layer == 1 ? 0.55 : 0.7)) * param(1);
    float2 g = floor(sp / cell);
    for (int oy = -1; oy <= 1; oy++) for (int ox = -1; ox <= 1; ox++) {
      float2 at = g + float2(ox, oy);
      float2 id = at + float2(31.0 * float(layer) + param(8) * 271.0, param(8) * 97.0);
      if (fx_hash(id) > share) continue;
      float2 q = sp - (at + fx_hash2(id + 211.0)) * cell;
      float h = fx_hash(id + 42.0);
      float r = param(2) * (layer == 0 ? 0.7 + 0.8 * h : (layer == 1 ? 1.1 + 1.1 * h : 1.9 + 1.5 * h));
      float tw = 1.0 - param(3) * (0.5 - 0.5 * sin(t * (1.3 + 3.0 * fx_hash(id + 23.0)) + h * 40.0));
      float a = saturate((r - length(q)) / max(px * 1.3, 0.6) + 0.5) * tw;
      if (layer == 0) a *= 0.7;
      if (layer == 2) {
        float2 b = abs(q);
        float thin = 1.2 * param(2);
        float glint = saturate(1.0 - b.x / (r * 4.5)) * saturate(1.0 - b.y / thin) + saturate(1.0 - b.y / (r * 4.5)) * saturate(1.0 - b.x / thin);
        a = max(a, glint * 0.6 * tw);
      }
      float3 tint = srgb_to_linear(lerp(float3(1.0, 0.925, 0.84), float3(0.8, 0.84, 1.0), fx_hash(id + 55.0)));
      st = max(st, tint * a);
    }
  }
  st *= fade * param(0);
  return float4(st, saturate(max(st.r, max(st.g, st.b))));
}
