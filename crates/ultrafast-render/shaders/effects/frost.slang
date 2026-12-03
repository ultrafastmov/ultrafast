// u0 how far it has grown 0..1, u1 reach px, u2 color, u3 strength, u4 seed.
float4 shade(float2 p, float px) {
  float2 s = size();
  float edge = min(min(p.x, s.x - p.x), min(p.y, s.y - p.y));
  // Corners freeze first.
  float2 c = min(p, s - p);
  float corner = length(c) * 0.75;
  float far = lerp(edge, min(edge, corner), 0.6);
  float grown = param(0) * param(1);
  if (param(0) <= 0.0 || far > grown * 1.7) return float4(0.0);
  // Needles: noise stretched along directions that differ from patch to patch.
  float2 q = p + param(4) * 977.0;
  float needles = 0.0;
  for (int i = 0; i < 3; i++) {
    float a = 0.6 + 1.05 * float(i) + 0.5 * snoise(float3(q * 0.0025, float(i) * 3.0));
    float2 r = fx_turn(q, a);
    float n = 1.0 - abs(snoise(float3(r.x * 0.006, r.y * 0.055, float(i) * 9.0)));
    needles = max(needles, pow(saturate(n), 6.0));
  }
  float depth = 1.0 - far / max(grown, 1.0) + 0.35 * snoise(float3(q * 0.008, 2.0)) * smoothstep(0.0, 0.3, far / max(grown, 1.0));
  float a = saturate(depth * 1.5 + needles * 0.75 - 0.45);
  // Three flat levels.
  float e = 0.03;
  a = 0.35 * smoothstep(0.12 - e, 0.12 + e, a) + 0.3 * smoothstep(0.42 - e, 0.42 + e, a) + 0.35 * smoothstep(0.74 - e, 0.74 + e, a);
  a *= param(3);
  return float4(fx_rgb(param(2)) * a, a);
}
