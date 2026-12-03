// Shared by the built-in effects (each is a shader of its own after this).
// Everything is in px of the space the effect is drawn in, and `px` is how
// many of those a texel covers, so a camera redraws an effect at its size.
float fx_hash(float2 p) {
  uint2 q = uint2(int2(floor(p)) + int2(1 << 20));
  uint h = q.x * 0x9E3779B9u ^ q.y * 0x85EBCA6Bu;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return float(h) / 4294967296.0;
}
float fx_hash(float a, float b) { return fx_hash(float2(a, b)); }
float2 fx_hash2(float2 p) { return float2(fx_hash(p), fx_hash(p + float2(157.0, 89.0))); }
// A color packed in one number: 0xRRGGBB.
float3 fx_rgb(float k) {
  // (Whole up to 2^24: half of one more would round.)
  int v = int(k);
  return srgb_to_linear(float3((v >> 16) & 255, (v >> 8) & 255, v & 255) / 255.0);
}
// Coverage of the inside of a distance, one texel soft.
float fx_in(float d, float px) { return saturate(0.5 - d / max(px, 1e-4)); }
float2 fx_turn(float2 p, float a) { float s = sin(a), c = cos(a); return float2(c * p.x - s * p.y, s * p.x + c * p.y); }
float fx_fbm(float3 p) { return snoise(p) * 0.6 + snoise(p * float3(2.1, 2.1, 1.3) + 7.3) * 0.3; }
// Outside a box: how far, 0 inside.
float fx_off(float2 p, float2 lo, float2 hi) { return length(max(max(lo - p, p - hi), 0.0)); }
