# ultrafast architecture

ultrafast is a GPU-native, realtime video composition engine. A video is a **live
document**: a procedural node graph that an agent edits while it renders. There
is no browser, no DOM, no Chromium. The engine owns the GPU directly.

Primary user: an agent. Every capability is reachable through a typed,
serializable document and a small set of edit operations. A human UI, if one
ever exists, is just another client of the same edit API.

## Goals, in priority order

1. **Anything visual is composable.** 2D, 3D, text, raster, vector paths,
   shaders, masks, video, particles. If a visual can be produced, it can be a
   node or a subgraph of nodes.
2. **Live editing without frame drops.** Parameter edits never recompile
   shaders or rebuild the graph. Structural edits recompile only the affected
   region of the plan.
3. **Extremely fast mixed-media rendering.** Persistent GPU state, zero-copy
   media paths, fused passes, no work for unused nodes.
4. **Correct pixels.** Linear-light compositing, premultiplied alpha, explicit
   color spaces on every image edge.
5. **Reconstruction.** Eventually: given a finished video, an agent produces a
   ultrafast document that re-renders it, every layer editable.

## Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Rust | Native speed, no GC pauses, safe concurrency for the edit/render split, good FFI to Metal/Vulkan/CUDA. |
| GPU, macOS | Metal via `objc2-metal` | Direct access to IOSurface, `CVMetalTextureCache`, VideoToolbox, memoryless attachments. |
| GPU, Linux and Windows | Vulkan via `ash` | Same kernel ABI through push descriptors; Slang emits SPIR-V. Runs on NVIDIA (Cloud Run L4, driver 580; GeForce on Linux, and on Windows in a build made from WSL2), on Mesa's lavapipe (CI runs every GPU test there) and on macOS through MoltenVK (`--features vulkan`). Memory is sub-allocated (gpu-allocator), big textures get dedicated memory, NVENC and NVDEC share buffers with CUDA. |
| Shaders | Slang → MSL + SPIR-V, compiled at runtime by libslang | One source for both backends. Kernels are generated at runtime (fusion, agent shaders), so the compiler is loaded in-process (`ultrafast-shaderc`) with a content-addressed disk cache. |
| Not used | wgpu, WebGPU, Skia-in-browser, Chromium | wgpu hides the native interop needed for zero-copy decode and explicit resource control. |

## Crates

```
crates/
  ultrafast-graph    document model: nodes, params, edges, stable ids, components, timing, edit ops, revisions
  ultrafast-geom     vector geometry and text on the CPU: paths, fonts, shaping, layout, measuring
  ultrafast-ops      op registry and param packing, built-in components, templates, JSON Schema, `check`
  ultrafast-framing  face-following clip camera: face tracks and shot boundaries to a per-frame crop
  ultrafast-gpu      thin GPU layer: Metal and Vulkan backends + copy instrumentation
  ultrafast-shaderc  runtime Slang compiler (MSL / SPIR-V) with disk cache
  ultrafast-media    decode (VideoToolbox, NVDEC, ffmpeg) and encode (VideoToolbox, NVENC); audio, beats, OCR, voices
  ultrafast-render   op library (Slang), expansion, plan compiler, codegen, kernel cache, executor; 3D, particles, review
  ultrafast-live     live sessions (preview window, JSON-lines edit server, snapshots), export, estimate, record
  ultrafast-recon    reconstruction: probe, compare, fit, OCR, plates, layer decomposition
  ultrafast-service  the v1 HTTP render service behind `ultrafast serve`
  ultrafast-mcp      MCP tools: the stdio server (`ultrafast mcp`) and Streamable HTTP at /mcp
  ultrafast-cli      `ultrafast` (and `uf`) binary: every command, from render and export to live, mcp and serve
```

Dependencies only flow downward: `cli → {service, mcp, recon} → live → render →
{ops, geom, framing, media, gpu, shaderc, graph}`. `graph`, `ops`, `geom` and `framing`
have no GPU dependency, so documents can be validated, checked, diffed, edited and laid
out anywhere.

## The document

A document is a set of nodes keyed by stable string ids, plus an output node.

```json
{
  "version": 1,
  "format": { "width": 1920, "height": 1080, "fps": 60, "duration": 5.0 },
  "output": "comp",
  "nodes": {
    "bg":   { "op": "gradient", "params": { "a": [0.05,0.05,0.1,1], "b": [0.2,0.1,0.4,1] } },
    "disc": { "op": "shape",    "params": { "kind": "circle", "center": [960,540], "size": [300,300], "color": [1,0.4,0.1,1] } },
    "comp": { "op": "over",     "inputs": { "fg": "disc", "bg": "bg" } }
  }
}
```

- **Params** are typed values: number, vec2/3/4, color, text, enum, bool or a
  list of numbers. A numeric param can instead change with time: an
  **animation curve** (keyframes with easing, optionally repeating or
  ping-ponging), `wiggle`, `oscillate`, an expression of `t`, or the
  soundtrack's loudness in a band. Any param can be animated without changing
  node type. A key is `{"t": 0.3, "v": [120, 380], "ease": "out_expo"}`, or
  the same written short as `[0.3, [120, 380], "out_expo"]`.
- **Inputs** are named image ports referencing other node ids. An `over`
  also takes a list, its layers bottom first (`"inputs": ["bg", "disc",
  "title"]`): flattening turns it into the chain of two-input `over`s it
  stands for, each with the node's params and timing, so it renders as that
  chain would. A list reads as the ports `in0`, `in1`, ... and an `over`
  writes it back as the list.
- **Components** are reusable subgraphs with their own params and inputs; a
  node whose `op` names one is an instance.
- **Timing**: any node can have a window (`in` / `out`) and a local clock
  (`offset`, `speed`, `loop`). The clock is for the node's own params: a
  plain node's inputs keep theirs, while a component's instance passes its
  clock to every node inside. Outside its window a composite passes its
  destination through and an effect its source; a generator goes
  transparent, so a layer outside its window leaves what is under it alone.
- **Cues**: a time (a key's, a window's, an `at`) may be a moment of the
  narration, `"@s02/fire"`. Flattening turns it into seconds on the clock of
  the node it is in.
- **Items**: a node may hold an ordered list (`items`); each entry may name
  nodes and has params of its own.
- Ids are stable and human-meaningful so an agent can address `disc.center`
  directly.

### Edit operations

All mutation goes through `Edit`, which is serializable and batchable:

`set_param`, `remove_param`, `add_node`, `add_layer` (a node laid over the
current output), `remove_node`, `connect`, `disconnect`, `set_inputs` (all of
a node's inputs, an `over`'s layers as a list), `set_output`, `set_format`,
`set_timing`, `set_items`, `add_item`, `set_item`, `remove_item`,
`move_item`, `set_cues`, `set_mix`, `set_component`.

Each applied batch bumps a document **revision** and produces a `Change` set
classified as:

- **Param-only**: the plan is reused as is. New values land in the per-node
  uniform slot on the next frame. No shader or pipeline work.
- **Structural**: the plan is recompiled. Pipelines are cached by
  `(kernel, pixel format, variant)`, so recompiling a plan almost never compiles
  a shader; it re-sequences passes and reassigns pooled textures.

The editor side (agent, socket, file watcher) and the render side communicate
through a lock-free edit queue drained once per frame, so an edit is visible on
the next frame and never waits behind long media queues.

## From graph to frames

```
Document ──plan (on structure change)──▶ Plan: groups of fused nodes
                                           │
             ┌─────────────────────────────┴───────────────────┐
             ▼                                                 ▼
   codegen: one Slang kernel per group        executor (every frame): pack params,
   → background compile → kernel cache        skip unchanged static groups, dispatch
```

### Expansion

Before planning, each new revision of the document is expanded into a flat
graph of the 40 ops in the table below (planning still happens only when the
result's structure changes):

1. Ops that build their content from params become ordinary nodes: `block`
   (title cards, lower thirds, stats, end cards and more, laid out for the
   frame), `code` (highlighted source in a panel), `stack` (children placed
   by their measured bounds), `raymarch`, `transition`, `captions` (from
   word timings), `clip_camera` (face tracks from the footage when it has
   none), and `svg` and `lottie` (files imported once, and again when they
   change). A component holding such ops gets a copy per instance first, so
   they expand wherever it is used.
2. Components, the document's own and the 21 built-in ones (`drop_shadow`,
   `glow`, `grade`, `film_look` and the rest), are flattened into the graph
   with their params filled in; timings chain from the outermost instance to
   each node.
3. Params driven by the soundtrack become keyframes, 60 a second.
4. In films with many vector layers, whole scenes of them become one node
   each (see Canvases).
5. A `transform` over a composite is copied down onto the composite's layers
   (T(over(a, b)) = over(T(a), T(b)), and likewise for blends, masks and
   color ops), so a camera zooming over a scene keeps its type and vectors
   sharp. It goes through `crop` (the moved layers, masked by the moved crop),
   `wave` and `displace` (which read the moved layers through the inverse of
   the transform) and a `blur` under 3 px or one that changes (of the moved
   layers, its radius scaled). Wider blurs (which hide that they were
   resampled), `twirl`, `tile`, `corner_pin`, shaders that read a layer, 3D,
   footage and other images stop the descent and keep the transform over
   them. What a camera or warp then reads outside the frame is drawn there:
   such a group renders that region instead of the frame.

### Ops

Image ops are functions in one Slang library (`crates/ultrafast-render/shaders/lib.slang`)
with a fixed-size param block; 3D and particles draw through graphics pipelines
(`lib3d.slang`, `particles.slang`). Each of the 40 has one of these forms:

| Form | Signature | Ops |
|---|---|---|
| generator | `float4 g_op(Ctx, o)` | solid, gradient, shape, noise, checker |
| resource generator | `float4 g_op(Ctx, o, Texture)` | image, video |
| map | `float4 f_op(Ctx, inputs..., o)` | over, blend (19 modes), composite, mask, mix, adjust, levels, color_matrix, lut, invert, tint, threshold, crop, opacity |
| warp | `Ctx w_op(Ctx, o)` | transform, corner_pin, wave, twirl, tile |
| displace | `map` at ctx, then `source` at the displaced ctx | displace |
| barrier | multi-tap kernel over textures | blur |
| raster | vector geometry → GPU coverage rasterizer | path (SVG data, presets, stroke, dash, trim, morph), text |
| custom | agent-written Slang `float4 shade(float2 pos, float px)` | shader |
| object | scene data, not an image | mesh, light, camera; audio (mixed into exports) |
| 3D | a graphics pipeline over the connected objects | render3d |
| particles | closed-form particle state, drawn as instanced sprites | particles, swarm |
| simulation | stepped once per frame on its own state textures | fluid, feedback |

`Ctx` carries the sample position and the size of one output pixel in that
space, so antialiasing stays one output pixel wide under any warp.

Particles are a closed-form function of (seed, index, time), so any frame
renders in any order. A simulation's frame F is what stepping it once per
frame from the start produces: exports are exact, seeks resume from the
nearest checkpoint and re-simulate the frames in between, and in the live
player an edit keeps the running state, so the simulation reacts instead of
restarting.

### Planning and fusion

1. Walk back from the output; unreachable nodes are never planned
   (dead-node elimination).
2. Schedule heaviest-input-first (Sethi-Ullman) to keep few textures alive.
3. Decide which nodes must be **materialized** as textures: the output;
   nodes with several consumers; blurs, 3D renders, particles, simulations
   and rasters (with the transforms they absorb); the images that blurs,
   custom shaders, meshes, particles and simulations read; and heavy static
   subtrees feeding animated consumers (so they are cached instead of
   re-evaluated every frame), except under a warp, which evaluates them where
   it puts each pixel. Under motion blur, so is the image every
   moving layer reaches (below). A kernel binds at most 16 textures, so a
   subtree that would bring in more is split at its heaviest child.
4. Every materialized node roots a **group**: itself plus all inlinable
   upstream nodes. Each group is one generated kernel. Warps compose
   analytically: a shape under a transform is evaluated at the transformed
   position, not rasterized and resampled. A stack of N animated layers over a
   background is one dispatch with zero intermediate textures.
5. Texture slots are assigned by lifetime; static group outputs keep dedicated
   slots and are reused across frames until their params or inputs change.

The plan is keyed by a **structure signature**: ops, wiring, kernel variants
(gradient kind, shader code, image source) and which params are animated.
Param values are not part of it, so param edits never replan or recompile.

### Motion blur

`format.motion_blur` (`samples`; `shutter` in frames, 0.5 being a 180°
shutter; optionally `max_samples`) makes each output frame the average of
renders spread over the shutter, centered on the frame time. Only what moves
is sampled:

- Each frame, the renderer finds the plan nodes whose image moves over the
  shutter: params animating to other values, particles and simulations.
  Timing windows are judged once, at the frame's own time, and every sample
  shares them: a cut falls between two frames, so the first frame of a shot
  never holds the shot before it. Changes that move nothing on screen (colors,
  opacities, grades; a transform or shape moving under 1.5 px) count as
  still, and time-driven content holds at the frame's time: footage and
  image-sequence frames (a camera already blurred them) and shader clocks,
  unless a shader sets `motion_blur: true`.
- Groups that read nothing moving run once, at the frame time. Groups
  holding a moving layer run once per sample, chained to the moving groups
  they read; a group that reads them and holds nothing moving runs once, on
  their average, so each layer blurs on its own, as in a compositor. A
  composite reading many moving layers (8 or more: a camera move, which is
  pushed down onto every vector layer) is sampled with them instead: an
  average per layer would hold a texture per layer through the frame, and
  the average of the whole picture is exact where layers cross. The
  finishing looks after the image every moving layer reaches (color, blurs
  and glows, shaders, overlays) run once on the blurred result, as on a
  camera's exposure. A frame where nothing moves renders once.
- An average lasts until the frame is done, and so does a texture of its own
  for a group that runs once and is read by sampled ones. A frame holds 16 of
  them at most, whatever its size (a camera over a crowd would hold one for
  each moving part: hundreds of frame-sized textures, more than a GPU has at
  4K, however few the samples). Past that, what reads the averages is
  sampled too (composites, stacks, blurs), a step nearer the output each
  time, then what is held for sampled groups; at the end only the output is
  averaged, and the frame needs about the memory it needs without motion
  blur, taking longer. Groups that don't run this frame hold nothing up.
- With `max_samples`, a frame takes one sample per 2 px its fastest layer
  moves (in output texels), never fewer than `samples`, so a whip pan blurs
  smoothly while slow frames stay cheap. Motion blur is on only with
  `samples` 2 or more: one sample is the frame drawn once, whatever
  `max_samples` says (`uf check` warns of it).
- Particles drawn once smear along their paths over the shutter. A 3D scene
  renders again only after about 1.5 px of motion; samples in between reuse
  its last render. Simulations step on the first sample.
- The live player turns motion blur off while it plays or scrubs (one render
  a frame) and back on when it stops, so a paused frame shows what the
  export will. Export quality levels set the sample count (see Media).

### Vector paths and text

Paths and text are flattened on the CPU (kurbo; tolerance 0.1 px) into line
segments and rasterized on the GPU with **exact area coverage** (the font-rs
accumulation algorithm): one thread per segment deposits signed area into a
fixed-point accumulator with integer atomics, then one threadgroup per row
prefix-sums it into coverage. Fill rules: nonzero, even-odd.

- Text (`ultrafast-geom`): fonts by family from the system, from the faces
  bundled into ultrafast (Geist, Geist Mono, Instrument Serif, Fraunces,
  Unbounded), from CSS's generic families mapped to faces the machine has, or
  from Google Fonts, fetched once into a per-user cache (`ULTRAFAST_OFFLINE=1`
  turns fetching off); or a font file by path. All the fonts a document names
  are looked up before any text is set, its files first, so every worker of an
  export finds the same ones; a family that isn't installed is taken from a
  file the document names for other text, where that has the weight. rustybuzz
  shaping (kerning, ligatures, features, variable axes), stand-in faces for
  scripts a font lacks, right-to-left text, color emoji, Unicode line breaking,
  alignment, inline markup (`*emphasis*`, `[words]{color=… weight=…}`),
  per-glyph reveal with offset (typewriter / fade-up). Per-glyph opacity works
  because the accumulator is linear in each contour's weight.
- Caches: shaped lines (by font, text, features), glyph outlines (by face,
  glyph and variation instance) and color glyph bitmaps are LRU caches
  bounded by entry count. Built geometry is kept per node, keyed by a hash
  of params, absorbed transforms and time; geometry that only moves, turns
  or shrinks is mapped instead of built again. Color glyphs (emoji bitmaps)
  share one atlas texture, started over when full. Static text costs
  nothing per frame.
- `transform` nodes stacked directly on a path or text are absorbed into the
  geometry, so scaled-up text stays sharp instead of being resampled
  (transforms over composites are pushed down onto their layers first; see
  Expansion).
- Raster outputs are **placed textures** sized to the geometry bounds (in
  64 px buckets), not frame-sized. Every kernel input carries a frame origin,
  so consumers sample them transparently.
- A layer is drawn only as far as something reads it (`reach.rs`, worked out
  each frame from the output back). A shader that reads layers may look
  anywhere around where it is itself drawn, so what it reads is drawn around
  there too, wherever a camera over the shader puts that.
- A layer that more than 8 transforms show at once is drawn once for all of
  them, as finely as the one that shows it biggest needs (in steps of a fifth,
  at most four frames of texels), and sampled by each. So are copies and
  particles.

### Canvases

Drawn one by one, every vector layer takes commands and a texture of its own,
and one that moves takes them again at every sample of the motion blur. In an
illustrated shot of thousands of paths the GPU then waits for the thread that
writes them. So a film with 128 paths and texts or more has whole scenes drawn
as one node each, a **canvas** (`canvas/`), by kernels that paint the picture
tile by tile, all of a frame's samples at once. Films with fewer paths are as
fast drawn one by one, and are.

- **What is on one** (`canvas::take`): trees of paths, texts, solids,
  gradients, shapes, noise and checkers, blurs of a single path, and what joins
  them: transforms, `over`, `composite`, `blend`, `mask`, `mix`, `opacity`,
  color ops, `crop`, `corner_pin` (always on, of one part of its source),
  timings, flat light and textures. Anything else (footage, images, 3D,
  particles, shaders, warps, a blur of several layers) stays a node of its own,
  and a canvas shows its picture where the transforms over it put that. So do a
  film's finishing looks and what lies under its lowest path, which are drawn
  once a frame anyway. A scene that something else needs as a picture (a shot,
  for its glow) is a canvas of its own, and one that shows it as well (the film)
  shows that picture. Each canvas inherits the timing of the original shot
  before any of its layers are replaced. Groups may be up to 180 deep in one
  another. Of those that are faded, masked or changed as one, and not just laid
  over what is below them, a canvas holds 31, each in the one before, and a
  picture of what is deeper.
- **On the CPU, each frame** (`canvas/eval.rs`): where every layer is at the
  shutter's start, middle and end, and from those at each sample; which of them
  show where the canvas is read (nothing else is drawn), and in which part of
  the picture all that they are in does (`show` in `canvas/paint.rs`: a mask
  that covers a corner leaves the rest of what it masks out of the work); their
  outlines as lines, kept for as long as they don't change, at as many sizes as
  shapes have them (the figures of a crowd share theirs, each at a size of its
  own); their paints and light. A stroke that changes, or is long, is cut from
  the line it goes along, once for all these instants (`stroke.rs` in
  `ultrafast-geom`), and an outline that is mostly off the frame (a map of the
  world, close up) only where it is seen. What moves less than half a texel is
  drawn at the frame's time only, and samples in which a layer is all but in
  the same place share it. Layers that a camera takes along as one are painted
  once and put where they are at each sample, where that is less work
  (`canvas/eval/plates.rs`); so is a picture on a canvas that goes no farther
  than its texture holds (`carry.rs`). Those are read by a curve through their
  texels, which keeps them sharp. A blur of a scene cut at the frame's edge
  stays in frame coordinates even when all its layers move together. When a
  few layers move over a single scene, the canvas can average that scene
  before adding the layers. This lets the scene and its glow share one
  picture. A canvas on which all of this comes to the
  same as in the last frame (its camera stands still, say) is not drawn again.
  Other threads help where there is much of it (`helpers.rs`): with the
  outlines, and by looking at the large canvases of a frame side by side.
- **On the GPU** (`shaders/canvas*.slang`, `canvas/painter.rs`): `canvas_lines`
  puts each line of an outline where it is at a sample, cuts it at the edges of
  tiles of 16 x 16 texels and hangs the pieces on those tiles. `canvas_rows`
  adds up how often the outline winds around each tile and marks where each
  layer may show. `canvas_tiles` goes through a tile's layers from the top
  down, for each sample, until something opaque fills it, and writes down the
  steps to paint it in; `canvas_masks` works out how much of each texel the
  shapes in them cover, exactly, as the path rasterizer does; `canvas_draw`
  goes through the steps and writes the average of the samples. What it keeps
  for each texel decides how many tiles it works on at once, so there are
  twelve of it, and each tile goes to the smallest that will do. A tile that
  needs more than any of them keeps (more than 14 things drawn aside, each in
  the one before) is painted by `canvas_paint`, which has no limit and goes
  through the layers for every texel: that takes many times as long, so
  `tests/canvas.rs` counts the tiles it gets. What is added up on several
  threads is added up in whole numbers, so a frame comes out the same whoever
  draws it, and whatever they drew before.
- **When it can't be.** A canvas that shows pictures which change at every
  sample is drawn from all of them at once, or, without room for that, a sample
  at a time. A scene the GPU has no room for in one go, or with more in it than
  the kernels count, is drawn layer by layer, by the same renderer. So is a
  film with a limb (see Flat light) that is lit on several canvases. Canvases
  take kernels with 256 threads in a group and 32 KB between them, and a GPU of
  its own: one that is part of a processor never draws them, Apple's aside.
  Before the first one on a GPU, a process of its own draws a small scene with
  a bit of everything both ways (a driver may crash over large kernels), and
  what comes of it is kept in the cache directory (`canvases/`) until the
  driver or the kernels change. If it comes out wrong, or the GPU gives up on a
  canvas later (the command then starts again by itself), films are drawn layer
  by layer on that GPU, and a line on stderr says so.
- `ULTRAFAST_CANVAS=0` draws everything layer by layer, and `1` all that can be
  on canvases, few layers or many (`draw_all_on_canvases` for a program of your
  own). `ULTRAFAST_DEBUG_CANVAS=1` prints what each canvas of a
  frame holds, and whether it is as it was.

### Flat light

A `toon` node lights every path and shape under it: a base tone, a lit edge
toward the light and a shaded edge away from it. The node draws nothing. Like
a camera's transform, its light travels down to the paths (`light.rs`, before
transforms are pushed down):

- Each path is marked with its light and with the transforms between them. A
  joint under the light turns the shape and not the light; a camera over the
  light moves both. The nearest light wins. A layer seen lit and unlit is
  copied.
- A lit path's coverage stays in the accumulator (`k_toon_cover`). `k_toon`
  then looks it up a little toward and away from the light: where the neighbor
  toward the light is outside the shape, the pixel is lit. One raster and one
  texture per shape, and a point light's direction is worked out per pixel, so
  many shapes in one path each face it.
- Paths with the same `limb` name cut their edges from one outline, the union
  of them all (a second plane of the accumulator), so joints show no seams.
- The light is read at the frame's own time, not per motion-blur sample: a
  flickering light does not redraw a still layer six times.
- A thin shape narrows its shade and keeps its lit edge.

Around it:

- `relight` fades a group toward a color, in sRGB as the moods mix. It works
  pixel by pixel, so cameras and lights pass through it to the shapes.
- `light_pool` and `cast_shadow` stand for a few other nodes (`looks.rs`):
  a pool is a stepped gradient, squashed, as the matte of the light's color;
  a shadow is the source's outline in one color, flipped and skewed away from
  the light. Settings that need maths become computed params. Only the paint
  carries the time window: outside it nothing shows, and nothing is passed
  through.
- A gradient's `steps` are flat bands with edges one pixel wide, whatever
  zooms it.

### Textures, fills and rough edges

A path's `texture` is painted with it (`texture.rs`, `textures.slang`): the
pass that paints a lit path also works out the marks, in the shape's own
space, so a textured path costs one raster and one texture. An unlit one is
painted by the same pass, with no light. `fill`, `feather` and an outline
(`stroke_color`) stand for a few other nodes. `rough` moves the outline by a
smooth random field fixed in the shape's space, before it is flattened, so
shapes that share an edge stay joined.

### Particles

A particle's state is worked out from its seed, number and the time, so any
frame renders in any order. It keeps the place and throw its emitter had when
it was born. Transforms over particles are applied to them as they are drawn
(as to paths), so a zoom draws each at its final size. Under motion blur each
blurs itself along its path in the frame, the camera's move included, whether
or not anything else moves. `ground` is solved for each particle, so a bounce
or a splash needs no memory between frames.

### Effects

Skies, weather, fire and water (`effects/`, one file a group) are mostly one
shader node each, reading nothing, so cameras and `fill` redraw them at their
size. A table says what each shader's numbers are; colors are packed into one
number each. Embers, splashes, drips and breath are particles, lightning is
paths. All are functions of time, under way at time 0.

### Crowds

`instances` stamps one layer many times (`instances.rs`, on the flattened
document, before light and transforms travel down). One still path becomes one
path that holds every copy. Anything else is drawn into a sheet: the layer at
a few moments, and mirrored, side by side in one picture, each moved and
scaled by a transform, so its paths are drawn sharp at the size copies appear.
The particle pass stamps copies from the sheet. The sheet grows in steps as
cameras close in, and holds fewer moments when they don't fit. A mirrored copy
has a picture of its own, so light on it comes from the same side.

### Figures

A `rig` is a list of bones and poses (`ultrafast-graph/src/rig.rs`, no drawing
in it). The whole figure is worked out once a moment: poses and turns add up,
each bone is carried by its parent, and what reaches is bent to its point. A
bone becomes one transform over its art, the figure one more over all of them.

- A step goes by the distance travelled, not by a clock. A foot on the ground
  goes back exactly as the body goes forward, so it stays where it landed. The
  body sinks as far as the legs need to reach, and rises only while no foot is
  down. A figure that slows down puts its feet together.
- What follows late (`lag`) compares the figure now and a moment ago: no
  memory between frames.
- A param that follows a voice is turned into keys before the figure is worked
  out.

### Flat 3D

A `camera` may have no perspective (`flat3d.rs`): `view` names a usual side,
`height` is how much it shows. `render3d` with `shading: toon` gives each face
one of three flat tones by its angle to the first light, from the same moods
as `toon`, so drawn figures and buildings match; shadows are flat, and their
edges are made hard from a finer shadow map. A mesh's `items` are blocks
merged into one mesh; each vertex names its block's color in a list of them,
and blocks that move are built again for the frame. `pin3d` is a transform
worked out from the scene's camera.

A pinned person is hidden by what stands in front of them. The pin makes a
second, small `render3d` of the same scene that keeps only what is on the
camera's side of an upright plane through the pinned point and above the ground
there, and lays it `atop` the person: only where the person is. It goes through
the same pass with the same sampling, so its edges are the building's own.

That second drawing goes only as far as the person does (measured on the CPU)
and shares the frame's shadow map, so it costs the GPU little. The CPU does
more: for each person it draws every mesh of the scene again, and with motion
blur once for each moment the scene is drawn at. With many people and many
meshes that adds up. A town made as one mesh with `items` is one draw each time,
and `"behind": false` turns hiding off for a person.

### Things that touch

A `snap` is a list of points stuck to points (`ultrafast-graph/src/snap.rs`:
what a line says, and which line counts at a moment). It works in two steps
(`ultrafast-render/src/snap/`):

1. `prepare`, on the document: what each line moves is given numbers that are
   not known yet. A drawing gets a transform over it, an arm or leg a place to
   reach, a param its value, a camera its look.
2. `attach`, on the document laid out: every layer, camera, bone and clock is
   known now. It finds the transforms each end is seen through, down from where
   the two part. Those, multiplied, are the numbers.

- What is stuck is drawn as if it stood right beside what it is stuck to, at
  that depth. A camera over both changes nothing, so one scene can have many.
- Nothing is kept from one moment to the next: each sample of a blurred frame
  is worked out again. Which line counts is the frame's, so a pick-up never
  blends two places. How far something is on its way there is the moment's:
  a frame opens before the line it shows begins, and until then what goes
  there is still on its way.
- It keeps the size it had when it was taken, then grows and shrinks with where
  it is stuck. Let go, it stays at the depth where it was left.
- A bone is asked for by itself (`Rig::bone_at`): a cup in one hand can be
  reached by the other. What waits for itself stops, and `check` names it.
- A line goes into the shot or group of what it moves, and is on that clock. Its
  other end may be there or further in; when it is around that, or in another,
  `check` says where. A shot without that end, when another shows both, leaves
  the line out.
- Of two places its other end is shown in, the one in more of the same pictures
  counts (layers laid over one another are one picture). Of those that share as
  many it is one that is seen while the line counts, and of those the one drawn
  on top. `check` says when there is another.
- What a figure does goes with it into every shot. Where a shot has no such
  thing and another has, that is an error only if a frame shows the figure move
  for it (`snap/acts.rs` compares its poses with the thing in two places).

`check` works the same points out without a GPU (`snap/check.rs`): how far apart
they are in px of the frame, for each frame they are seen in. A `touch` list
moves nothing and is only looked at.

### Scenes and cameras

A `scene2d` lists flat layers at different depths; a `camera2d` looks at one
(`camera2d.rs`). Each camera becomes one transform per layer, and the layers
laid over one another:

- A layer at depth `p` is seen from `home + p (look - home)` and zoomed by
  `zoom` to the power `p`. The camera is worked out once a moment, for all its
  layers (a computed param). `zoom` keys move by ratio.
- A transform is pushed down to what a layer draws, so paths stay sharp and
  shaders follow. Two cameras on one scene each draw it at their own size.
- `toon` and `relight` nodes between camera and scene are put on each layer:
  a light is then in the scene's space.
- A layer at depth 0 has no transform: it is fixed to the screen.

### Shots

A `sequence` plays a list of shots, and a `group` puts part of a picture on a
clock of its own (`ultrafast-graph/src/sequence.rs`). What a shot shows, with
everything under it, becomes a component, and the shot an instance of it that
starts at 0: moving a shot moves all of it, its `sounds` too. The instances
are laid over one another in windows on whole frames.
What is made for an item (a shot, a camera's layer, a bone) is called `node/item`,
and what is made for the node itself `node/__name`, so an item may have any name
(`names_apart`).

- This comes before every other expansion and uses no GPU. The renderer, the
  sound mixer, `check` and resumed exports see the same shots.
- A shot's word cues are read here, on its own clock.
- Windows open and close a millionth of a second early, so a frame's time
  worked out through several clocks is never just short of its cut.
- A resumed export keys each shot's component by itself, without its sounds:
  changing one shot renders that shot again.
- A film longer than 20 s is drawn from windows of 20 s on its own clock
  (`Document::window`, `Renderer::window_at`): a frame plans and holds only
  the shots of its outermost sequences that show in its window (and the shot a
  transition turns from), with what they read, so what a frame takes in time
  and memory comes to those shots, however long the film is. A frame always
  comes from its own window, however the renderer got to it, and a window
  begins as another film would (what was kept for the last one goes);
  `check` lays the film out a window at a time too, up to four of them side by
  side, and plans each: all it says comes from that one time
  (`Renderer::check` in `layouts.rs`).

### Sound levels

A document's `mix` names buses (`voice`, `music`, ...) that `audio` nodes join
(`ultrafast-live/src/master.rs`). The whole film is measured once, in order:
each bus to its loudness, the gain of buses that dip under others, the film to
its loudness, then a limiter. Loudness is BS.1770-4, peaks are true peaks
(`ultrafast-media/src/loudness.rs`). A part exported alone uses the same gains
as the whole. A document without a `mix` sounds as it always did.

### Bounds

Every group tracks where its output can be non-transparent (computed on the
CPU each frame from params: shapes, images, crops, masks, transforms,
rasters). Two things use it:

- **Guards**: `over`/`blend` in a fused kernel evaluate their fg subtree only
  inside its bounds; elsewhere bg passes through. A 120-layer animated stack
  costs per pixel only what overlaps that pixel.
- **Regions**: blurs process only their source's bounds plus 3 sigma, at
  1/2..1/8 resolution for large radii (band-limited anyway), into placed
  textures. An animated glow costs its area, not the frame.

### Kernel tiers

- **Tier 0**: one kernel per op plus utility kernels, generated from the same
  library. The live player and the render service compile them all at
  startup; a command that renders and exits (an export, a frame) compiles
  only the utility kernels up front, and an op's kernel when something
  first needs it.
- **Fused**: one kernel per group, keyed by the hash of its generated code and
  compiled on a background thread. Identical structures share kernels across
  plans, documents and runs (disk cache).
- In **live** mode, a group whose fused kernel is still compiling runs as a
  chain of tier-0 kernels for those frames, so structural edits never stall.
  In **exact** mode (export) the renderer waits, so output is deterministic.
  (`Renderer::set_wait_for_fused(false)` runs exact renders op by op
  meanwhile too: the same image to within half-float rounding; groups with
  a custom shader still wait.) `ultrafast warm` compiles and caches every
  kernel and pipeline a set of documents needs ahead of time.
- A kernel that fails to compile (for example an agent shader with a typo)
  renders transparent and surfaces a per-node diagnostic; the rest of the
  composition keeps rendering.

## Resources and lifetimes

- **Texture pool**: keyed by `(width, height, format, usage)`. Intermediates are
  leased per frame and returned; the pool is bounded and trims LRU entries. A
  size that nothing has asked for in eight frames goes, too: what grows needs
  another in every frame, and none of them again.
- **Pipeline cache**: keyed by kernel id + format; built once per process.
  On Vulkan each pipeline the driver compiles is stored in a file of its own
  under `$ULTRAFAST_CACHE_DIR/pipelines/<driver UUID>` (else the user's cache
  directory), so later processes load it instead of compiling it, read only
  what they use, and never merge concurrent writes. NVIDIA's driver puts the
  same 2 MiB into nearly every pipeline's data, next to some 70 KB of its
  own; such a block is kept once, in `blocks/`.
  Stored kernels and pipelines are kept within 4 GB, some 250 long films'
  worth. Those used in the last seven days stay beyond that, up to 20 GB in
  all, so that nobody has films they work on compiled again and again.
  `ULTRAFAST_KERNEL_CACHE_GB` sets one limit for all of them, used recently
  or not (0: none). A process that adds to them looks at most once an hour,
  in the background, and removes what was used longest ago, pipelines as
  0.6.1 and older kept them (2 MB each) before all else. What is removed while
  it is still needed is only compiled once more. Use is noted as a file's time
  of change: when it was last read says little, as a backup reads them all.
  `$ULTRAFAST_SHARED_CACHE_DIR` adds a directory that machines with the same
  driver share (read on a local miss, written after a compile; nothing is
  ever removed there), and
  `ULTRAFAST_PIPELINE_CACHE=0` turns caching off. Metal relies on the
  system's shader cache.
- **Warm renderers**: `Renderer::release_document` drops a document's plan,
  slots, raster textures, decoders, images, simulations and built parts and
  keeps kernels, pipelines and fonts, so a service rendering one document
  after another returns to its baseline memory between them.
- **Param arena**: one shared buffer per frame in flight (3), bump-allocated
  per dispatch, continuing in an overflow buffer when a frame uploads more
  (zooming type under motion blur). No per-node allocations; frames in flight
  never stall unless the GPU is 3 frames behind.
- **Command lists**: every command says what it reads and writes, and gets a
  step after all that wrote what it reads and all that used what it writes.
  The GPU gets a frame step by step and works on the commands of a step at the
  same time: the hundreds of small pictures of a frame (every kind of plant in
  a field) are drawn side by side. So that one needn't wait for memory that
  another works in, each has a place of its own in the buffers kernels work
  in, and a texture used before in the frame is drawn into again only once
  enough of them lie there: up to 32 MB of each, less where little is free,
  and none in what `uf estimate` says a film needs. A buffer of 128 MB or more
  that a frame needs larger goes, once the frames in flight are done with it,
  before that one comes. Nothing a frame shows depends on it:
  `ULTRAFAST_ORDER=in-turn` runs one command after the other, to compare (as on
  Macs without a GPU of Apple's own), and `backwards` records those of a step
  the last one first, for tests. What new textures need first (their layout,
  their upload) isn't part of a list: it goes ahead of whatever is submitted
  next, so they are ready for any of several threads that share a `Device`.
- **Group slots**: a plan can name thousands of frame-sized outputs (the
  flagship: 2,089, 32 GiB at 1080p half float). A slot gets a texture the
  first time a live group needs it; slots and kept raster textures share a
  budget (a third of GPU memory, split between the renderers of a parallel
  export; `ULTRAFAST_SLOT_BUDGET_MB` overrides it, in MiB), and the ones no frame
  needed lately are given back first, dropping their groups' caches. The same
  happens whenever less than a sixteenth of the GPU is free, whoever holds the
  rest (VK_EXT_memory_budget counts other programs). Layers faded out
  entirely are not drawn.
  Within a frame, a vector layer's, blur's or off-frame composite's texture
  goes back to the pool as soon as the last group reading it (or reading what
  shows it as it is) has run, when it is drawn anew each frame (it moved) or
  the kept textures are past the budget; later groups draw into it. A camera
  close on a crowd then holds a few of its parts' textures at a time rather
  than all of them to the frame's end (a camera low past a crowd's legs at 4K:
  from more than a 32 GB card has to 14 GiB). What a frame gave back that way
  is kept for the next frame past the pool's cap, so the next one draws into
  the same textures rather than making them again while the frames in flight
  still hold the old ones; one a whole frame went by without goes.
  The pool's free lists are capped in bytes. A raster covers its layer's
  bounds only as far past the frame as anything reading it looks, worked
  out each frame from its readers: nothing for composites (they draw into
  frame-sized slots), a blur's radius, the area a camera maps into the
  frame, what a transition's kind moves (only while it runs). Agent
  shaders, meshes, sprites, simulations and other warps may look anywhere,
  so layers they read keep up to a frame on every side (nine frames of
  texture). `ULTRAFAST_NO_FRAMED` draws every layer that far, to compare.
  Raster textures are reused
  while geometry fits and grow with headroom, so zooming type does not
  allocate per frame. `ULTRAFAST_DEBUG_MEM=N` prints where memory goes on the first
  frame and every Nth after it.
- **Running out of GPU memory** is an error, never a panic: allocations return
  `GpuError::OutOfMemory`. A frame that runs out lets go of everything kept
  from earlier frames and is recorded again; if it still doesn't fit, the
  error names the layer being drawn. What an abandoned command list had
  recorded is submitted, so caches stay truthful. Memory blocks start at
  32 MiB and an allocation that finds no room for a block takes memory of its
  own size.
- **Text and geometry caches**: see Vector paths and text. Outlines are
  rasterized at the size they are drawn, and the raster kept while its
  geometry and paint stay the same, rather than kept as atlas pages; only
  color glyph bitmaps live in an atlas.
- **Explicit lifetimes**: GPU objects are owned by caches or pools, never by
  nodes. Removing a node releases nothing immediately; the pool trims on its own
  schedule, so edits never stall on deallocation.

## Copy instrumentation

Every CPU↔GPU transfer goes through `ultrafast-gpu`, which counts calls and
bytes per direction (uploads, readbacks). The param bytes bound with each
dispatch, a frame's expected cost, are counted apart, as are textures
created, dispatches and barriers. `ultrafast bench` prints the transfers for
its run (params per frame), and an export reports its readbacks. The target
for steady-state playback of a GPU-resident composition is **zero readbacks
and zero uploads beyond uniforms**.

## Color, alpha, blending

- Working space: **linear-light, premultiplied RGBA16F**, Rec.709/sRGB
  primaries. There is no wide-gamut (Display P3, Rec.2020) working space.
- Images and video are 8-bit and read as sRGB-encoded (video's Y'CbCr is
  converted to RGB first; see Media). Each image, and each new video frame,
  is linearized and premultiplied exactly once, by one pass (`k_prep_srgb8`,
  `k_prep_video`). HDR video (PQ, HLG) is tone mapped to SDR BT.709 as it
  decodes through ffmpeg. 3D LUTs are data, kept as RGBA16F, and say which
  encoding they expect (`space`).
- Colors in documents are **straight (unpremultiplied) sRGB-encoded** for
  ergonomics; the engine linearizes and premultiplies on ingest.
- `adjust` and `levels` do not clip: light past white stays past white (a
  bloom after a grade still finds its highlights). Color brighter than its
  alpha is light, as a glow shader writes it, and is graded at the strength
  it shines whatever its alpha, even 0.
- Blend modes operate on premultiplied linear values. Porter-Duff ops are exact;
  separable/non-separable blend modes follow the W3C compositing formulas
  applied in linear space. `over` and `blend` take `space: srgb` to composite
  the encoded values instead, as browsers and design tools do; gradients
  interpolate, and scaled images and video filter, in either space too.
- The final pass encodes once: sRGB-encoded straight alpha for what is read
  back for ffmpeg (flattened over black when the output is opaque), linear
  for EXR, and for NVENC BT.709 Y'CbCr computed from the sRGB-encoded floats
  with no 8-bit RGB step. VideoToolbox takes sRGB-encoded BGRA and converts
  it itself.

## Media

- **macOS** (`ultrafast-media`): AVFoundation/VideoToolbox hardware decode into
  IOSurface-backed `CVPixelBuffer`s, mapped as Metal textures through
  `CVMetalTextureCache` (zero copies); one pass per new source frame converts
  to the working space. Export renders each frame on the GPU straight into
  the hardware encoder's pool buffers (H.264 / HEVC, tagged BT.709): zero
  readbacks, ~195 fps at 1080p on M3 Max (encoder-bound).
- Each `video` node owns a decoder thread with a bounded window (4 frames)
  around its playhead. Seeks, time-remap jumps and edits that move the
  source time discard the window rather than draining it, so edits never
  wait.
- **Linux / NVIDIA decode** (`nvdec.rs`): H.264 in MP4 (8-bit 4:2:0, SDR,
  even sizes, not fragmented) is demuxed in process and decoded by NVDEC
  into NV12 surfaces; each displayed picture is copied device to device into
  a Vulkan buffer that CUDA shares, so no frame crosses PCIe or touches the
  CPU. libnvcuvid loads at runtime. `ULTRAFAST_NVDEC=0` turns it off, and
  `ULTRAFAST_DEBUG_MEDIA=1` prints why a file decodes with ffmpeg instead.
- **Other decodes** (other codecs and containers, 10-bit, HDR; Windows, and
  macOS on Vulkan): an `ffmpeg` process per source, its frames read straight
  into mapped GPU buffers and counted as uploads: 8-bit 4:2:0 as planar
  Y'CbCr, other formats as BGRA converted by ffmpeg with the file's matrix
  and range. PQ and HLG are tone mapped to SDR BT.709 on the way (ffmpeg's
  zscale; without it ultrafast warns that colors will look flat).
- Colors follow the file's tags. On macOS VideoToolbox converts Y'CbCr;
  elsewhere `k_prep_video` does, once per new source frame: NV12 or planar
  4:2:0 with the tagged matrix (untagged: BT.709 for HD sizes, BT.601
  below), video or full range, and chroma sited as H.264's default places
  it, interpolated bilinearly.
- **Linux and Windows / NVIDIA export**: the last kernel (`k_encode_nv12`,
  BT.709 limited range from float) writes each frame into an NV12 buffer
  whose Vulkan memory is exported (an opaque fd; an NT handle on Windows)
  and imported into CUDA; NVENC registers that pointer and encodes it in
  place. A ring of these buffers, covering the frames in flight, queued and
  held by the encoder, keeps the GPU rendering ahead of the encoder; zero
  readbacks. Each frame is encoded in strips, one per encoder engine the
  GPU has (up to three: 0.7 ms for a 1080x1920 frame at P4 on an RTX 5090,
  against 1.7 ms whole; an HEVC frame of 193 to 256 rows in two at most, as
  the driver faults on it in three). HEVC has three B-frames; H.264 has none,
  because NVENC's H.264 B-frames leave blocks stale where motion stops (a block an
  in-between frame drew wrong is never coded again until the next key
  frame), and its key frames are coded 3 QP finer than the rate control
  picks, as libx264 weighs them. Frames come out in decode order, each naming the frame it
  holds; a small MPEG-TS writer (`ts.rs`) gives each its presentation and
  decoding times, and `ffmpeg` only muxes that stream (MP4, MOV or
  Matroska, with composition offsets) and the AAC soundtrack. Bindings come from FFmpeg's MIT
  nv-codec-headers; libcuda and libnvidia-encode load at runtime and the
  readback path remains as a fallback (`ULTRAFAST_NVENC=0`). The Docker image
  (packaging/docker) carries the Vulkan manifest NVIDIA containers need.
- **An export's workers**: H.264 and HEVC at constant quality on Linux and
  Windows with NVIDIA are drawn by several threads side by side, up to eight,
  each with a GPU queue and an encoder of its own (one alone leaves the GPU and
  its encoders waiting). As many begin as should fit in what memory is free,
  and more once it shows what each takes. They take the film's parts in turn
  (`parts.rs`: about 500 frames, ended at cuts); who has nothing left takes
  half of what another is furthest from finishing, and in the end helps to draw
  the frames the last ones encode (`together.rs`). A part is encoded in pieces
  that start at cuts and every 250 frames, wherever a worker takes over
  (`pieces.rs`), and a frame looks the same whoever draws it, so the film is the
  same, byte for byte, however many there were. (One that runs out of memory
  leaves the piece it was in to be made again, unless that took it more than a
  minute: then the film has a key frame more.) A film is laid out in windows of
  20 seconds, once for all workers and ahead of them (`layouts.rs`). When all
  parts are there they are joined without encoding anything again, and a large
  MP4 has room left at its start for its index, so that it is written once.
- **Other formats** (`ultrafast-live`: `output` resolves the settings,
  `ffmpeg` builds the command lines, `export` routes): H.264 and HEVC
  without alpha take the zero-readback paths above, NVENC at constant
  quality capped at the quality level's bits per pixel. A CRF means
  libx264's scale (libx265's for HEVC) on every encoder: NVENC's own
  constant quality is finer at the same number, and measured with VMAF on
  twelve films its H.264 at CQ 27 (no B-frames, key frames 3 QP finer)
  matches or passes libx264's CRF 18 and HEVC's CQ 28 libx265's CRF 23, so
  NVENC gets the CRF plus 9 (H.264) or 5 (HEVC).
  Quality levels pick NVENC presets P1, P4, P5 and P7; key frames come every
  250 frames, as libx264 places them. Everything else
  (ProRes, AV1, VP9, alpha, GIF, PNG and EXR sequences, and H.264 / HEVC
  where those hardware encoders don't open) is read back and piped to
  `ffmpeg` on every platform: sRGB RGBA8, or half floats for
  10-bit ProRes (sRGB) and EXR (linear, straight alpha that ffmpeg's
  `premultiply` filter premultiplies, as EXR stores it). Opaque outputs are flattened over black in the
  encode kernel, as the hardware paths do. Sound is mixed to a 32-bit float
  WAV and encoded by ffmpeg; sound alone renders no frames, and what has none
  isn't laid out to find it. Another output frame rate samples the document's
  seconds at that rate; simulations and the motion-blur shutter keep the
  document's own clock. Quality levels set the motion-blur samples on a fork of
  the document (the shutter never changes).
- **Output sizes** (`Renderer::set_output_size`): another size changes the
  pixel density, not the document. Positions stay in the document's frame
  pixels; slots, rasters and intermediates are sized for the view, and the
  kernel header's texel size (`P[1]`, frame px per texel) carries the
  density, so text, paths, blurs, particles and 3D are drawn for the size
  (a 4K export of a 1080p document is not an upscale). Placed textures carry
  their texel size; a layer is loaded texel for texel when its texels are
  the output's and sampled otherwise. Simulations keep the document's grids.
  Every change is the identity at the document's own size.

## Rendering roadmap

1. ✅ Workspace, Metal device, offscreen render, PNG out.
2. ✅ Animation curves, param arena, bench with copy counters.
3. ✅ Slang pipeline, codegen, operation fusion, tiered async kernels.
4. ✅ Transforms, warps, masks, 19 blend modes, blur, color ops, noise,
   images, agent-written shaders.
5. ✅ Vector paths and text: GPU exact-coverage rasterizer, shaping, layout.
6. ✅ Live: preview window (CAMetalLayer, sRGB-tagged, compute-written
   drawables; on Windows a Vulkan swapchain written the same way; Linux runs
   headless) with a timeline player and sound + JSON-lines edit server +
   file watching + contact sheets + `record` (a script of edits played and
   recorded).
7. ✅ Video: VideoToolbox decode/encode, zero-copy, frame-accurate seeking.
8. ✅ 3D: meshes (primitives, glTF, extruded text and SVG paths with
   bevels), lights, cameras as scene nodes; a `render3d` node renders them
   with a graphics pipeline (vertex pulling, depth, 4x MSAA resolved
   in-pass; memoryless attachments on Apple silicon) and GGX shading with
   hemisphere ambient, a shadow map from the first directional light,
   image-based lighting from any ultrafast image as an equirectangular
   environment, glass (refraction, dispersion), fog and depth of field. Any
   ultrafast image can texture a mesh. Metal and Vulkan renders are
   identical. `raymarch` adds signed-distance scenes marched per pixel.
9. ✅ Time: components (precomps) with params and inputs, flattened before
   planning; per-node timing (in/out windows with layer pass-through, local
   time offset/speed/loop) composed through components; video time remap;
   motion blur that samples only moving layers, adaptive to their speed
   (see Motion blur).
10. ✅ Vulkan backend on NVIDIA: renders on a Cloud Run L4 with
    zero-readback NVENC export and NVDEC decode; an export's workers are
    render threads with a GPU queue each (see Media; flagship: 23 fps on the
    L4, 20 on an M3 Max; a 12 s talking-head short in about 1 s warm). The same
    backend runs on Windows (NVENC, ffmpeg decode).
11. ✅ Reconstruction loop: `probe` (format, shots, contact sheet),
    `extract`, `compare` (PSNR/SSIM, diff images), `fit` (Nelder-Mead over
    static params), `fit-motion` (keyframes with fitted eases), `ocr` and
    `match-font` (text layers in matched fonts), `plate` (background
    plates), `matte` (subject mattes, macOS), `decompose` (motion graphics
    into a still plate and vector layers) and `reconstruct` (the whole loop
    in one command). See RECONSTRUCTION.md. Next: plates for moving
    cameras, overlays removed from footage, motion fitted automatically for
    moving layers.
