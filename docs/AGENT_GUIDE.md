# Working in ultrafast as an agent

ultrafast is built for you to drive. A video is a JSON document you can read,
diff and edit; every command answers in JSON or in files you can look at;
a running session takes edits and shows them on the next frame.

Agents with MCP can skip the shell: `ultrafast mcp` serves all of this as tools
that return frames and contact sheets as images ([MCP.md](MCP.md)).

## The loop

1. **Start**: `ultrafast new vertical film.json` (or `title`, `square`, `promo`,
   `explainer`, `product`, `illustrated`) writes a template that already looks
   good (`promo` and `explainer` are blocks joined by transitions: change the
   words and go; `product` is a raymarched product shot with copy beside it:
   change the shape in its `scene` and the words; `illustrated` is a drawn
   film in three shots), or copy one of `examples/films/*.json`.
2. **Learn the vocabulary**: `ultrafast ops` (JSON: every op, its ports, params,
   types, defaults; built-in looks included). Human-readable: [OPS.md](OPS.md).
3. **Look**: `ultrafast look film.json` checks the film (unknown ops,
   misspelled params, wrong values, broken shaders, missing files, and things
   that should touch and don't: `man.hand_near` misses `cup.handle` by up to
   14 px from 2.1 to 2.6 s) and draws a frame of every shot on labeled sheets.
   Say what should touch in a `touch` list, or let a `snap` list keep it so.
   Then closer:
   - `--shot NAME` one shot from its start to its end, `--at 1.2,3` moments of
     it, `--part X,Y,W,H` a part of the frame close up;
   - `--motion 1.2,0.5` half a second frame by frame, cut to what moves, with
     when it moves most and when nothing does;
   - `--changed` **after every edit**: the shots that look different now, as
     they were and as they are side by side, with the place that changed.

   One command does what took a check, a render for each frame and a sheet.
   The frames are the export's own. One that would come out as before is not
   drawn again, and a warning you have seen is only counted. `ultrafast check
   film.json` checks without drawing; `--no-gpu` leaves out what needs a GPU.
4. **Find**: `ultrafast inspect film.json --at 2.5` lists what is on screen then
   (the node to edit, its bounds, its words): the way to find what to change
   at a moment.
5. **Iterate live**: `ultrafast live film.json` opens the player and listens on
   a socket; send edits (`ultrafast send '{"cmd":"edit", ...}'`, see
   [LIVE.md](LIVE.md)). Param edits apply on the next frame with no
   recompilation; responses list problems on the nodes you touched.
   `{"cmd":"player"}` returns a PNG of exactly what the player shows.
6. **Review**: `ultrafast review film.json` renders the whole film (a few
   seconds) and lists what a viewer would trip over, measured on the final
   frames: text that is never readable or dips below readable contrast,
   is on screen too briefly for its word count, runs off the frame, sits in
   the safe margin (`--safe social` for the caption and button areas of
   vertical apps), collides with other text or is too small; and flashing
   faster than 3 per second. Fix what it reports, then:
7. **Watch it whole**: `ultrafast preview film.json` makes a small, quick film
   with its sound. Show it to whoever asked for the film, and fix what they
   say. After an edit it renders only the shots that changed.
8. **Export, once**: `ultrafast export film.json out.mp4` (hardware encode, audio
   mixed, motion blur if the format asks for it). The extension picks the
   format (`.mov`, `.webm`, `.gif`, `frames/` for PNGs, `.wav`), and
   `--quality draft|standard|high|master`, `--size 720p|1080p|4k`, `--fps`,
   `--codec h264|hevc|av1|vp9|prores` and `--alpha` cover the rest. Don't
   render the final film to find out what is wrong with it: looks and the
   preview show the same frames for a fraction of the time. Long films: see
   [Long exports](#long-exports).

## Making it look good

- **Transitions**: chain shots with `transition` nodes (crossfade, dip,
  wipe, push, slide, iris, zoom, dissolve, glitch, blur) instead of hand-made
  windows; each shot renders only while it is on screen.
- **Blocks**: for titles, lower thirds, quotes, stats, chapter markers and
  end cards, start from a `block` node (one node each, placed with a timing
  `offset`) and restyle it (`examples/films/blocks.py`). Data goes in
  `bar_chart`, `line_chart` and `donut` blocks: give `values` and
  `labels`, and the chart builds itself on screen. Code goes in a `code`
  node (`language`, `theme`, `type_speed` to type it on, `highlight` lines).
- **Layout**: put a headline, kicker, body and artwork in a `stack`
  (column or row, gap, align, anchor) instead of computing positions; it
  measures what it holds.
- **Type**: use real fonts (family names, or `.ttf`/`.otf` paths relative to
  the document); any Google Fonts family works by name (fetched once). Variable fonts animate: `weight` drives `wght`, `axis_<tag>`
  drives any axis. Lay out by hand with `ultrafast measure '<text params>'`
  (glyph boxes, advance, ascent).
- **Accent words** in one node: `"Video is now *live*"` with `em_color`,
  `em_font: "ultrafast:serif"` (a serif italic accent in a sans line is the
  classic editorial look), or a marker with `em_highlight` and an animated
  `em_draw`; `[300 fps]{color=#7cf underline=4}` for one-off spans.
- **Masked line reveal** (editorial): a `text` whose `position` rises from
  below its baseline, under a `crop` to the line's box. **Glyph cascades**:
  `stagger` + `glyph_offset` / `glyph_scale` / `glyph_rotation` /
  `glyph_opacity` keyframed once, played per glyph in `forward`, `reverse`,
  `center` or `random` order.
- **Rhythm**: `ultrafast beats score.wav` (or the `ultrafast_beats` tool) gives
  the tempo, every beat, downbeats and onsets; land cuts, transitions and
  entrances on them (`examples/films/cuts.py`).
- **Motion that feels alive**: `{"wiggle": ...}`, `{"oscillate": ...}`,
  looping keys (`"repeat": "cycle"`), `{"audio": ...}` drivers that follow
  a soundtrack band (cut and pulse on the beat), and `{"expr": "..."}` for
  anything a formula of `t` says best. Ease with
  `{"bezier": [0.16, 1, 0.3, 1]}` or `out_expo` for decisive arrivals,
  `spring` / `out_back` for things that land with weight (scale pops,
  cards settling), `in_out_sine` for slow drifts.
- **Looks** (built-in components, see `ultrafast ops`): `bloom`, `grain`,
  `vignette`, `aberration`, `glitch`, `crt`, `halftone`, `dot_matrix`,
  `glass_pane`, `marble`, `starfield`, `glow`, `drop_shadow`,
  `stroke_outline`, `grade`, `lens_flare`, `light_leak`, `film_look`, `engrave`, and `repeater`
  (copies with offset, rotation, scale and fade: trails, radial arrays).
  Finish almost everything with `grain` (0.05 to 0.09) and often `bloom`.
- **Lottie and SVG assets**: drop a Lottie animation in with a `lottie` node
  (or `ultrafast import-lottie` to get its parts as editable nodes) and SVG
  artwork with `svg`; both stay vector and every part can be restyled.
- **Type on paths**: `on_path` (SVG path data) makes a line follow a curve
  or a circle; animate `path_offset` to run it along.
- **Decoding text**: animate `scramble` 0 to 1 on a text node and its
  characters settle out of random ones (tech, terminal, reveal moments).
- **Footage**: `chroma_key` keys out a green (or any) screen with spill
  suppression; `video` nodes play hardware-decoded footage.
- **Data**: `number` on a text node (animated) makes a counter, with
  `decimals`, `prefix`, `suffix`; charts are paths with `trim_end` drawing
  them on and shapes whose `size` grows (`examples/films/numbers_film.py`).
- **Voice and captions**: `captions` animates a transcript (karaoke, pop,
  reveal) and keeps clear of the social apps' buttons on vertical frames
  (`safe`); `ultrafast voiceover` makes a voiceover with word times (macOS
  voices, or eSpeak NG elsewhere). Cut scenes on the words that name them
  (`examples/films/launch.py`). `clip_camera` frames footage on whoever is
  talking; without `faces` it tracks them from the footage itself.
  Put captions above the grade (vignette, grain) and give white captions a
  `stroke_outline` so they read on light scenes.
- **Logos and icons**: an `svg` node places an SVG file as sharp vector
  artwork; `ultrafast import-svg` turns it into named, animatable parts.
  Its text is set in the fonts the `text` op finds, and its blend modes
  and translucency composite in sRGB, as in a browser. To match a browser
  over the film as well, place it with an `over` whose `space` is `"srgb"`.
- **Simulations**: `fluid` turns any layer into ink, smoke or fire (feed
  it as `dye`, push with `stir`); `feedback` runs your Slang on its own
  last frame (trails, echo tunnels, reaction-diffusion growth). They are
  exact on export and scrub like everything else; see
  `examples/films/flow.py`.
- **Real-looking 3D: `raymarch`.** Write the scene as a distance function
  (`float2 map(float3 p)` with `sdSphere`, `sdBox`, `sdTorus`, `smin`...) and
  get soft shadows, occlusion, reflections between parts and clean edges;
  `background: transparent` composites it over 2D. Prefer it over meshes
  whenever the object should look like a product shot. Over plain mesh 3D,
  `film_look` hides the tells and `engrave` restyles it outright.
- **3D** sits in the same graph: extruded and bevelled text, glTF,
  primitives, an environment image that lights and reflects (any ultrafast image,
  a shader included), shadows, fog, depth of field (`aperture`, `focus`),
  and glass (`transmission`, `ior`, `thickness`, `dispersion`: it refracts
  whatever is behind it, so give it a colorful, moving backdrop;
  `examples/films/prism.py`).
- **Shaders**: write `float4 shade(float2 pos, float px)` in Slang. Write them
  in terms of `pos / size()` so `resolution: 0.5` (render at half size and
  upscale) works for soft, costly looks.
- Motion blur: `"motion_blur": {"samples": 6, "shutter": 0.5}` on the format.
  Each moving layer is blurred on its own, as a compositor does: what
  animated params move (positions, scales, rotations, paths, particles).
  Footage and image-sequence frames hold at the frame's time (a camera
  already blurred its footage), and so do shaders, clock and `u` values
  alike (flicker, noise and glitches stay crisp); give a shader that moves
  things `"motion_blur": true`. Color, opacity and grade animation is not
  sampled, nor is motion under 1.5 px over the shutter. Add
  `"max_samples": 32` for whips and fast pans: a frame then takes one
  sample per 2 px its fastest layer moves over the shutter (at least
  `samples`, at most `max_samples`), so fast motion blurs smooth instead
  of in steps and slow frames stay cheap. `samples` 1 is no motion blur at
  all, `max_samples` or not: give 2 or more.
- Cuts stay clean under motion blur: a timing window opens and closes
  between frames, so the first frame of a shot holds only that shot.

## Gotchas

- Generators (`solid`, `gradient`, `noise`, shaders) are infinite: transform
  or crop them to make panels.
- Sequence shots with timing windows on composites: an inactive `over`
  passes its background through; an inactive effect passes its source.
  Layers outside their windows cost nothing.
- `offset`, `speed` and `loop` move a node's own keys, not its inputs. Only a
  component's clock reaches inside. To move or reuse a whole shot, make it a
  component and time the node that uses it.
- Colors are sRGB hex or 0..1 arrays with straight alpha; compositing is
  linear light (`"space": "srgb"` to match CSS/Figma blending).
- Paths and text stay vector until rasterized: a `transform` directly on
  them, or a camera (`transform`) over a whole composition, keeps them sharp
  at any scale, through `crop`, `wave`, `displace` and `blur` too. Shaders
  that read nothing follow the camera exactly, so give them no camera of
  their own. What a zoom still softens: whatever is under a shader that
  reads it (`in0`), `twirl`, `tile`, `corner_pin`, 3D, particles and footage.
  Lay those over the moved picture instead where you can.
- One set can serve any number of shots, each with its own camera: every
  camera draws the set's text and paths for itself, sharp, and only while
  its shot is on screen. A layer more than 8 transforms show at the same
  moment is drawn once for all of them, at the size the biggest one shows it
  (up to four frames' worth of pixels).
- In components, `"$name"` refers to a component param; elsewhere text
  starting with `$` is literal.

## Recreating an existing video

See [RECONSTRUCTION.md](RECONSTRUCTION.md): `ultrafast reconstruct video.mp4
--out-dir rec` gives an editable draft (shots, text layers with matched fonts,
backgrounds, fades, motion); `probe`, `ocr`, `match-font`, `plate`, `matte`,
`compare`, `fit` and `fit-motion` refine it.

## Long exports

    ultrafast estimate film.json --size 4k --memory
    ultrafast export film.json film.mp4 --size 4k --background
    ultrafast wait film.mp4

- `--background` starts it apart from your terminal and returns at once.
  `ultrafast wait film.mp4` returns when it is done, or after 200 seconds with
  how far it is (exit code 75: still running; `--for SECONDS` waits that
  long). `ultrafast stop film.mp4` stops it, `ultrafast jobs` lists what runs.
  An export in the background that crashes is started again, and goes on
  from the frames it had. `--background` works with every command that
  renders.
- Looks don't wait behind an export, and it lets them go first: a frame comes
  back nearly as fast while a film renders.
- `film.mp4` appears when it is whole. Until then the file that was there
  before stays, or there is none.
- An export that stops before it is done keeps its frames in `film.parts`,
  however it stopped: a crash, `kill`, Ctrl-C, a full disk. Run the same
  command again and it goes on from there. Hardware-encoded H.264 and HEVC
  lose about the last second; other codecs lose the parts they were in the
  middle of. (An export that rendered for less than 10 seconds may keep
  nothing; waiting for an encoder doesn't count.) The film looks the same as
  one exported in one go. Of hardware-encoded H.264 and HEVC, the data is the
  same too, but for the rest of the pieces it stopped in (a piece is a shot,
  or about 250 frames of a long one; shots under two seconds share one).
- Edit the film and run the same command again: only what changed is
  rendered. A frame is used again only if rendering it would give the same
  picture, so change one shot, and only that shot is rendered. The export says
  which shots it renders. Nothing is kept twice: what hasn't changed is taken
  out of the film that is there (hardware-encoded MP4 and MOV at constant
  quality, whose export took more than 10 seconds). The sound is always mixed
  afresh. The film looks the same as one exported in one go, but its data may
  not be identical.
- `--fresh` renders everything (measure an export's speed with it).
- `--keep-parts` is for the other formats and for `--bitrate`: it keeps the
  frames of a finished export in `film.parts`. They take as much disk again
  as the film; delete the folder when you are done.
- `--log FILE` keeps what the export says. Without it, an export whose output
  is closed (`| head -1`, a script that was killed) stops; one whose output
  nobody reads goes on and never waits for a reader.
- `--bitrate 40M` is an average, and busy pictures run over it. `--bitrate 40M
  --max-bitrate 40M` holds the film to it: the average stays within 5%, and
  one second can go up to a third over. `--max-bitrate` alone caps the quality
  level's bits (on a Mac it only lowers the average). The export prints the
  bitrate it came to.

## When something is slow

`ultrafast bench film.json` reports GPU and CPU time per frame, kernels,
uploads and readbacks; `ultrafast profile film.json --from 4` says which render
groups (and so which nodes) take the GPU time, and how many motion-blur
samples each runs; `ultrafast plan film.json` shows how the graph fused into
kernels. Static parts are cached and settled type is not redrawn; what
costs most is usually a large layer that moves under motion blur (every
sample redraws the kernels holding moving layers; the layers around them
render once a frame, on the moving layers' averages, unless 8 or more moving
layers meet in one composite, as under a camera: that is sampled whole).

GPU memory goes mostly to vector layers: each visible path or text keeps a
texture of the part of it on screen (8 bytes a pixel, so 63 MiB for one that
fills a 4K frame). Layers read directly by a blur keep its radius more on
each side; layers read directly by a shader node, `corner_pin`, `wave`,
`twirl`, `tile` or a mesh keep up to nine frames, so lay them over a
composite first when only the frame matters. A layer faded out entirely
(opacity 0) is not drawn and takes nothing.

Before a long export, `ultrafast estimate film.json --size 4k --memory` finds
the heaviest frame (every shot is looked at, in some hundreds of frames at
most), names the layers holding most on it, and says what a worker takes there:
at its most, as the export's "peak GPU memory" will say, to a fifth or so (the
frames in flight, and what it keeps from earlier frames while there is room),
and keeping nothing for later frames, which is what is left when the GPU runs
short. It says how many workers fit in what is free now: `--workers N` needs N
times what one takes keeping nothing, and workers share a third of the GPU for
what they keep.

An export's workers draw different parts of the film side by side, up to eight
of them (one for every two threads of the processor): one alone leaves the GPU
and its encoders waiting. Where there are fewer parts than workers, those with
none draw frames of another's, so a crowd in one long shot has all of them. As
many begin as there should be room for, and more once it shows what each takes.
Hardware-encoded H.264 and HEVC at constant quality come out the same however
many there were, so that is what these do where nobody says; other codecs,
`--bitrate` and `--max-bitrate` have one worker unless `--workers N` or
`--workers auto` says otherwise. A worker that runs out of memory frees what it
holds and leaves its frames to the others, and another takes its place when
there is room again; an export fails for lack of memory only when a frame
doesn't fit with the GPU to itself, and the error names the frame, the layer
and the bytes. `--workers 1` takes the least of the GPU, for work beside
something else.

A film with more than a hundred paths and texts has whole scenes of them drawn
in one go, which is many times faster than one layer after another. The first
such film on a computer takes some seconds more, for the GPU is tried with a
small scene first; where it can't draw them that way they are drawn layer by
layer, and a line on stderr says so. `ULTRAFAST_CANVAS=0` does that for one
command, should a frame ever look wrong.

`ULTRAFAST_DEBUG_MEM=N` prints where memory goes on the first frame and every
Nth after it, each frame's peak and largest layers included;
`ULTRAFAST_GPU_MEMORY_MB` limits what a process allocates (in MiB). Sizes are
printed in powers of 1024 (KiB, MiB, GiB); `estimate --json` gives bytes.

Several jobs on one GPU (other agents' renders, other programs): add `--wait`
to a command that renders, or set `ULTRAFAST_GPU_LOCK=path` for all of them,
and they run one at a time in the order they came; `flock path command` in
your own scripts shares the same lock. `check` and `plan` need next to no GPU
memory and never wait. Without the lock, a frame that other programs left no
room for frees what its process holds and waits for them, up to
`ULTRAFAST_GPU_WAIT` seconds (60; 0 fails at once). So does an export that
needs a video encoder when all are in use (a GeForce has 12, for all programs
together; an export with two or more workers holds one more than it has
workers). If none comes free it stops and says so, and the same command goes
on from what it has; one that had no frames yet is encoded by ffmpeg instead,
which is slower.
