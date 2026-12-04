# Packs: drawings that films share

A **pack** is a folder of finished drawings. One drawing is a **part**. A film names a pack and uses its parts like any other op.

```json
{
  "packs": { "story": "1.0.0#3f9c0a7d51e2" },
  "nodes": {
    "home":  { "op": "story:cottage", "params": { "position": [960, 860], "preset": "winter", "lit": 0.8 } },
    "wife":  { "op": "story:farmer_wife", "params": { "position": [700, 900], "gait": "walk", "travel": { "keys": [[0, 0], [4, 520]] } } }
  }
}
```

ultrafast only knows how to read packs. It knows nothing about any style.

## Using one

| Step | Command | MCP |
|---|---|---|
| Get a pack | `uf pack add story-1.0.0.ufpack` (a file, a folder or an https address) | the same, in a shell |
| See what is in it | `uf ops --pack story` | `ultrafast_ops {"pack": "story"}`, with pictures |
| See one group of a large pack | `uf ops --pack "story/Rooms"` (several: `"story/Rooms, People"`) | `ultrafast_ops {"pack": "story/Rooms"}` |
| Read a part's settings | `uf ops story:cottage story:farmer_wife` | `ultrafast_ops {"ops": ["story:cottage"]}` |
| Name it in a film | `uf pack use film.json story` | write `packs` as the list says |
| Check the film | `uf check film.json` | `ultrafast_check` |

A pack of more than 60 parts is listed by group: first its first group in full, then the names of the rest. So put the group to start
from first in `groups`.

Every part takes `position`, `scale`, `flip` and `rotation`, and the settings its list shows. Settings are numbers, colors or
texts, constant or animated. `preset` names ready sets of them; several can be combined: `"preset": "happy dark grey_hair"`.

A figure also takes everything its skeleton takes (`gait`, `travel`, `pose_wave`, `turn_head`, `reach_hand_near`, `look`), and
`items` with what it does. A place takes other nodes: `"inputs": { "people": "crowd" }`.

## A film stays the same

- **The fingerprint.** `1.0.0#3f9c0a7d51e2` is the version and the start of the pack's fingerprint. If the pack on this computer is
  another one, ultrafast says so and stops.
- **Versions live side by side.** A newer version changes no film until the film names it (`uf pack use film.json story@1.1.0`).
- **`uf pack freeze film.json`** copies the parts a film uses into it. Then it needs no pack, and its parts can be changed like any
  component. Do this when a film is finished, or when one drawing must differ.

## Where packs are

`packs/` beside the film, then the folders in `ULTRAFAST_PACKS`, then the computer's own (`~/.local/share/ultrafast/packs`,
`~/Library/Application Support/ultrafast/packs`, `%LOCALAPPDATA%\ultrafast\packs`): `NAME/VERSION/pack.json`.

## Making one

```
my-pack/
  pack.json          what it is
  parts/house.json   one file for each part
  sheets/            pictures of the parts, a page for each group (uf pack sheet draws them)
  LICENSE
```

```json
{ "pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "Wooden toys.", "license": "CC0-1.0",
  "notes": ["Every part stands on (0, 0)."], "groups": ["Balls", "Cars"] }
```

A part is a component (`nodes`, `output`, `params`, `inputs`) and a few words about it:

```json
{ "about": "a ball", "group": "Balls", "bounds": [-50, -100, 50, 0],
  "docs": { "color": "its color" },
  "params": { "color": "#c0392b", "position": [0, 0], "scale": 1 },
  "presets": { "blue": { "color": "#2e6da4" } },
  "points": { "top": [0, -100] },
  "nodes": {
    "ball": { "op": "path", "params": { "kind": "circle", "center": [0, -50], "radius": 50, "color": "$color" } },
    "placed": { "op": "transform", "inputs": { "source": "ball" },
                "params": { "anchor": [0, 0], "position": "$position", "scale": "$scale" } } },
  "output": "placed" }
```

| Field | What it does |
|---|---|
| `params` | settings and their defaults, read as `"$color"`, or in expressions: `{"expr": "1 - 0.8 * $open"}` |
| `presets` | named sets of settings |
| `inputs`, `optional` | places for other nodes; optional ones may be left empty |
| `rest` | the node that takes settings the part doesn't list, and `items` (a figure's `rig`) |
| `points` | named points for what is attached: `[x, y]`, or `{"on": "figure#hand_near", "at": [x, y]}` |
| `docs`, `about`, `group` | what agents read: one short line each |
| `bounds` | left, top, right, bottom of what it draws, for pictures |
| `hidden` | only for other parts of the pack, which use it as `":name"` |
| `origin`, `picture` | where it comes from; how pictures show it |

`uf pack check my-pack` finds problems, `uf pack sheet my-pack` draws the pictures, `uf pack build my-pack` writes one
`.ufpack` file with the fingerprints of everything in it.

## Packs from strangers

Adding a pack checks it and copies it. **Nothing in a pack is ever run.** A pack is held to a list of what it may use. What isn't on the
list is refused, so a setting that is added to ultrafast later is refused too, until someone has looked at it. A part is refused when it:

- uses an op that isn't a flat drawing: code (`shader`, `feedback`, `raymarch`), files (`video`, `svg`, `lottie`, `lut`), sound, 3D, captions,
  other films;
- names a file, an address, or a font that doesn't come with ultrafast, so that a pack never has anything opened or downloaded (a film may
  give a picture or a font to a setting that has no default);
- gives words where none belong, or words in another shape than that place takes (a color, a plain word, a path, letters);
- gives a path to a setting (a part's paths are its own), a path with a number beyond 1,000,000, emoji, or letters the fonts that come with
  ultrafast don't have;
- uses a part of another pack;
- is far larger than a drawing needs: more than 5,000 nodes (a bone counts two), 100 on top of one another (bones that hang from one another too), 20,000 copies, 2 million lines and curves (with all copies, dashes and
  rough edges), 64 effects (weather, smoke, blurs), 400 fills and shapes (a gradient counts 3, an effect 6), 50,000 letters, or 200,000 keys and
  steps of formulas;
- has long or many-lined descriptions (agents read them, so they are short and shown as the author's words).

A film may take at most 60,000 nodes, 100,000 copies, 20 million lines and curves and 500 effects from all its packs together (about twenty
rich shots in one document), and what it takes may come to 150,000 nodes once it is laid out: a chart is eight nodes for each value, a layer is
drawn for each camera that shows it, and what is moved over itself doubles each time. (`uf pack check` says so of a part, and drawing it fails.)

Curves come to more lines the larger they are drawn: what such a film draws may come to 32 million lines.

While a film that uses packs is worked on, the program may hold what it held and, for packs, half of the memory that was free when it began, but
at most 2 GB and 3 KB for each pixel of its picture (8 GB at 1080p), and 16 GB at most; `ULTRAFAST_PACK_MEMORY_MB` says another amount, larger or
smaller. It also counts as too much when the computer's memory is nearly
full and packs took part of it. A command then stops, says so, and leaves nothing half-written. In `uf mcp` and `uf serve`, which have several
films, only that call or request fails (on the server with 413 `over_limit`, limit `pack_memory`), what it took is given back, and the rest goes
on. Each film has the whole limit: what earlier films with packs left is given back when it is more than 1 GB (2 GB in `uf mcp`; never more than a
quarter of the limit). In `uf mcp` the films that were longest not worked on are let go for it and read again when they are asked for, and a call
that goes over although earlier films kept some is tried once more, with all of it given back. Only if the memory fills up all the same does the program itself stop, answering whatever waits (503). Films without packs are watched
on a server alone, where one may take all memory but the last of it ([SELF_HOST.md](service/SELF_HOST.md), Memory), and run elsewhere as they always have. The watch begins before a film's parts are read, so it minds checks as well as drawing. (On Linux, and on macOS,
where that part has been compiled but not run yet.)

Links, odd names and huge archives are refused before anything is unpacked into place. Other files in a folder (programs, notes) are left
where they are, and `uf pack add` names them. Once a pack is added it doesn't change: one that was
changed after it was added no longer matches its fingerprint and isn't used.
