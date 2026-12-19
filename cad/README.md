# CAD model of the arenas (OpenSCAD)

| File | What it is |
|---|---|
| `arena_params.scad` | All dimensions: tables, walls, printed frame, corner pieces, stickers. Values marked PLACEHOLDER still need a tape measurement. |
| `arena_table.scad` | One table + printed sticker frame + 45 deg corner pieces + stickers (opens the small arena on its own). |
| `arenas.scad` | Both tables as they stand in the lab (small 240 x 200 in front, large 240 x 360 behind). |
| `models/` | Your barcode-holder STL files (see `models/README.md`). |

Coordinates of one arena are the same as in `markers_map.json`: origin at the inner corner
of the table walls on the driving surface, z up. Sticker IDs and positions follow the layout in
`../arenas/README.md` (5 per wall, 1 per corner piece).

Open the files in OpenSCAD (nightly, Manifold backend). Command-line render:
```
openscad arenas.scad -o arenas.png --render --imgsize=1600,1100 --viewall --autocenter --camera=0,0,0,55,0,320,0
```