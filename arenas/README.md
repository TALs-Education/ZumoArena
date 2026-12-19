# Arena photos and measurements

One folder per arena, plus one shared calibration set for the phone.

```
arenas/
  calib/                  board photos (once per phone, shared by both arenas)
  small_240x200/
    arena.json            tape measurements + estimated sticker spacing (fill in)
    photos/               phone photos of the stickers on the walls
  large_240x360/
    arena.json
    photos/
```

Photos (`*.jpg`, `*.heic`, ...) are kept out of git, only the README files are tracked.
Remove the photo lines from `.gitignore` if you want the photos in the repo.

## Mounting
Stickers are glued on 1 cm foam sheets on a 3D-printed frame (1 cm) fixed to the table
walls, so each sticker face is about **20 mm in from the inner wall face**
(`sticker_inset_mm`). The frame has a **45 deg piece in each corner**.

Default layout per arena (24 stickers): **5 on each wall + 1 on each corner piece**.

| | x=0 wall | corner (0,0) | y=0 wall | corner (max,0) | x=max wall | corner (max,max) | y=max wall | corner (0,max) |
|---|---|---|---|---|---|---|---|---|
| small (0-23) | 0-4 | 5 | 6-10 | 11 | 12-16 | 17 | 18-22 | 23 |
| large (24-47) | 24-28 | 29 | 30-34 | 35 | 36-40 | 41 | 42-46 | 47 |

Going counter-clockwise seen from above: x=0 wall, corner, y=0 wall, corner, and so on.
Along each wall the IDs run left to right when you face that wall from inside the arena
(the same order as the CAD model in `cad/`).
The script finds which stickers are on walls and which on corner pieces by itself, so
another split also works, as long as each wall keeps several stickers.

## Fill in `arena.json`
- `outer_x_mm`, `outer_y_mm`: outer table size (x = from the x=0 wall to the opposite wall).
  Small: the 0-4 wall is a 200 cm side, so x = 2400. Large: the 24-28 wall is a 240 cm side, so x = 3600.
- `wall_thickness_mm`: table wall thickness (placeholder 20 until measured). Inner size = outer - 2 x wall.
  Or measure the inner size directly into `inner_x_mm` / `inner_y_mm`, which then win.
- `sticker_inset_mm`: inner wall face to sticker face (frame + foam, 20).
- `wall_height_mm`, `sticker_center_height_mm` (table surface to the centre of the black square).
- `corner_piece_leg_mm`: how far the 45 deg piece reaches along each wall (for the drawing).
- `walls` / `corners`: which IDs are where, and rough gaps along each wall, used to
  check the reconstruction, not to replace it.

## Reconstruct (from the repo root)
```
python reconstruct_map.py --calib arenas/calib --arena arenas/small_240x200/photos --measurements arenas/small_240x200/arena.json --out arenas/small_240x200/markers_map.json
```
After the first run the calibration is saved next to the map as `camera_calib.json`;
for the second arena use `--calib arenas/small_240x200/camera_calib.json`.

Output coordinates: origin at the inner corner of the table walls (on the driving
surface), so the robot's map matches the table, not the frame.