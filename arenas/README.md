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

## Fill in `arena.json`
- Sticker sets: small arena IDs **0-23** (`aruco_stickers_4x4_50.pdf`), large arena IDs **24-47** (`aruco_stickers_4x4_50_ids24-47.pdf`).
- `inner_x_mm`: inner distance from the wall with the arena's first 6 IDs (**0-5** small, **24-29** large) to the opposite wall.
- `inner_y_mm`: inner distance between the other two walls.
  Going counter-clockwise seen from above, the wall after the 0-5 wall is `y = 0`.
- `wall_height_mm`, `sticker_center_height_mm` (table surface to the centre of the black square).
- `walls`: which IDs are on which wall, in order, and the estimated gaps in mm:
  from the wall's left inner corner (seen from inside the arena, facing the wall)
  to the first sticker centre, between neighbouring sticker centres, and from the
  last sticker centre to the right corner. Rough tape values are fine; they are
  used to check the reconstruction, not to replace it.

## Reconstruct (from the repo root)
```
python reconstruct_map.py --calib arenas/calib --arena arenas/small_240x200/photos --inner-x-mm <x> --inner-y-mm <y> --wall-height-mm <h> --center-height-mm <c> --out arenas/small_240x200/markers_map.json
```
After the first run the calibration is saved next to the map as `camera_calib.json`;
for the second arena use `--calib arenas/small_240x200/camera_calib.json`.