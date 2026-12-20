# ZumoArena

Arena design for positioning the ZumoPi V02.

Printable ArUco wall stickers, A3 and A4 camera-calibration boards, and a tool that builds the sticker map from phone photos.

| File | What it is |
|---|---|
| `aruco_stickers_4x4_50.pdf` | Small arena: 24 stickers (IDs 0–23), 4 per A4 page; 100 × 100 mm, 80 mm black marker |
| `aruco_stickers_4x4_50_ids24-47.pdf` | Large arena: 24 stickers (IDs 24–47), same size |
| `charuco_A3_10x7.pdf` | A3 ChArUco board, 10 × 7 squares of 38 mm (`DICT_5X5_100`, IDs 0–34): calibrates the **phone** for the arena map |
| `charuco_A4_10x7.pdf` | A4 ChArUco board, 10 × 7 squares of 25 mm (`DICT_5X5_100`, IDs 35–69): calibrates the **robots' cameras**. Print one per student group. |
| `make_markers.py` | Regenerates the PDFs and the empty `markers_map.json` |
| `reconstruct_map.py` | Phone photos → `markers_map.json` + `markers_map.png` (top view) |
| `test_synthetic.py` | Checks `reconstruct_map.py` on rendered photos of a known table |
| `markers_map.json` | The map: ID → x, y, z (mm), heading (deg), wall |
| `requirements.txt` | Python packages for the PC scripts |

Python on the PC: `pip install -r requirements.txt`

## 1. Print and measure
- Print at **100 % / Actual size**, not "fit to page". Matte paper is better than glossy.
- Measure one black sticker square (should be 80.0 mm) and one board square (38.0 mm on A3, 25.0 mm on A4). If they differ, give the measured values with `--marker-mm`, and `--square-mm` (A3) or `--a4-square-mm` (A4).
- Glue the board **flat** onto something rigid, such as foam board.

## 2. Put up the stickers
- On the foam + 3D-printed frame: 5 per wall and 1 on each 45° corner piece, facing into the table, all upright (the small triangle on top), ideally all at the same height. See `arenas/README.md` for the ID layout.
- Put the arena's first 6 IDs (0–5 small, 24–29 large) on one wall. That wall becomes `x = 0` and its stickers face +x. Going counter-clockwise seen from above, the next wall is `y = 0`.
- Tape-measure the inner size (wall 0 to the opposite wall = x, wall 1 to its opposite = y), the wall height, and the sticker centre height above the table.

## 3. Take the photos (one phone, main 1× lens, no zoom, no portrait mode; iPhone: Camera > Formats > *Most Compatible*)
**Calibration (`calib/`, 15–25 photos):** the A3 board. The whole board in each photo, from different angles (tilted up to ~45°), distances and positions in the frame, including the corners of the frame. Sharp photos, no glare.

**Table (`arena/`, 40–80 photos):** hold the phone over the table, about 25–50 cm above the floor of the table, and photograph the walls:
- Every photo should show **at least 2 stickers**, and every sticker should appear in **3 or more** photos.
- Take plenty of photos of the **corners**, showing stickers on both walls. These link the walls together.
- Mix near and far photos, and different positions, not all from the centre.
- Keep the same zoom and lens as for the calibration photos. Don't crop or edit them.

## 4. Run
```
python reconstruct_map.py --calib arenas/calib --arena arenas/small_240x200/photos --measurements arenas/small_240x200/arena.json --out arenas/small_240x200/markers_map.json
```
It prints, in order: the calibration quality (RMS under 1 px is good), the stickers found in each photo, the free reconstruction (how straight the walls came out), the photo-measured table size compared with your tape, and the final map. A warning about a scale difference over 1 % usually means the printed marker size is not the 80 mm given. The calibration is saved as `camera_calib.json`; later runs can use `--calib camera_calib.json`.

## Accuracy (synthetic test: 240 × 200 arena, frame inset, corner stickers, 60 photos)
x–y 0.7 mm mean / 1.7 mm worst from the photos alone (0.4 / 0.6 mm with the tape size), heading under 0.5°, photo-measured table size within 0.1 %. Heights (z) are about ±10 mm, because stickers at one height can't fix a slight tilt of the table frame; that doesn't matter for driving on the table. Real photos will be less precise than rendered ones.

## A4 board: robot camera calibration
- Print one copy per student group at 100 %, glue it flat on a rigid board, and **measure one square on each copy** (25.0 mm when printed exactly). Write the measured size on the back; the calibration uses it.
- All copies are identical (IDs 35–69), so only **one board may be in view** of a robot at a time.
- Each robot's camera is calibrated separately: the calibration depends on the camera and on the image resolution used.
- `reconstruct_map.py` also accepts A4 photos (`--a4-square-mm`), but the A3 board is the one meant for the phone.

## Notes
- Put your photos in `calib/` and `arena/` next to the scripts. Both folders, `camera_calib.json` and `synthetic_test/` are kept out of git (see `.gitignore`).
- `markers_map.json` in the repo is the empty template; commit the reconstructed one once it is measured on the real table.
