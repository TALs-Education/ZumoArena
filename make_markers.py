"""
make_markers.py - printable ArUco positioning stickers and ChArUco
camera-calibration boards (A3 and A4) for the ZumoPi V02.

Outputs (in this folder):
  aruco_stickers_4x4_50.pdf   A4 pages, 4 stickers per page, each 100 x 100 mm
                              (80 mm black marker + 10 mm white border, cut lines)
  aruco_stickers_4x4_50_ids24-47.pdf   the same for the large arena (IDs 24-47)
  charuco_A3_10x7.pdf         A3 landscape ChArUco board, 10 x 7 squares of 38 mm
  charuco_A4_10x7.pdf         A4 landscape ChArUco board, 10 x 7 squares of 25 mm
  markers_map.json            template: sticker ID -> position in the arena

PRINT AT 100 % / "ACTUAL SIZE" (no "fit to page"), then measure:
  sticker marker = 80.0 mm,  calibration square = 38.0 mm (A3) / 25.0 mm (A4).
If the printer scales, use the MEASURED sizes in the code instead.

Run:  python make_markers.py      (needs opencv-contrib / OpenCV >= 4.7, Pillow)
"""
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 600
MM = DPI / 25.4                       # pixels per mm


def px(mm):
    return int(round(mm * MM))


def font(size_mm):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, px(size_mm))
        except OSError:
            pass
    return ImageFont.load_default()


# --------------------------------------------------------------------------
# 1. Positioning stickers: DICT_4X4_50, 80 mm marker on a 100 mm sticker
# --------------------------------------------------------------------------
STICKER_DICT_NAME = "DICT_4X4_50"
STICKER_IDS = list(range(0, 24))      # small arena: 24 stickers = 6 A4 pages
# one sticker set per arena, so the robot can tell the arenas apart by ID
STICKER_SETS = [
    ("small arena 240 x 200", list(range(0, 24)), "aruco_stickers_4x4_50.pdf"),
    ("large arena 240 x 360", list(range(24, 48)), "aruco_stickers_4x4_50_ids24-47.pdf"),
]
STICKER_MM = 100.0
MARKER_MM = 80.0


def make_stickers(arena, ids, filename):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, STICKER_DICT_NAME))
    page_w, page_h = px(210), px(297)
    cols, rows = 2, 2
    x0 = (page_w - cols * px(STICKER_MM)) // 2
    y0 = px(30)
    f_id, f_small = font(4.0), font(2.6)
    pages = []
    for start in range(0, len(ids), cols * rows):
        page = Image.new("L", (page_w, page_h), 255)
        dr = ImageDraw.Draw(page)
        dr.text((px(15), px(12)), f"ZumoPi V02 - {arena} - IDs {ids[0]}-{ids[-1]} - ArUco positioning stickers "
                f"({STICKER_DICT_NAME}). Print at 100 % / actual size. "
                f"Check: black square = {MARKER_MM:.0f} mm.", fill=0, font=f_small)
        for k, mid in enumerate(ids[start:start + cols * rows]):
            c, r = k % cols, k // cols
            sx, sy = x0 + c * px(STICKER_MM), y0 + r * px(STICKER_MM)
            # cut line (light grey, shared between neighbours)
            dr.rectangle([sx, sy, sx + px(STICKER_MM), sy + px(STICKER_MM)], outline=170, width=3)
            m = cv2.aruco.generateImageMarker(d, mid, px(MARKER_MM))
            off = px((STICKER_MM - MARKER_MM) / 2)
            page.paste(Image.fromarray(m), (sx + off, sy + off))
            # small ID label in the bottom white border (kept away from the marker)
            label = f"ID {mid}"
            tw = dr.textlength(label, font=f_id)
            dr.text((sx + px(STICKER_MM / 2) - tw / 2, sy + px(STICKER_MM) - px(7.5)),
                    label, fill=110, font=f_id)
            # tiny "this side up" tick in the top border = the marker's top edge
            cx = sx + px(STICKER_MM / 2)
            dr.polygon([(cx - px(2), sy + px(6)), (cx + px(2), sy + px(6)), (cx, sy + px(3))], fill=150)
        pages.append(page)
    out = os.path.join(HERE, filename)
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)
    return out, len(pages)


# --------------------------------------------------------------------------
# 2. ChArUco calibration boards, both 10 x 7 squares (odd row count -> same
#    layout in OpenCV 4.6 and >= 4.7). Each board has its own marker IDs, so
#    reconstruct_map.py tells from a photo which board it shows.
#      A3: 38 mm squares, 28 mm markers, IDs 0-34   (best: sharper corners from further away)
#      A4: 25 mm squares, 18 mm markers, IDs 35-69  (prints on any office printer)
# --------------------------------------------------------------------------
BOARD_DICT_NAME = "DICT_5X5_100"      # different from the stickers on purpose
SQUARES_X, SQUARES_Y = 10, 7
BOARDS = [
    # name, page (w, h) mm, square mm, marker mm, first marker ID, file
    ("A3", (420, 297), 38.0, 28.0, 0, "charuco_A3_10x7.pdf"),
    ("A4", (297, 210), 25.0, 18.0, 35, "charuco_A4_10x7.pdf"),
]
SQUARE_MM, BOARD_MARKER_MM = BOARDS[0][2], BOARDS[0][3]


def make_charuco(name, page_mm, square_mm, marker_mm, first_id, filename):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD_DICT_NAME))
    n_markers = SQUARES_X * SQUARES_Y // 2
    ids = np.arange(first_id, first_id + n_markers, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_mm / 1000, marker_mm / 1000, d, ids)
    bw, bh = px(SQUARES_X * square_mm), px(SQUARES_Y * square_mm)
    img = board.generateImage((bw, bh), marginSize=0, borderBits=1)
    page_w, page_h = px(page_mm[0]), px(page_mm[1])
    page = Image.new("L", (page_w, page_h), 255)
    ox, oy = (page_w - bw) // 2, (page_h - bh) // 2
    page.paste(Image.fromarray(img), (ox, oy))
    dr = ImageDraw.Draw(page)
    f = font(3.2 if name == "A3" else 2.6)
    top = px(6) if name == "A3" else px(5)
    dr.text((ox, top), f"ZumoPi V02 - {name} ChArUco calibration board  |  {SQUARES_X} x {SQUARES_Y} squares, "
            f"square {square_mm:.0f} mm, marker {marker_mm:.0f} mm, {BOARD_DICT_NAME} IDs "
            f"{first_id}-{first_id + n_markers - 1}", fill=0, font=f)
    dr.text((ox, top + px(4.5 if name == "A3" else 3.8)),
            f"Print {name} landscape at 100 % / actual size (no 'fit to page'), glue flat on a rigid board",
            fill=0, font=f)
    # 100 mm check ruler under the board
    ry = oy + bh + px(5)
    dr.line([(ox, ry), (ox + px(100), ry)], fill=0, width=6)
    for t in range(0, 101, 10):
        h = px(3) if t % 50 == 0 else px(1.5)
        dr.line([(ox + px(t), ry - h), (ox + px(t), ry)], fill=0, width=4)
    dr.text((ox + px(104), ry - px(3.5)),
            f"100 mm check - measure one square too (should be {square_mm:.1f} mm)", fill=0, font=f)
    out = os.path.join(HERE, filename)
    page.save(out, resolution=DPI)
    return out


# --------------------------------------------------------------------------
# 3. Map template: where each sticker is in the arena
# --------------------------------------------------------------------------
def make_map():
    out = os.path.join(HERE, "markers_map.json")
    if os.path.exists(out):
        return out                     # never overwrite a filled-in map
    data = {
        "_help": "Sticker CENTRE positions (mm) in table coordinates. Fill in by hand, or run "
                 "reconstruct_map.py on phone photos (it overwrites this file). heading_deg = direction "
                 "the sticker faces (into the arena): 0 = +x, 90 = +y. mount = 'wall'.",
        "dictionary": STICKER_DICT_NAME,
        "marker_size_mm": MARKER_MM,
        "markers": {str(i): {"x_mm": None, "y_mm": None, "heading_deg": None, "mount": "wall"}
                    for i in STICKER_IDS},
    }
    with open(out, "w") as fh:
        json.dump(data, fh, indent=2)
    return out


if __name__ == "__main__":
    for arena, ids, filename in STICKER_SETS:
        s, n = make_stickers(arena, ids, filename)
        print(f"{s}  ({n} A4 pages, {len(ids)} stickers, {arena})")
    for b in BOARDS:
        print(make_charuco(*b))
    print(make_map())
