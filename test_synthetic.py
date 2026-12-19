"""
test_synthetic.py - check reconstruct_map.py on rendered "phone photos" of a
known arena (no real photos needed).

Renders: 20 ChArUco calibration photos + 60 arena photos of the small arena:
outer 2400 x 2000 mm, 20 mm walls (inner 2360 x 1960), stickers on a frame 20 mm
in from the walls. 5 stickers per wall + 1 on each 45 deg corner piece:
IDs 0-4 wall x=0, 5 corner (0,0), 6-10 wall y=0, 11 corner (max,0),
12-16 wall x=max, 17 corner (max,max), 18-22 wall y=max, 23 corner (0,max).
Centres ~100 mm high with small placement errors.
Then runs reconstruct_map.py and compares with the ground truth.

Run:  python test_synthetic.py
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "synthetic_test")
W, H, F = 2000, 1500, 1700.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
OUTER_X, OUTER_Y, WALL_T, INSET = 2400.0, 2000.0, 20.0, 20.0
LX, LY = OUTER_X - 2 * WALL_T, OUTER_Y - 2 * WALL_T   # inner table size
ZC, CHAMFER = 100.0, 150.0                           # sticker centre height; corner piece leg length
PXMM = 4.0                                           # texture resolution
rng = np.random.default_rng(7)
CAMS = []                                            # ground-truth (R, t) world->camera per arena photo


def look_at(cam, target):
    f = target - cam; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.vstack([r, d, f])                         # world -> camera rotation
    return R, -R @ cam


def background():
    bg = np.full((H, W), 140, np.uint8)
    return cv2.add(bg, rng.normal(0, 6, (H, W)).astype(np.int8).astype(np.uint8), dtype=cv2.CV_8U)


def finish(img):
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)


def render_calibration(n=20):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((10, 7), 38.0, 28.0, d)
    tex = board.generateImage((int(380 * PXMM), int(266 * PXMM)), marginSize=0, borderBits=1)
    S = np.array([[1 / PXMM, 0, 0.5 / PXMM], [0, 1 / PXMM, 0.5 / PXMM], [0, 0, 1]])     # texture px -> board mm (y down)
    os.makedirs(os.path.join(OUT, "calib"), exist_ok=True)
    k = 0
    while k < n:
        rx, ry, rz = np.radians(rng.uniform(-40, 40)), np.radians(rng.uniform(-40, 40)), np.radians(rng.uniform(-30, 30))
        R = cv2.Rodrigues(np.array([rx, ry, rz]))[0]
        t = np.array([rng.uniform(-120, 120), rng.uniform(-90, 90), rng.uniform(550, 900)]) - R @ [190, 133, 0]
        Hm = K @ np.c_[R[:, 0], R[:, 1], t] @ S
        c = cv2.perspectiveTransform(np.array([[[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]]], float), Hm)[0]
        if c.min() < 10 or c[:, 0].max() > W - 10 or c[:, 1].max() > H - 10:
            continue
        img = background()
        warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(tex.shape, 255, np.uint8), Hm, (W, H)) > 127
        img[mask] = warped[mask]
        cv2.imwrite(os.path.join(OUT, "calib", f"calib_{k:02d}.jpg"), finish(img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        k += 1


def arena_markers():
    a, bx, by = INSET, LX - INSET, LY - INSET          # sticker-face box
    walls = [  # (normal, start point, along direction, length) of the sticker faces
        (np.array([1.0, 0, 0]), np.array([a, a, 0.0]), np.array([0, 1.0, 0]), by - a),
        (np.array([0, 1.0, 0]), np.array([a, a, 0.0]), np.array([1.0, 0, 0]), bx - a),
        (np.array([-1.0, 0, 0]), np.array([bx, a, 0.0]), np.array([0, 1.0, 0]), by - a),
        (np.array([0, -1.0, 0]), np.array([a, by, 0.0]), np.array([1.0, 0, 0]), bx - a),
    ]
    r = 1 / np.sqrt(2)
    corners = [  # (normal, centre of the 45 deg piece face)
        (np.array([r, r, 0]), np.array([a, a, 0.0]) + CHAMFER / 2 * np.array([1, 1, 0])),
        (np.array([-r, r, 0]), np.array([bx, a, 0.0]) + CHAMFER / 2 * np.array([-1, 1, 0])),
        (np.array([-r, -r, 0]), np.array([bx, by, 0.0]) + CHAMFER / 2 * np.array([-1, -1, 0])),
        (np.array([r, -r, 0]), np.array([a, by, 0.0]) + CHAMFER / 2 * np.array([1, -1, 0])),
    ]
    gt = {}

    def place(mid, n, p, kind):
        tilt = cv2.Rodrigues(np.radians(rng.normal(0, 1.5, 3)))[0]
        z = tilt @ n
        y = tilt @ np.array([0, 0, 1.0])
        x = np.cross(y, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = p + [0, 0, ZC + rng.normal(0, 3)]
        gt[mid] = (T, kind)

    for w, (n, p0, d, L) in enumerate(walls):
        inner = L - 2 * CHAMFER                      # straight part between the corner pieces
        for i in range(5):
            place(6 * w + i, n, p0 + d * (CHAMFER + inner * (i + 0.5) / 5 + rng.normal(0, 3)), w)
    for c, (n, p) in enumerate(corners):
        place(6 * c + 5, n, p + rng.normal(0, 3, 3) * [1, 1, 0], 4 + c)
    return gt

def render_arena(gt, n=60):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    texs = {}
    for mid in gt:
        t = np.full((int(100 * PXMM), int(100 * PXMM)), 255, np.uint8)
        m = cv2.aruco.generateImageMarker(d, mid, int(80 * PXMM))
        o = int(10 * PXMM); t[o:o + m.shape[0], o:o + m.shape[1]] = m
        texs[mid] = t
    h = 0.5 / PXMM                                                       # texel centres at +0.5
    S = np.array([[1 / PXMM, 0, -50 + h], [0, -1 / PXMM, 50 - h], [0, 0, 1]])   # texture px -> marker mm (y up)
    os.makedirs(os.path.join(OUT, "arena"), exist_ok=True)
    corners = [(0, 0), (LX, 0), (LX, LY), (0, LY)]
    k = 0
    CAMS.clear()
    while k < n:
        cam = np.array([rng.uniform(300, LX - 300), rng.uniform(300, LY - 300), rng.uniform(250, 550)])
        if k % 2 == 0:
            cx, cy = corners[rng.integers(4)]
            target = np.array([cx, cy, ZC])
        else:
            w = rng.integers(4); s = rng.uniform(0.2, 0.8)
            target = [np.array([0, s * LY, ZC]), np.array([s * LX, 0, ZC]),
                      np.array([LX, s * LY, ZC]), np.array([s * LX, LY, ZC])][w]
        R, t = look_at(cam, target)
        img = background()
        vis = []
        for mid, (T, _) in gt.items():
            Tcm = np.eye(4); Tcm[:3, :3] = R @ T[:3, :3]; Tcm[:3, 3] = R @ T[:3, 3] + t
            if Tcm[2, 3] < 100 or (cam - T[:3, 3]) @ T[:3, 2] < 50:
                continue
            Hm = K @ np.c_[Tcm[:3, 0], Tcm[:3, 1], Tcm[:3, 3]] @ S
            sz = texs[mid].shape[0]
            c = cv2.perspectiveTransform(np.array([[[0, 0], [sz, 0], [sz, sz], [0, sz]]], float), Hm)[0]
            if c.min() < 0 or c[:, 0].max() > W or c[:, 1].max() > H:
                continue
            vis.append((Tcm[2, 3], mid, Hm))
        if len(vis) < 2:
            continue
        for _, mid, Hm in sorted(vis, reverse=True):                     # far first (painter)
            warped = cv2.warpPerspective(texs[mid], Hm, (W, H), flags=cv2.INTER_AREA)
            mask = cv2.warpPerspective(np.full(texs[mid].shape, 255, np.uint8), Hm, (W, H)) > 127
            img[mask] = warped[mask]
        cv2.imwrite(os.path.join(OUT, "arena", f"arena_{k:02d}.jpg"), finish(img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        CAMS.append((R, t))
        k += 1


def compare(path, gt, label):
    m = json.load(open(path))["markers"]
    errs, herr, zerr = [], [], []
    for mid, (T, w) in gt.items():
        v = m.get(str(mid))
        if v is None:
            print(f"  ID {mid}: MISSING"); continue
        errs.append(np.hypot(v["x_mm"] - T[0, 3], v["y_mm"] - T[1, 3]))
        zerr.append(abs(v["z_mm"] - T[2, 3]))
        hd = np.degrees(np.arctan2(T[1, 2], T[0, 2])) % 360
        herr.append(abs((v["heading_deg"] - hd + 180) % 360 - 180))
    print(f"  {label}: {len(errs)}/{len(gt)} stickers, x-y error mean {np.mean(errs):.1f} mm / max {np.max(errs):.1f} mm, "
          f"z error max {np.max(zerr):.1f} mm, heading error max {np.max(herr):.1f} deg")


if __name__ == "__main__":
    print("rendering calibration photos ..."); render_calibration()
    gt = arena_markers()
    print("rendering arena photos ..."); render_arena(gt)
    script = os.path.join(HERE, "reconstruct_map.py")
    base = [sys.executable, script, "--calib", os.path.join(OUT, "calib"), "--arena", os.path.join(OUT, "arena"),
            "--center-height-mm", str(ZC)]
    out1 = os.path.join(OUT, "map_photos_only.json")
    out2 = os.path.join(OUT, "map_with_tape.json")
    base += ["--sticker-inset-mm", str(INSET), "--wall-thickness-mm", str(WALL_T)]
    subprocess.run(base + ["--out", out1], check=True)
    subprocess.run(base + ["--out", out2, "--outer-x-mm", str(OUTER_X), "--outer-y-mm", str(OUTER_Y), "--wall-height-mm", "150"],
                   check=True, stdout=subprocess.DEVNULL)
    print("\nRESULT vs ground truth")
    compare(out1, gt, "photos only      ")
    compare(out2, gt, "photos + tape    ")
