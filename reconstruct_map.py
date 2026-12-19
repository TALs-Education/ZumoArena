"""
reconstruct_map.py - build markers_map.json (sticker positions on the arena walls)
from ordinary phone photos.

  1. Calibrate the phone camera from photos of the A3 ChArUco board.
  2. Detect the ArUco stickers (DICT_4X4_50) in photos of the arena.
  3. Chain stickers that appear together in a photo, then refine every sticker
     and photo pose together (bundle adjustment, robust loss).
  4. Express the result in TABLE coordinates, using that the stickers stand
     upright on four walls of a square table, facing inwards:
        z  = up (from the stickers' "top" edges / walls being vertical)
        x  = along the normal of the wall holding the lowest sticker ID
             (that wall is x = 0 and its stickers face +x)
        y  = 90 deg counter-clockwise from x (seen from above); the wall at
             y = 0 faces +y
        origin = inner corner where the x = 0 and y = 0 walls meet
        heading_deg = direction the sticker faces (into the arena):
             0 on the x=0 wall, 90 on y=0, 180 on x=L, 270 on y=L

Usage (PC, Python 3 + opencv-contrib-python >= 4.7, scipy, matplotlib):
    python reconstruct_map.py --calib calib_photos --arena arena_photos
    python reconstruct_map.py --calib camera_calib.json --arena arena_photos   (reuse a calibration)

Options: --marker-mm 80 --square-mm 38 --board-marker-mm 28   (MEASURED printed sizes)
         --inner-x-mm LX --inner-y-mm LY  (tape: wall 0 to wall 2, wall 1 to wall 3)
         --wall-height-mm H  --center-height-mm Z (sticker centre above the table)
         --origin-wall-id ID  --max-side 2000  --out markers_map.json

Model: after a free bundle adjustment the stickers are refined with the arena
model (flat vertical walls, square corners, stickers on the walls) plus one
global 'corner bias' (ArUco corners are found slightly inside the black square).
Synthetic test (test_synthetic.py): x-y error ~2 mm mean / 6 mm max, heading
< 1 deg; heights are weaker (~10 mm) because all stickers sit at one height.

Photos: JPEG/PNG from ONE phone camera (main 1x lens, no zoom, no portrait
mode); iPhone: Settings > Camera > Formats > "Most Compatible" (no HEIC).
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

STICKER_DICT = cv2.aruco.DICT_4X4_50
BOARD_DICT = cv2.aruco.DICT_5X5_100
BOARD_SQUARES = (10, 7)
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ----------------------------------------------------------------- helpers
def T_from_rt(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, float).reshape(3)
    return T


def rt_from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rodrigues_batch(r):
    """(N,3) rotation vectors -> (N,3,3) matrices."""
    th = np.linalg.norm(r, axis=1)
    k = r / np.where(th > 1e-12, th, 1.0)[:, None]
    Kx = np.zeros((len(r), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2] = -k[:, 2], k[:, 1]
    Kx[:, 1, 0], Kx[:, 1, 2] = k[:, 2], -k[:, 0]
    Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * Kx + (1 - c) * (Kx @ Kx)


def load_images(path, max_side):
    files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"no images (.jpg/.png) in {path}")
    out, sizes = [], Counter()
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)   # sensor orientation
        if img is None:
            print(f"  [skip] cannot read {os.path.basename(f)}")
            continue
        sizes[img.shape] += 1
        out.append((os.path.basename(f), img))
    main = sizes.most_common(1)[0][0]
    keep = []
    for name, img in out:
        if img.shape != main:
            print(f"  [skip] {name}: size {img.shape[1]}x{img.shape[0]} differs from {main[1]}x{main[0]} (other lens/crop?)")
            continue
        s = min(1.0, max_side / max(img.shape))
        if s < 1.0:
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        keep.append((name, img))
    return keep


# ----------------------------------------------------------------- 1. calibration
def calibrate(images, square_mm, board_marker_mm):
    board = cv2.aruco.CharucoBoard(BOARD_SQUARES, square_mm, board_marker_mm,
                                   cv2.aruco.getPredefinedDictionary(BOARD_DICT))
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs = [], []
    for name, img in images:
        cc, cids, _, _ = det.detectBoard(img)
        n = 0 if cids is None else len(cids)
        if n < 10:
            print(f"  [skip] {name}: {n} board corners")
            continue
        op, ip = board.matchImagePoints(cc, cids)
        objs.append(op.astype(np.float32))
        imgs.append(ip.astype(np.float32))
    if len(objs) < 6:
        sys.exit(f"only {len(objs)} usable calibration photos - need at least 6 (15-25 recommended)")
    h, w = images[0][1].shape
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, (w, h), None, None)
    print(f"  calibration: {len(objs)} photos, RMS reprojection error {rms:.2f} px "
          f"(fx {K[0, 0]:.0f}, fy {K[1, 1]:.0f}, cx {K[0, 2]:.0f}, cy {K[1, 2]:.0f}, image {w}x{h})")
    if rms > 1.5:
        print("  [WARN] RMS > 1.5 px: blurry photos, a bent board, or mixed lenses?")
    return {"K": K.tolist(), "dist": dist.ravel().tolist(), "size": [w, h], "rms_px": rms, "photos": len(objs)}


# ----------------------------------------------------------------- 2. detection
def detect_stickers(images, K, dist, min_side_px=20):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(STICKER_DICT), params)
    obs = []                                       # (image index, marker id, 4x2 undistorted pixels)
    for i, (name, img) in enumerate(images):
        corners, ids, _ = det.detectMarkers(img)
        n = 0
        for c, mid in zip(corners if ids is not None else [], ids.ravel() if ids is not None else []):
            c = c.reshape(4, 2)
            if min(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)) < min_side_px:
                continue
            u = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist, P=K).reshape(4, 2)
            obs.append((i, int(mid), u))
            n += 1
        print(f"  {name}: {n} stickers")
    return obs


def marker_object_points(s):
    h = s / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)   # OpenCV marker frame


def ippe(u, K, obj):
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, u, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = sorted(zip(np.ravel(errs), rvecs, tvecs), key=lambda e: e[0])
    return [T_from_rt(r, t) for _, r, t in sols]


def reproj_err(T_cw, T_wm, u, K, obj):
    X = (T_cw @ T_wm @ np.c_[obj, np.ones(4)].T)[:3]
    if np.any(X[2] <= 0):
        return 1e9
    p = (K @ X).T
    return float(np.sqrt(np.mean(np.sum((p[:, :2] / p[:, 2:] - u) ** 2, axis=1))))


# ----------------------------------------------------------------- 3a. initialisation
def initialise(obs, n_images, K, obj):
    count = Counter(m for _, m, _ in obs)
    ref = count.most_common(1)[0][0]
    T_wm = {ref: np.eye(4)}                        # marker -> world
    T_cw = {}                                      # world -> camera
    by_img = defaultdict(list)
    for i, m, u in obs:
        by_img[i].append((m, u))
    while True:
        cand = [(sum(m in T_wm for m, _ in by_img[i]), i) for i in by_img if i not in T_cw]
        cand = [c for c in cand if c[0] > 0]
        if not cand:
            break
        _, i = max(cand)
        known = [(m, u) for m, u in by_img[i] if m in T_wm]
        best, best_e = None, 1e18
        for m, u in known:                         # candidate camera poses from each known sticker
            for T_cm in ippe(u, K, obj):
                T = T_cm @ inv(T_wm[m])
                e = sum(reproj_err(T, T_wm[k], uk, K, obj) for k, uk in known)
                if e < best_e:
                    best, best_e = T, e
        if len(known) > 1:                         # refine on all known corners
            W = np.vstack([(T_wm[m] @ np.c_[obj, np.ones(4)].T)[:3].T for m, _ in known])
            U = np.vstack([u for _, u in known])
            r, t = rt_from_T(best)
            ok, r, t = cv2.solvePnP(W, U, K, None, r.copy(), t.copy(), True, cv2.SOLVEPNP_ITERATIVE)
            if ok:
                best = T_from_rt(r, t)
        T_cw[i] = best
        for m, u in by_img[i]:                     # place the new stickers seen in this photo
            if m not in T_wm:
                sols = ippe(u, K, obj)
                T_wm[m] = inv(best) @ sols[0]
    return ref, T_wm, T_cw


def refine_initialisation(obs, ref, T_wm, T_cw, K, obj, rounds=4):
    """Resolve the single-view pose ambiguity (IPPE gives two candidate orientations):
    for every sticker try both candidates from every photo that sees it and keep the one
    that fits ALL those photos best; then re-pose every photo from all its stickers."""
    by_m, by_i = defaultdict(list), defaultdict(list)
    for i, m, u in obs:
        by_m[m].append((i, u))
        by_i[i].append((m, u))
    sols = {(i, m): ippe(u, K, obj) for i, m, u in obs}
    for _ in range(rounds):
        for m, views in by_m.items():
            if m == ref:
                continue
            posed = [(i, u) for i, u in views if i in T_cw]
            if not posed:
                continue
            best, best_e = T_wm.get(m), 1e18
            cands = [inv(T_cw[i]) @ T for i, _ in posed for T in sols[(i, m)]]
            if m in T_wm:
                cands.append(T_wm[m])
            for T in cands:
                e = np.median([reproj_err(T_cw[i], T, u, K, obj) for i, u in posed])
                if e < best_e:
                    best, best_e = T, e
            T_wm[m] = best
        for i, views in by_i.items():
            known = [(m, u) for m, u in views if m in T_wm]
            if not known:
                continue
            W = np.vstack([(T_wm[m] @ np.c_[obj, np.ones(4)].T)[:3].T for m, _ in known])
            U = np.vstack([u for _, u in known])
            cands = [T_cw[i]] if i in T_cw else []
            cands += [T @ inv(T_wm[m]) for m, u in known for T in sols[(i, m)]]
            best, best_e = None, 1e18
            for T in cands:
                r, t = rt_from_T(T)
                ok, r, t = cv2.solvePnP(W, U, K, None, r.copy(), t.copy(), True, cv2.SOLVEPNP_ITERATIVE)
                T2 = T_from_rt(r, t) if ok else T
                e = np.median([reproj_err(T2, T_wm[m], u, K, obj) for m, u in known])
                if e < best_e:
                    best, best_e = T2, e
            T_cw[i] = best
    return T_wm, T_cw


# ----------------------------------------------------------------- 3b. bundle adjustment
def inset(p, delta):
    """Detected ArUco corners sit delta px towards the marker centre (blur bias of the
    corner refinement); apply the same shift to the projected corners."""
    v = p.mean(axis=1, keepdims=True) - p
    return p + delta * v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)


def bundle_adjust(obs, ref, T_wm, T_cw, K, obj, delta0=0.0):
    cams = sorted(T_cw)
    mks = sorted(m for m in T_wm if m != ref)
    ci = {c: k for k, c in enumerate(cams)}
    mi = {m: k for k, m in enumerate(mks)}
    use = [(i, m, u) for i, m, u in obs if i in ci and m in T_wm]
    O_c = np.array([ci[i] for i, _, _ in use])
    O_m = np.array([mi.get(m, -1) for _, m, _ in use])
    U = np.array([u for _, _, u in use])
    x0 = np.concatenate([np.r_[rt_from_T(T_cw[c])] for c in cams] + [np.r_[rt_from_T(T_wm[m])] for m in mks] + [[delta0]])
    nc = len(cams)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def residuals(x):
        C = x[:6 * nc].reshape(-1, 6)
        M = np.vstack([x[6 * nc:-1].reshape(-1, 6), np.zeros((1, 6))])   # index -1 = reference sticker
        Rc, tc = rodrigues_batch(C[:, :3]), C[:, 3:]
        Rm, tm = rodrigues_batch(M[:, :3]), M[:, 3:]
        Xw = np.einsum("nij,kj->nki", Rm[O_m], obj) + tm[O_m][:, None, :]
        Xc = np.einsum("nij,nkj->nki", Rc[O_c], Xw) + tc[O_c][:, None, :]
        z = np.maximum(Xc[..., 2], 1e-3)
        p = np.stack([fx * Xc[..., 0] / z + cx, fy * Xc[..., 1] / z + cy], axis=-1)
        return (inset(p, x[-1]) - U).ravel()

    A = lil_matrix((8 * len(use), len(x0)), dtype=int)
    for k, (c, m) in enumerate(zip(O_c, O_m)):
        A[8 * k:8 * k + 8, 6 * c:6 * c + 6] = 1
        if m >= 0:
            A[8 * k:8 * k + 8, 6 * nc + 6 * m:6 * nc + 6 * m + 6] = 1
    A[:, -1] = 1
    r0 = residuals(x0)
    res = least_squares(residuals, x0, jac_sparsity=A, loss="huber", f_scale=1.5, x_scale="jac", method="trf", max_nfev=200)
    print(f"  bundle adjustment: {len(use)} sticker views, {nc} photos, {len(mks) + 1} stickers; "
          f"RMS {np.sqrt(np.mean(r0 ** 2)):.2f} -> {np.sqrt(np.mean(res.fun ** 2)):.2f} px, corner bias {res.x[-1]:+.2f} px")
    x = res.x
    T_cw = {c: T_from_rt(x[6 * k:6 * k + 3], x[6 * k + 3:6 * k + 6]) for c, k in ci.items()}
    T_wm = {ref: np.eye(4), **{m: T_from_rt(x[6 * nc + 6 * k:6 * nc + 6 * k + 3], x[6 * nc + 6 * k + 3:6 * nc + 6 * k + 6])
                              for m, k in mi.items()}}
    err = np.sqrt(np.mean(res.fun.reshape(-1, 4, 2) ** 2 * 2, axis=(1, 2)))       # per view RMS (px)
    return T_wm, T_cw, use, err, float(x[-1])


# ----------------------------------------------------------------- 4. table frame
def table_frame(T_wm, origin_wall_id, center_height_mm):
    ids = sorted(T_wm)
    P = np.array([T_wm[m][:3, 3] for m in ids])
    N = np.array([T_wm[m][:3, 2] for m in ids])            # sticker normal (faces into the arena)
    Y = np.array([T_wm[m][:3, 1] for m in ids])            # sticker "up" edge
    up = Y.mean(axis=0)
    if np.linalg.matrix_rank(N - N.mean(0), tol=0.2) >= 2:  # walls vertical: normals span the horizontal plane
        v = np.linalg.svd(N)[2][-1]
        up = v if v @ up > 0 else -v
    up /= np.linalg.norm(up)
    h1 = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0]); h1 /= np.linalg.norm(h1)
    h2 = np.cross(up, h1)
    th = np.arctan2(N @ h2, N @ h1)
    phi = np.angle(np.mean(np.exp(4j * th))) / 4           # wall directions modulo 90 deg
    k = np.round((th - phi) / (np.pi / 2)).astype(int) % 4
    ow = origin_wall_id if origin_wall_id is not None else ids[0]
    if ow not in ids:
        sys.exit(f"--origin-wall-id {ow} was not found in the photos")
    phi += (np.pi / 2) * k[ids.index(ow)]
    k = (k - k[ids.index(ow)]) % 4                         # wall 0 = origin wall (faces +x)
    e1 = np.cos(phi) * h1 + np.sin(phi) * h2
    R = np.vstack([e1, np.cross(up, e1), up])               # rows: table axes in world coords
    Q = P @ R.T
    walls = {w: Q[k == w] for w in range(4)}
    x0 = walls[0][:, 0].mean() if len(walls[0]) else Q[:, 0].min()
    y0 = walls[1][:, 1].mean() if len(walls[1]) else Q[:, 1].min()
    z0 = Q[:, 2].mean() - (center_height_mm or 0.0)
    Q = Q - [x0, y0, z0]
    Nt = N @ R.T
    out = {}
    for j, m in enumerate(ids):
        out[m] = {"x_mm": round(float(Q[j, 0]), 1), "y_mm": round(float(Q[j, 1]), 1), "z_mm": round(float(Q[j, 2]), 1),
                  "heading_deg": round(float(np.degrees(np.arctan2(Nt[j, 1], Nt[j, 0])) % 360), 1),
                  "wall": int(k[j]), "mount": "wall"}
    G = np.eye(4)                                          # world -> table
    G[:3, :3] = R
    G[:3, 3] = -np.array([x0, y0, z0])
    return out, k, G


# ----------------------------------------------------------------- 5. arena-constrained refinement
WALL_N = {0: np.array([1.0, 0, 0]), 1: np.array([0, 1.0, 0]), 2: np.array([-1.0, 0, 0]), 3: np.array([0, -1.0, 0])}


def wall_rotation(w):
    z = WALL_N[w]; y = np.array([0, 0, 1.0]); x = np.cross(y, z)
    return np.c_[x, y, z]                                  # sticker axes for a perfectly mounted sticker


def constrained_ba(use, T_tm, T_ct, wall_of, K, obj, Lx, Ly, fix_size, delta0=0.0, sd_mm=3.0, tilt_deg=1.5):
    """Refine with the arena model: walls are the planes x=0, y=0, x=Lx, y=Ly (vertical, square
    corners). Each sticker: position along its wall + height (free), offset from the wall plane
    (prior sd_mm), tilt off the wall (prior tilt_deg), roll about its normal (free).
    Lx, Ly fixed (tape measure) or free (scale from the printed marker size)."""
    cams = sorted(T_ct)
    mks = sorted(wall_of)
    ci = {c: k for k, c in enumerate(cams)}
    mi = {m: k for k, m in enumerate(mks)}
    use = [(i, m, u) for i, m, u in use if i in ci and m in mi]
    O_c = np.array([ci[i] for i, _, _ in use])
    O_m = np.array([mi[m] for _, m, _ in use])
    U = np.array([u for _, _, u in use])
    Wk = np.array([wall_of[m] for m in mks])
    Rw = np.array([wall_rotation(w) for w in Wk])
    nc, nm = len(cams), len(mks)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # initial marker parameters: s (along wall), z, d (off plane, +into arena), omega (3)
    mp = []
    for m in mks:
        w, p = wall_of[m], T_tm[m][:3, 3]
        plane = {0: 0.0, 1: 0.0, 2: Lx, 3: Ly}[w]
        d = (p[0] - plane) * WALL_N[w][0] + (p[1] - plane) * WALL_N[w][1]
        s = p[1] if w in (0, 2) else p[0]
        om = cv2.Rodrigues(wall_rotation(w).T @ T_tm[m][:3, :3])[0].ravel()
        mp.append([s, p[2], d, *om])
    x0 = np.concatenate([np.r_[rt_from_T(T_ct[c])] for c in cams] + [np.ravel(mp)] + ([] if fix_size else [[Lx, Ly]]) + [[delta0]])
    z_mean0 = np.mean([q[1] for q in mp])
    tilt = math.radians(tilt_deg)

    def unpack(x):
        C = x[:6 * nc].reshape(-1, 6)
        M = x[6 * nc:6 * nc + 6 * nm].reshape(-1, 6)
        lx, ly = (Lx, Ly) if fix_size else x[-3:-1]
        s, z, d = M[:, 0], M[:, 1], M[:, 2]
        px_ = np.where(Wk == 0, d, np.where(Wk == 2, lx - d, s))
        py_ = np.where(Wk == 1, d, np.where(Wk == 3, ly - d, s))
        P = np.c_[px_, py_, z]
        R = Rw @ rodrigues_batch(M[:, 3:6])
        return C, M, P, R, lx, ly

    def residuals(x):
        C, M, P, R, _, _ = unpack(x)
        Rc, tc = rodrigues_batch(C[:, :3]), C[:, 3:]
        Xt = np.einsum("nij,kj->nki", R[O_m], obj) + P[O_m][:, None, :]
        Xc = np.einsum("nij,nkj->nki", Rc[O_c], Xt) + tc[O_c][:, None, :]
        zc = np.maximum(Xc[..., 2], 1e-3)
        proj = np.stack([fx * Xc[..., 0] / zc + cx, fy * Xc[..., 1] / zc + cy], axis=-1)
        prior = np.r_[M[:, 2] / sd_mm, M[:, 3] / tilt, M[:, 4] / tilt, [100 * (M[:, 1].mean() - z_mean0)]]
        return np.r_[(inset(proj, x[-1]) - U).ravel(), prior]

    n_res = 8 * len(use) + 3 * nm + 1
    A = lil_matrix((n_res, len(x0)), dtype=int)
    for k, (c, m) in enumerate(zip(O_c, O_m)):
        A[8 * k:8 * k + 8, 6 * c:6 * c + 6] = 1
        A[8 * k:8 * k + 8, 6 * nc + 6 * m:6 * nc + 6 * m + 6] = 1
        if not fix_size:
            A[8 * k:8 * k + 8, -3:-1] = 1
    A[:8 * len(use), -1] = 1
    b = 8 * len(use)
    for m in range(nm):
        A[b + m, 6 * nc + 6 * m + 2] = 1
        A[b + nm + m, 6 * nc + 6 * m + 3] = 1
        A[b + 2 * nm + m, 6 * nc + 6 * m + 4] = 1
    A[n_res - 1, 6 * nc + 1:6 * nc + 6 * nm:6] = 1
    res = least_squares(residuals, x0, jac_sparsity=A, loss="huber", f_scale=1.5, x_scale="jac", method="trf", max_nfev=300)
    C, M, P, R, lx, ly = unpack(res.x)
    rep = res.fun[:8 * len(use)].reshape(-1, 4, 2)
    per_view = np.sqrt(np.mean(rep ** 2 * 2, axis=(1, 2)))
    out = {}
    for j, m in enumerate(mks):
        n = R[j][:, 2]
        out[m] = {"x_mm": round(float(P[j, 0]), 1), "y_mm": round(float(P[j, 1]), 1), "z_mm": round(float(P[j, 2]), 1),
                  "heading_deg": round(float(np.degrees(np.arctan2(n[1], n[0])) % 360), 1),
                  "wall": int(wall_of[m]), "mount": "wall",
                  "off_wall_mm": round(float(M[j, 2]), 1),
                  "roll_deg": round(float(np.degrees(M[j, 5])), 1)}
    rms = float(np.sqrt(np.mean(rep ** 2)))
    T_ct = {c: T_from_rt(C[k, :3], C[k, 3:]) for c, k in ci.items()}
    print(f"  arena model: corner bias {res.x[-1]:+.2f} px")
    T_out = {m: np.r_[np.c_[R[j], P[j]], [[0, 0, 0, 1]]] for j, m in enumerate(mks)}
    return out, float(lx), float(ly), rms, per_view, use, T_ct, float(res.x[-1]), T_out


def wall_report(mmap):
    expect = {0: ("x_mm", 0.0), 1: ("y_mm", 0.0), 2: ("x_mm", None), 3: ("y_mm", None)}
    head = {0: 0, 1: 90, 2: 180, 3: 270}
    walls = {}
    for w in range(4):
        ms = {m: v for m, v in mmap.items() if v["wall"] == w}
        if not ms:
            print(f"  wall {w}: no stickers")
            continue
        key, _ = expect[w]
        vals = np.array([v[key] for v in ms.values()])
        dh = [((v["heading_deg"] - head[w] + 180) % 360) - 180 for v in ms.values()]
        walls[w] = float(vals.mean())
        print(f"  wall {w} (faces {head[w]:3d} deg, {key[0]} = {vals.mean():7.1f} mm): ids {sorted(ms)}  "
              f"off-plane max {np.abs(vals - vals.mean()).max():.1f} mm, heading off max {np.abs(dh).max():.1f} deg")
    if 2 in walls and 3 in walls:
        print(f"  inner table size: x {walls[2]:.0f} mm, y {walls[3]:.0f} mm")
    return walls


def plot(mmap, walls, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    Lx, Ly = walls.get(2), walls.get(3)
    if Lx and Ly:
        ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], color="0.6", lw=2)
    for m, v in mmap.items():
        a = math.radians(v["heading_deg"])
        ax.arrow(v["x_mm"], v["y_mm"], 60 * math.cos(a), 60 * math.sin(a), head_width=20, color="C0")
        ax.text(v["x_mm"] + 90 * math.cos(a), v["y_mm"] + 90 * math.sin(a), str(m), ha="center", va="center", fontsize=9)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Sticker map (top view, arrows = facing)")
    fig.savefig(path, dpi=120, bbox_inches="tight")


# ----------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", required=True, help="folder of board photos, or a saved camera_calib.json")
    ap.add_argument("--arena", required=True, help="folder of sticker photos")
    ap.add_argument("--marker-mm", type=float, default=80.0, help="measured black square of a sticker")
    ap.add_argument("--square-mm", type=float, default=38.0, help="measured board square")
    ap.add_argument("--board-marker-mm", type=float, default=28.0)
    ap.add_argument("--center-height-mm", type=float, default=None, help="sticker centre height above the table")
    ap.add_argument("--inner-x-mm", type=float, default=None, help="tape-measured inner size, wall 0 to wall 2")
    ap.add_argument("--inner-y-mm", type=float, default=None, help="tape-measured inner size, wall 1 to wall 3")
    ap.add_argument("--wall-height-mm", type=float, default=None, help="tape-measured wall height (check only)")
    ap.add_argument("--origin-wall-id", type=int, default=None, help="a sticker on the x=0 wall (default: lowest ID)")
    ap.add_argument("--max-side", type=int, default=2000, help="downscale photos to this long side (px)")
    ap.add_argument("--out", default=os.path.join(here, "markers_map.json"))
    a = ap.parse_args()

    print("1. Camera calibration")
    if a.calib.lower().endswith(".json"):
        cal = json.load(open(a.calib))
        print(f"  loaded {a.calib} (RMS {cal['rms_px']:.2f} px, image {cal['size'][0]}x{cal['size'][1]})")
    else:
        cal = calibrate(load_images(a.calib, a.max_side), a.square_mm, a.board_marker_mm)
        cal_path = os.path.join(os.path.dirname(a.out) or ".", "camera_calib.json")
        json.dump(cal, open(cal_path, "w"), indent=2)
        print(f"  saved {cal_path}")
    K, dist = np.array(cal["K"]), np.array(cal["dist"])

    print("2. Sticker detection")
    images = load_images(a.arena, a.max_side)
    if [images[0][1].shape[1], images[0][1].shape[0]] != list(cal["size"]):
        sys.exit(f"arena photos are {images[0][1].shape[1]}x{images[0][1].shape[0]} but the calibration is "
                 f"{cal['size'][0]}x{cal['size'][1]} - use the same phone camera and --max-side")
    obj = marker_object_points(a.marker_mm)
    obs = detect_stickers(images, K, dist)
    if not obs:
        sys.exit("no stickers detected")

    print("3. Reconstruction")
    ref, T_wm, T_cw = initialise(obs, len(images), K, obj)
    seen = sorted({m for _, m, _ in obs})
    lost = sorted(set(seen) - set(T_wm))
    if lost:
        print(f"  [WARN] stickers {lost} are not linked to the others (no photo shows them together with a linked sticker)")
    T_wm, T_cw = refine_initialisation(obs, ref, T_wm, T_cw, K, obj)
    T_wm, T_cw, use, err, delta = bundle_adjust(obs, ref, T_wm, T_cw, K, obj)
    bad = err > 3.0
    if bad.any():                                   # drop outlier views and refine once more
        print(f"  dropping {bad.sum()} sticker views with error > 3 px, refining again")
        keep = [o for o, b in zip(use, bad) if not b]
        T_wm, T_cw, use, err, delta = bundle_adjust(keep, ref, T_wm, T_cw, K, obj, delta)
    per = defaultdict(list)
    for (i, m, _), e in zip(use, err):
        per[m].append(e)

    print("4. Table frame (free reconstruction - how straight/square it came out on its own)")
    mmap, _, G = table_frame(T_wm, a.origin_wall_id, a.center_height_mm)
    walls = wall_report(mmap)
    size_src = "photos (free)"
    if all(w in walls for w in range(4)):
        print("5. Arena model refinement (flat vertical walls, square corners, stickers on the walls)")
        wall_of = {m: v["wall"] for m, v in mmap.items()}
        T_tm = {m: G @ T_wm[m] for m in T_wm}
        T_ct = {c: T_cw[c] @ inv(G) for c in T_cw}
        out, lx, ly, rms, pv, use2, T_ct2, delta, T_tm2 = constrained_ba(use, T_tm, T_ct, wall_of, K, obj, walls[2], walls[3], False, delta)
        print(f"  photo-only inner size: x {lx:.1f} mm, y {ly:.1f} mm  (reprojection RMS {rms:.2f} px)")
        mmap, walls, size_src = out, {2: lx, 3: ly}, "photos (arena model)"
        if a.inner_x_mm and a.inner_y_mm:
            rx, ry = a.inner_x_mm / lx, a.inner_y_mm / ly
            print(f"  tape measure: x {a.inner_x_mm:.1f} mm, y {a.inner_y_mm:.1f} mm  ->  photo scale off by "
                  f"{(rx - 1) * 100:+.2f} % / {(ry - 1) * 100:+.2f} %"
                  + ("  [WARN] > 1 %: check --marker-mm (measure the printed square) and the tape measurement"
                     if max(abs(rx - 1), abs(ry - 1)) > 0.01 else ""))
            out, lx, ly, rms, pv, use2, _, delta, _ = constrained_ba(use2, T_tm2, T_ct2, wall_of, K, obj,
                                                                a.inner_x_mm, a.inner_y_mm, True, delta)
            print(f"  refined with the tape-measured size: reprojection RMS {rms:.2f} px")
            mmap, walls, size_src = out, {2: lx, 3: ly}, "tape measure"
        elif a.inner_x_mm or a.inner_y_mm:
            print("  [WARN] give both --inner-x-mm and --inner-y-mm to use the tape measurement")
        per = defaultdict(list)
        for (i, m, _), e in zip(use2, pv):
            per[m].append(e)
    else:
        print("  [WARN] stickers were not found on all four walls - arena model refinement skipped")
    for m in mmap:
        mmap[m]["views"] = len(per[m])
        mmap[m]["reproj_px"] = round(float(np.sqrt(np.mean(np.square(per[m])))), 2) if per[m] else None
    if a.wall_height_mm and a.center_height_mm is not None:
        top = max(v["z_mm"] for v in mmap.values()) + a.marker_mm / 2
        print(f"  highest sticker top edge {top:.0f} mm vs wall height {a.wall_height_mm:.0f} mm"
              + ("  [WARN] above the wall - check --center-height-mm" if top > a.wall_height_mm + 5 else "  OK"))
    for m, v in sorted(mmap.items()):
        flag = "  <- few views" if v["views"] < 3 else ""
        print(f"  ID {m:2d}: x {v['x_mm']:7.1f}  y {v['y_mm']:7.1f}  z {v['z_mm']:6.1f}  heading {v['heading_deg']:5.1f}  "
              f"wall {v['wall']}  views {v['views']:2d}  err {v['reproj_px']} px{flag}")

    data = {
        "_help": "Sticker CENTRE positions in table coordinates (mm). Origin = inner corner of walls 0 and 1, "
                 "x along wall 1, y along wall 0, z up (relative to the mean sticker height unless "
                 "--center-height-mm was given). heading_deg = direction the sticker faces (into the arena). "
                 "Made by reconstruct_map.py from phone photos.",
        "dictionary": "DICT_4X4_50",
        "marker_size_mm": a.marker_mm,
        "arena": {"inner_x_mm": round(walls[2], 1) if 2 in walls else None,
                  "inner_y_mm": round(walls[3], 1) if 3 in walls else None,
                  "inner_size_from": size_src,
                  "wall_height_mm": a.wall_height_mm},
        "markers": {str(m): v for m, v in sorted(mmap.items())},
    }
    json.dump(data, open(a.out, "w"), indent=2)
    png = os.path.splitext(a.out)[0] + ".png"
    plot(mmap, walls, png)
    print(f"\nWrote {a.out} and {png}")


if __name__ == "__main__":
    main()
