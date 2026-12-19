// arena_params.scad - dimensions of the two ZumoArena tables (mm).
// Values marked PLACEHOLDER are estimates: replace them with tape measurements
// (keep them in step with arenas/*/arena.json).

// ---- tables ---------------------------------------------------------------
small_outer = [2400, 2000];    // small arena, outer size [x, y]
large_outer = [2400, 3600];    // large arena, outer size [x, y] (as placed in the room: 240 wide, 360 long)

wall_t      = 20;    // PLACEHOLDER table wall thickness
wall_h      = 120;   // PLACEHOLDER wall height above the driving surface
top_t       = 25;    // PLACEHOLDER table top thickness
table_h     = 900;   // PLACEHOLDER floor to driving surface
leg_w       = 40;    // steel leg / frame tube (square)
leg_inset   = 60;    // leg distance from the table edge
gap_tables  = 0;     // gap between the two tables (they stand side by side)
large_shift = 0;     // x shift of the large table against the small one

// ---- sticker frame (3D printed) -------------------------------------------
frame_t     = 10;    // printed frame wall
foam_t      = 10;    // foam sheet under the sticker
inset       = frame_t + foam_t;   // inner wall face -> sticker face (= sticker_inset_mm)
frame_h     = 110;   // PLACEHOLDER height of the printed frame strip
corner_leg  = 150;   // PLACEHOLDER how far the 45 deg corner piece reaches along each wall
sticker     = 100;   // sticker (foam square) size
marker      = 80;    // black ArUco square
sticker_zc  = 60;    // PLACEHOLDER sticker centre height above the driving surface
per_wall    = 5;     // stickers on each straight wall (+ 1 on each corner piece)

// ---- your holder model ----------------------------------------------------
// Put the barcode-holder STL in cad/models/ and set its name here ("" = use the
// simple placeholder). The STL is expected in sticker coordinates: sticker face in
// the XY plane at z = 0, centred on the sticker centre, +y up, +z = into the arena.
holder_stl  = "";
