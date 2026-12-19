// arena_table.scad - parametric model of one ZumoArena table with the printed
// sticker frame, 45 deg corner pieces and the ArUco stickers.
//
// Arena coordinates (same as markers_map.json): origin = inner corner of the
// table walls on the driving surface, x from the wall with the first 5 IDs to
// the opposite wall, y 90 deg counter-clockwise (seen from above), z up.
//
// Sticker layout (24 per arena, first ID = 0 small / 24 large):
//   wall x=0: first+0..4, corner (0,0): first+5, wall y=0: first+6..10,
//   corner (max,0): first+11, wall x=max: first+12..16, corner (max,max): first+17,
//   wall y=max: first+18..22, corner (0,max): first+23.
//   Along a wall the IDs run left to right when facing that wall from inside.
include <arena_params.scad>

wood  = [0.93, 0.89, 0.80];
steel = [0.55, 0.57, 0.60];
print = [0.25, 0.45, 0.85];
foam  = [0.95, 0.95, 0.95];

// ---------------------------------------------------------------- the table
// outer = [x, y] outer size; drawn in arena coordinates
module table(outer) {
    ix = outer[0] - 2 * wall_t; iy = outer[1] - 2 * wall_t;
    color(wood) {
        translate([-wall_t, -wall_t, -top_t]) cube([outer[0], outer[1], top_t]);          // top
        difference() {                                                                   // walls
            translate([-wall_t, -wall_t, 0]) cube([outer[0], outer[1], wall_h]);
            translate([0, 0, -1]) cube([ix, iy, wall_h + 2]);
        }
    }
    color(steel) {
        lh = table_h - top_t;
        for (px = [leg_inset - wall_t, outer[0] - wall_t - leg_inset - leg_w],
             py = [leg_inset - wall_t, outer[1] - wall_t - leg_inset - leg_w])
            translate([px, py, -table_h]) cube([leg_w, leg_w, lh]);                        // legs
        for (z = [-top_t - leg_w, -table_h + 150]) {                                      // aprons + lower rails
            translate([leg_inset - wall_t, leg_inset - wall_t, z]) cube([outer[0] - 2 * leg_inset, leg_w, leg_w]);
            translate([leg_inset - wall_t, outer[1] - wall_t - leg_inset - leg_w, z]) cube([outer[0] - 2 * leg_inset, leg_w, leg_w]);
            translate([leg_inset - wall_t, leg_inset - wall_t, z]) cube([leg_w, outer[1] - 2 * leg_inset, leg_w]);
            translate([outer[0] - wall_t - leg_inset - leg_w, leg_inset - wall_t, z]) cube([leg_w, outer[1] - 2 * leg_inset, leg_w]);
        }
    }
}

// ---------------------------------------------------------------- sticker frame
// printed strip along the inner walls + a 45 deg wedge in each corner
module sticker_frame(outer) {
    ix = outer[0] - 2 * wall_t; iy = outer[1] - 2 * wall_t;
    color(print) {
        difference() {
            cube([ix, iy, frame_h]);
            translate([frame_t, frame_t, -1]) cube([ix - 2 * frame_t, iy - 2 * frame_t, frame_h + 2]);
        }
        for (c = [[0, 0, 0], [ix, 0, 90], [ix, iy, 180], [0, iy, 270]])
            translate([c[0], c[1], 0]) rotate(c[2])
                linear_extrude(frame_h) polygon([[0, 0], [corner_leg, 0], [0, corner_leg]]);
    }
}

// ---------------------------------------------------------------- one sticker
// sticker coordinates: face in XY at z = 0, +y up, +z into the arena
module sticker(id) {
    if (holder_stl != "")
        import(str("models/", holder_stl));
    else {
        color(foam) translate([-sticker / 2, -sticker / 2, -foam_t]) cube([sticker, sticker, foam_t]);
        color("white") translate([-sticker / 2, -sticker / 2, 0]) cube([sticker, sticker, 0.3]);
        color("black") translate([-marker / 2, -marker / 2, 0]) cube([marker, marker, 0.6]);
        color("dimgray") translate([0, -sticker / 2 + 2.5, 0]) linear_extrude(0.6)
            text(str("ID ", id), size = 4.5, halign = "center", font = "Liberation Sans");
        color("dimgray") translate([0, sticker / 2 - 2, 0]) linear_extrude(0.6)        // "up" tick
            polygon([[-2, -3], [2, -3], [0, 0]]);
    }
}

// place sticker coordinates at p (sticker face centre) facing heading h (deg)
module at_pose(p, h) {
    c = cos(h); s = sin(h);
    multmatrix([[-s, 0, c, p[0]], [c, 0, s, p[1]], [0, 1, 0, p[2]], [0, 0, 0, 1]]) children();
}

// list of [id, [x, y, z], heading] for the nominal layout
function sticker_poses(outer, first) =
    let(ix = outer[0] - 2 * wall_t, iy = outer[1] - 2 * wall_t,
        along = function(L, i) corner_leg + (L - 2 * corner_leg) * (i + 0.5) / per_wall,
        r = foam_t / sqrt(2) + corner_leg / 2)
    concat(
        [for (i = [0 : per_wall - 1]) [first + i,      [inset, along(iy, i), sticker_zc], 0]],         // x=0, y up
        [[first + 5,  [r, r, sticker_zc], 45]],
        [for (i = [0 : per_wall - 1]) [first + 6 + i,  [ix - along(ix, i), inset, sticker_zc], 90]],   // y=0, x down
        [[first + 11, [ix - r, r, sticker_zc], 135]],
        [for (i = [0 : per_wall - 1]) [first + 12 + i, [ix - inset, iy - along(iy, i), sticker_zc], 180]],  // x=max, y down
        [[first + 17, [ix - r, iy - r, sticker_zc], 225]],
        [for (i = [0 : per_wall - 1]) [first + 18 + i, [along(ix, i), iy - inset, sticker_zc], 270]],  // y=max, x up
        [[first + 23, [r, iy - r, sticker_zc], 315]]
    );

module stickers(outer, first) {
    for (s = sticker_poses(outer, first)) at_pose(s[1], s[2]) sticker(s[0]);
}

// ---------------------------------------------------------------- whole arena
module arena(outer, first, show_table = true, show_frame = true, show_stickers = true) {
    if (show_table) table(outer);
    if (show_frame) sticker_frame(outer);
    if (show_stickers) stickers(outer, first);
}

// one arena on its own when this file is opened directly
arena([small_outer[0], small_outer[1]], 0);
