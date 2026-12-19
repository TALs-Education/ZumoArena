// arenas.scad - both ZumoArena tables as they stand in the lab.
// Room coordinates: X along the 240 cm width shared by both tables, Y from the
// small table towards the large one, Z up (0 = driving surface).
//
// Small arena (IDs 0-23): its x axis runs along room X, so the x=0 wall
// (stickers 0-4) is the 200 cm side at room X = 0.
// Large arena (IDs 24-47): its x axis (3600) runs along room Y, the x=0 wall
// (stickers 24-28) is the 240 cm side next to the small table.
include <arena_params.scad>
use <arena_table.scad>

show_table = true;
show_frame = true;
show_stickers = true;

// small: arena origin at room (wall_t, wall_t)
translate([wall_t, wall_t, 0])
    arena(small_outer, 0, show_table, show_frame, show_stickers);

// large: arena x -> room +Y, arena y -> room -X
large = [large_outer[1], large_outer[0]];            // arena [x, y] = [3600, 2400]
translate([large_shift + large_outer[0] - wall_t, small_outer[1] + gap_tables + wall_t, 0])
    rotate(90)
        arena(large, 24, show_table, show_frame, show_stickers);
