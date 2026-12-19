# Holder models

Put the barcode-holder STL files here and set `holder_stl` in `../arena_params.scad`
to the file name. Until then a simple foam + sticker placeholder is drawn.

Expected coordinates of the STL: the sticker face in the XY plane at z = 0, centred on
the sticker centre, +y = up, +z = towards the inside of the arena (the holder body at z < 0).
If your model uses other axes, tell me and I'll add the transform in `arena_table.scad`.