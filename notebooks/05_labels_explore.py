import warnings
import numpy as np
from stormlattice import grid, storms
warnings.simplefilter("error")          # any warning becomes a crash, so we'd see it

dbz = np.full((2, 4, 8), -32.0)         # 2 frames, 4 x 8 cells -> 1 x 2 blocks of 4 x 4
dbz[0, 0:2, 0:2] = 40.0                 # frame 0: a 2 x 2 storm in the LEFT block
dbz[1, 1:3, 4:7] = 50.0                 # frame 1: a 2 x 3 storm in the RIGHT block
dbz[1, 3, 0] = np.nan                   # frame 1: one cell with no radar coverage

mask = storms.storm_mask(dbz, 35.0)
print("mask shape  :", mask.shape, mask.dtype)
print("NaN cell    :", mask[1, 3, 0])
counts = grid.block_count(mask, 4)
print("count shape :", counts.shape)
print("frame 0     :", counts[0])
print("frame 1     :", counts[1])
