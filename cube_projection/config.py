import numpy as np
from common.config import Config as CommonConfig

class Config:
    VIDEO_OUTPUT = CommonConfig.get_output_path("cube")

    MIN_CUBE_SIDE_LENGTH = 45
    MAX_CUBE_SIDE_LENGTH = 1000
    CUBE_SIZE_PX = 150

    CUBE_POINTS = np.array([
        [0, 0, 0],
        [CUBE_SIZE_PX, 0, 0],
        [CUBE_SIZE_PX, CUBE_SIZE_PX, 0],
        [0, CUBE_SIZE_PX, 0],
        [0, 0, -CUBE_SIZE_PX],
        [CUBE_SIZE_PX, 0, -CUBE_SIZE_PX],
        [CUBE_SIZE_PX, CUBE_SIZE_PX, -CUBE_SIZE_PX],
        [0, CUBE_SIZE_PX, -CUBE_SIZE_PX],
    ], dtype=np.float32)




    CORNER_OFFSET_X = 500
    CORNER_OFFSET_Y = 500
    CORNERS_OFFSET = np.float32([
        [CORNER_OFFSET_X, CORNER_OFFSET_Y],  # Bottom-left corner of cube
        [CORNER_OFFSET_X + CUBE_SIZE_PX, CORNER_OFFSET_Y],  # Bottom-right
        [CORNER_OFFSET_X + CUBE_SIZE_PX,
         CORNER_OFFSET_Y + CUBE_SIZE_PX],  # Top-right
        [CORNER_OFFSET_X, CORNER_OFFSET_Y + CUBE_SIZE_PX]  # Top-left
    ]).reshape(-1, 1, 2)
