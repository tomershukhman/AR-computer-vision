from common.config import Config as CommonConfig


class Config:
    CHESS_IMAGES_PATH = "calibration_images/*"
    OBJ_PATH = "Bearded_guy.obj"
    VIDEO_OUTPUT = CommonConfig.get_output_path("ar")
