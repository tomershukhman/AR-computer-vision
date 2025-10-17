from common.config import Config as CommonConfig

class Config:
    VIDEO_OUTPUT = CommonConfig.get_output_path("perspective")
    OVERLAY_IMAGE_PATH = "template_images/overlay.jpeg"
