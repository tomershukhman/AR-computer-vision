# config.py
import numpy as np
import json
import os

class Config:
    ITERATION_FILE = 'iteration.json'

    # File paths
    VIDEO_INPUT_DIR = "videos"
    VIDEO_INPUT_NAME = "input.mp4"
    
    VIDEO_INPUT = f"{VIDEO_INPUT_DIR}/{VIDEO_INPUT_NAME}"

    # Template matching parameters
    RANSAC_THRESHOLD = 3.0
    MIN_GOOD_MATCH_POINTS = 10
    GOOD_MATCH_RATIO_TEST_THRESHOLD = 0.7


    OUTPUTS_DIR= "outputs"

    TEST_IMAGE = "test_images/image2.png"

    TEMPLATES_DIR = "template_images"
    TEMPLATE_NAME = "new_template.png"
    TEMPLATE_PATH = f"{TEMPLATES_DIR}/{TEMPLATE_NAME}"


    CALIBRATION_IMAGES_PATH = "calibration_images/*"
    # Calibration parameters
    PATTERN_SIZE = (9, 6)
    SQUARE_SIZE = 2.5

    # Template dimensions (in centimeters)
    TEMPLATE_WIDTH_CM = 12
    TEMPLATE_HEIGHT_CM = 17

    # Precomputed 3D points for the template (if needed)
    TEMPLATE_3D_POINTS = np.array([
        [0, 0, 0],
        [TEMPLATE_WIDTH_CM, 0, 0],
        [TEMPLATE_WIDTH_CM, TEMPLATE_HEIGHT_CM, 0],
        [0, TEMPLATE_HEIGHT_CM, 0]
    ], dtype=np.float32)


    # Function to write value iteration data to a JSON file

    @classmethod
    def increment_iteration(cls,name):
        with open(cls.ITERATION_FILE, 'r') as file:
            data = json.load(file)
            data[name] = data[name] + 1
        with open(cls.ITERATION_FILE, 'w') as file:
                json.dump(data,file,indent=4)

    @classmethod 

    def get_output_path(cls,name):

        with open(cls.ITERATION_FILE, 'r') as file:
            iteration = json.load(file)[name]

        output_path = os.path.join(cls.OUTPUTS_DIR,name, str(iteration))
        os.makedirs(output_path, exist_ok=True)  #
        metadata = {
            "VIDEO_INPUT_NAME" : cls.VIDEO_INPUT,
            "RANSAC_THRESHOLD" : cls.RANSAC_THRESHOLD,
            "MIN_GOOD_MATCH_POINTS" : cls.GOOD_MATCH_RATIO_TEST_THRESHOLD,
            "GOOD_MATCH_RATIO_TEST_THRESHOLD" : cls.GOOD_MATCH_RATIO_TEST_THRESHOLD,
            "TEMPLATE_NAME": cls.TEMPLATE_NAME 
        }

        metadata_path = f"{output_path}/metadata.json"
        with open(metadata_path, 'w') as file:
            json.dump(metadata, file, indent=4)
            
        cls.increment_iteration(name)    

        return f"{output_path}/{name}-{iteration}.mp4"
