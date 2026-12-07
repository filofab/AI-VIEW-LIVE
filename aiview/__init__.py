"""AI VIEW LIVE: object detection HUD overlay for driving video."""

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # set before cv2 is first imported
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # faster webcam open
