import os

VIDEOS_DIR = "videos"
OUTPUT_DIR = "output_instances"
THUMB_DIR = "thumbnails"
GENERATED_VIDEOS_DIR = "generated_videos"

def init_dirs():
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(THUMB_DIR, exist_ok=True)
    os.makedirs(GENERATED_VIDEOS_DIR, exist_ok=True)
