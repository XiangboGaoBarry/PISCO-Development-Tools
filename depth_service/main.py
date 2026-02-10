import os
import torch
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import contextlib
import sys
from PIL import Image

import yaml

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Setup path for DepthAnything3
for path in config.get("sys_paths", []):
    sys.path.append(path)

try:
    from depth_anything_3.api import DepthAnything3
    DEPTH_AVAILABLE = True
except ImportError:
    DEPTH_AVAILABLE = False
    print("WARNING: DepthAnything3 not found!")

# --- Configuration ---
PORT = config.get("server", {}).get("port", 8002)

# --- Global State ---
class DepthState:
    def __init__(self):
        self.model = None

state = DepthState()

def load_model():
    if not DEPTH_AVAILABLE: return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading DepthAnything3 Model...")
    try:
        state.model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to(device)
        print(f"DepthAnything3 Model Loaded on {device}")
    except Exception as e:
        print(f"Failed to load Depth model: {e}")

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(lifespan=lifespan)

class DepthRequest(BaseModel):
    video_path: str
    output_path: str

def load_video_to_numpy_list(video_path):
    frames = []
    if not os.path.exists(video_path):
        return []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    finally:
        cap.release()
    return frames

def save_video(frames, path, fps=25):
    if not frames: return
    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()

@app.post("/depth")
def predict_depth(req: DepthRequest):
    if not DEPTH_AVAILABLE:
        raise HTTPException(500, "DepthAnything3 not installed")
    if state.model is None:
        raise HTTPException(500, "Depth model not loaded")

    try:
        print(f"Predicting depth: {req.video_path} -> {req.output_path}")
        frames = load_video_to_numpy_list(req.video_path)
        if not frames:
            raise HTTPException(400, "Failed to load video frames")

        prediction = state.model.inference(image=frames)
        depth = prediction.depth
        depth_np = depth.cpu().numpy() if hasattr(depth, "cpu") else np.array(depth)
        
        d_min, d_max = depth_np.min(), depth_np.max()
        print(f"Depth range: Min={d_min}, Max={d_max}")
        
        depth_norm = (depth_np - d_min) / (d_max - d_min + 1e-6)
        
        depth_frames = []
        for i in range(len(depth_norm)):
            d = (depth_norm[i] * 255).astype("uint8")
            d_rgb = np.stack([d, d, d], axis=-1)
            depth_frames.append(d_rgb)
            
        save_video(depth_frames, req.output_path)
        
        return {"status": "success", "output_path": req.output_path}
    except Exception as e:
        print(f"Depth prediction failed: {e}")
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
