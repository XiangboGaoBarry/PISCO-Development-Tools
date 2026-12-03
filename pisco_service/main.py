import os
import sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import multiprocessing as mp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
import uvicorn
import contextlib
import numpy as np
import subprocess
import gc
import queue
import threading
import uuid
import time
import enum
import traceback
from typing import Dict, Any, Optional, Set, List

# # --- Configuration ---
import yaml

# --- Configuration ---
def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()
PORT = config["server"]["port"]


for path in config["sys_paths"]:
    sys.path.append(path)

try:
    from diffsynth.utils.data import save_video, VideoData
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    from diffsynth.core import load_state_dict
    DIFFSYNTH_AVAILABLE = True
except ImportError:
    DIFFSYNTH_AVAILABLE = False
    print("WARNING: DiffSynth not installed in this environment!")


# --- Model Manager (Local Instance for Sub-Process) ---
class ModelManager:
    def __init__(self):
        self.current_model_type = None
        self.model = None
        self.device = "cpu"

    def unload_all_from_gpu(self):
        if self.model is not None:
             self.model.to("cpu")
        torch.cuda.empty_cache()
        gc.collect()

    def load_model(self, model_type: str, device: str):
        if not DIFFSYNTH_AVAILABLE: return None
        
        # In a fresh process, we know we are clean, but let's be safe
        self.unload_all_from_gpu()
        self.device = device
        
        print(f"[{device} PID:{os.getpid()}] Loading {model_type}...")
        
        if model_type == "standard":
                self.model = self._load_insertion_v2(device)
        elif model_type == "advanced":
                self.model = self._load_insertion_v2_14B(device)
        elif model_type == "removal":
                self.model = self._load_removal(device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.current_model_type = model_type
        return self.model

    def _load_insertion_v2(self, device):
            
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                ModelConfig(model_id="xiangbog/PISCO-1.3B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id="xiangbog/PISCO-1.3B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.safetensors"),
                ModelConfig(model_id="xiangbog/PISCO-1.3B", origin_file_pattern="Wan2.1_VAE.safetensors"),
            ],
            tokenizer_config=ModelConfig(model_id="xiangbog/PISCO-1.3B", origin_file_pattern="google/umt5-xxl/"),
        )
        return pipe

    def _load_insertion_v2_14B(self, device):
        try:
            dev_idx = int(device.split(":")[-1])
            total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
            vram_limit = total_mem / (1024 ** 3) - 2 
        except:
            vram_limit = 20

        vram_config = {
            "offload_dtype": torch.bfloat16, 
            "offload_device": "cpu",
            "onload_dtype": torch.bfloat16, 
            "onload_device": "cpu",
            "preparing_dtype": torch.bfloat16, 
            "preparing_device": device,
            "computation_dtype": torch.bfloat16, 
            "computation_device": device,
        }

        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                ModelConfig(model_id="xiangbog/PISCO-14B", origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors", **vram_config),
                ModelConfig(model_id="xiangbog/PISCO-14B", origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors", **vram_config),
                ModelConfig(model_id="xiangbog/PISCO-14B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.safetensors", **vram_config),
                ModelConfig(model_id="xiangbog/PISCO-14B", origin_file_pattern="Wan2.1_VAE.safetensors", **vram_config),
            ],
            tokenizer_config=ModelConfig(model_id="xiangbog/PISCO-14B", origin_file_pattern="google/umt5-xxl/"),
        )
        return pipe

    def _load_removal(self, device):
            
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                # Removal-1.3B ships only the VACE adapter; the frozen base DiT comes from Wan2.1-T2V-1.3B
                ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id="xiangbog/Removal-1.3B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id="xiangbog/Removal-1.3B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.safetensors"),
                ModelConfig(model_id="xiangbog/Removal-1.3B", origin_file_pattern="Wan2.1_VAE.safetensors"),
            ],
            tokenizer_config=ModelConfig(model_id="xiangbog/Removal-1.3B", origin_file_pattern="google/umt5-xxl/"),
        )
        return pipe

# --- Job/Queue System ---

class JobStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class JobType(str, enum.Enum):
    GENERATE = "GENERATE"
    REMOVE = "REMOVE"

class Job(BaseModel):
    id: str
    type: JobType
    data: Dict[str, Any]
    status: JobStatus = JobStatus.QUEUED
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: float = 0.0

# Global State
job_results: Dict[str, Job] = {}

# Queues for distributing work
# Use explicit spawn context to ensure compatibility with CUDA and prevent Fork/Spawn mix-ups
mp_ctx = mp.get_context('spawn')
queue_removal = mp_ctx.Queue()
queue_standard = mp_ctx.Queue()
queue_advanced = mp_ctx.Queue()
result_listener_queue = mp_ctx.Queue()

# ... (process_generate and process_remove are unchanged) ...

def process_generate(req_data: dict, pipe):
    # Same logic... copied for cleanliness in process
    print(f"Processing generation: {req_data['output_path']}")
    TARGET_W = config["generation"]["width"]
    TARGET_H = config["generation"]["height"]

    pisco_video = VideoData(req_data['video_path'], height=TARGET_H, width=TARGET_W)
    num_frames = config["generation"]["num_frames"]

    pisco_video.set_length(num_frames)
    
    if not os.path.exists(req_data['depth_video_path']):
        raise RuntimeError("Depth video not found.")
    pisco_depth = VideoData(req_data['depth_video_path'], height=TARGET_H, width=TARGET_W)
    pisco_depth.set_length(num_frames)
    
    mask = torch.zeros(num_frames, dtype=torch.bool).to(pipe.device)
    
    ref_video_frames = [np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8) for _ in range(num_frames)]
    ref_depth_frames = [np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8) for _ in range(num_frames)]
    mask_video_frames = [np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8) for _ in range(num_frames)]

    video_frame_cache = {}
    edits = req_data['edits']
    unique_video_paths = set(e['instance_video_path'] for e in edits if e.get('instance_video_path'))
    temp_dirs = []
    
    try:
        for v_path in unique_video_paths:
            if not os.path.exists(v_path): continue
            temp_dir = f"{req_data['output_path']}.temp_frames_{os.path.basename(v_path)}_{hash(v_path)}"
            os.makedirs(temp_dir, exist_ok=True)
            temp_dirs.append(temp_dir)
            cmd = ["ffmpeg", "-y", "-i", v_path, "-vf", "scale=ws=iw:hs=ih", "-vsync", "0", f"{temp_dir}/%05d.png"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            video_frame_cache[v_path] = temp_dir

        for edit in edits:
            idx = edit['frame_index']
            if idx >= num_frames: continue
            mask[idx] = True 
            
            instance = None
            if edit.get('instance_video_path') and edit['instance_video_path'] in video_frame_cache:
                frame_filename = f"{video_frame_cache[edit['instance_video_path']]}/{edit['instance_video_frame_index'] + 1:05d}.png"
                if os.path.exists(frame_filename): instance = Image.open(frame_filename).convert("RGBA")
            if instance is None and edit.get('instance_image_path'):
                 instance = Image.open(edit['instance_image_path']).convert("RGBA")
            if instance is None: continue

            # Scaling logic: Frontend (832x480) -> Backend (1280x720)
            FRONTEND_W = 832
            FRONTEND_H = 480
            
            scale_x = TARGET_W / FRONTEND_W
            scale_y = TARGET_H / FRONTEND_H

            target_w = int(edit['canvas_rect']['width'] * scale_x)
            target_h = int(edit['canvas_rect']['height'] * scale_y)
            x = int(edit['canvas_rect']['x'] * scale_x)
            y = int(edit['canvas_rect']['y'] * scale_y)
            
            if target_w > 0 and target_h > 0:
                # Resize first (scale)
                instance = instance.resize((target_w, target_h), Image.Resampling.LANCZOS)
                
                # Rotate if needed (center pivot)
                rotation = edit.get('rotation', 0.0)
                if rotation != 0:
                    instance = instance.rotate(-rotation, expand=True, resample=Image.BICUBIC)
                
                # Calculate new position to align centers
                new_w, new_h = instance.size
                paste_x = x + (target_w - new_w) // 2
                paste_y = y + (target_h - new_h) // 2

                bg = Image.new("RGB", (TARGET_W, TARGET_H), (0,0,0))
                bg.paste(instance, (paste_x, paste_y), instance)
                ref_video_frames[idx] = np.array(bg)

                # Save instance segmentation frame
                try:
                    seg_dir = "./segmentations"
                    os.makedirs(seg_dir, exist_ok=True)
                    base_name = os.path.splitext(os.path.basename(req_data['output_path']))[0]
                    save_path = os.path.join(seg_dir, f"{base_name}_{idx:05d}.png")
                    bg.save(save_path)
                except Exception as e:
                    print(f"Failed to save segmentation image for frame {idx}: {e}")
                
                alpha = instance.split()[3]
                d_val = int(edit['depth_value'])
                d_inst = Image.new("L", (new_w, new_h), d_val)
                d_img = Image.new("L", (TARGET_W, TARGET_H), 0)
                d_img.paste(d_inst, (paste_x, paste_y), mask=alpha)
                ref_depth_frames[idx] = np.stack([np.array(d_img)]*3, axis=-1)
                
                m_inst = Image.new("L", (new_w, new_h), 255)
                m_img = Image.new("L", (TARGET_W, TARGET_H), 0)
                m_img.paste(m_inst, (paste_x, paste_y), mask=alpha)
                mask_video_frames[idx] = np.stack([np.array(m_img)]*3, axis=-1)
                
                

        temp_mask_path = f"{req_data['output_path']}.temp_mask.mp4"
        temp_ref_path = f"{req_data['output_path']}.temp_ref.mp4"
        temp_ref_depth_path = f"{req_data['output_path']}.temp_ref_depth.mp4"
        
        save_video(mask_video_frames, temp_mask_path, fps=24, quality=10)
        save_video(ref_video_frames, temp_ref_path, fps=24, quality=10)
        save_video(ref_depth_frames, temp_ref_depth_path, fps=24, quality=10)
        
        pisco_video_mask = VideoData(temp_mask_path, height=TARGET_H, width=TARGET_W)
        pisco_video_mask.set_length(num_frames)
        pisco_reference_video = VideoData(temp_ref_path, height=TARGET_H, width=TARGET_W)
        pisco_reference_video.set_length(num_frames)
        pisco_reference_depth = VideoData(temp_ref_depth_path, height=TARGET_H, width=TARGET_W)
        pisco_reference_depth.set_length(num_frames)
        
        video = pipe(
            prompt="", negative_prompt="",
            pisco_video=pisco_video,
            pisco_video_mask=(pisco_video_mask, mask),
            pisco_reference_video=(pisco_reference_video, mask),
            pisco_depth=(pisco_depth, mask),
            pisco_reference_depth=(pisco_reference_depth, mask),
            height=TARGET_H,
            width=TARGET_W,
            num_inference_steps=config["generation"]["num_inference_steps"],
            switch_DiT_boundary=config["generation"]["switch_DiT_boundary"],
            num_frames=num_frames,
            seed=req_data.get('seed', 1), tiled=False
        )
        save_video(video, req_data['output_path'], fps=24, quality=10)
        
        for p in [temp_mask_path, temp_ref_path, temp_ref_depth_path]:
            if os.path.exists(p): os.remove(p)
        
        return {"output_path": req_data['output_path']}
    finally:
        for d in temp_dirs:
            import shutil
            shutil.rmtree(d, ignore_errors=True)

def process_remove(req_data: dict, pipe):
    print(f"Removing object: {req_data['output_path']}")
    # TARGET_W, TARGET_H = 832, 480
    # num_frames = 49
    TARGET_W = config["removal"]["width"]
    TARGET_H = config["removal"]["height"]
    num_frames = config["removal"]["num_frames"]

    try:
        resized_video_path = f"{req_data['output_path']}.temp_input.mp4"
        cmd = ["ffmpeg", "-y", "-i", req_data['video_path'], "-vf", f"scale={TARGET_W}:{TARGET_H}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-an", resized_video_path]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        control_video = VideoData(resized_video_path, height=TARGET_H, width=TARGET_W)
        control_video.set_length(num_frames)

        resized_mask_path = f"{req_data['output_path']}.temp_mask.mp4"
        cmd_mask = ["ffmpeg", "-y", "-i", req_data['mask_video_path'], "-vf", f"scale={TARGET_W}:{TARGET_H}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-an", resized_mask_path]
        subprocess.run(cmd_mask, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        control_video_mask = VideoData(resized_mask_path, height=TARGET_H, width=TARGET_W)
        control_video_mask.set_length(num_frames)

        video = pipe(
            prompt="", negative_prompt="",
            vace_video=control_video, vace_video_mask=control_video_mask,
            height=TARGET_H, width=TARGET_W,
            num_frames=num_frames, seed=req_data.get('seed', 1), tiled=False
        )
        save_video(video, req_data['output_path'], fps=24, quality=10)

        for p in [resized_video_path, resized_mask_path]:
            if os.path.exists(p): os.remove(p)

        return {"output_path": req_data['output_path']}
    except Exception as e:
        raise e

# --- Persistent Worker ---
def persistent_worker_process(assigned_queue: mp.Queue, output_queue: mp.Queue, gpu_index: int, model_type: str):
    """
    Loads model ONCE, then loops processing jobs from assigned_queue.
    """
    device = f"cuda:{gpu_index}"
    # from_pretrained hardcodes device="cuda"; pin the default device so each
    # worker actually lands on its assigned GPU
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_index)
    manager = ModelManager()
    print(f"[Worker GPU:{gpu_index}] Initializing process. Loading {model_type}...")
    
    try:
        pipe = manager.load_model(model_type, device)
        print(f"[Worker GPU:{gpu_index}] Model {model_type} loaded successfully. Waiting for jobs...")
        
        while True:
            # Block until a job matches this worker
            try:
                job_payload = assigned_queue.get() 
                # job_payload: {"job_id": str, "job_type": JobType, "data": dict}
                
                job_id = job_payload["job_id"]
                print(f"[Worker GPU:{gpu_index}] Picked up Job {job_id}")
                
                # Notify STARTED (though we don't have a direct 'PROCESSING' callback channel other than result, 
                # unless we add another queue for status updates. For now, we just process and return result.)
                
                try:
                    result = None
                    if job_payload["job_type"] == JobType.GENERATE:
                        result = process_generate(job_payload["data"], pipe)
                    elif job_payload["job_type"] == JobType.REMOVE:
                        result = process_remove(job_payload["data"], pipe)
                    
                    output_queue.put({"job_id": job_id, "status": "SUCCESS", "result": result})
                    print(f"[Worker GPU:{gpu_index}] Job {job_id} Success")
                    
                except Exception as e:
                    traceback.print_exc()
                    output_queue.put({"job_id": job_id, "status": "FAILED", "error": str(e)})
                    print(f"[Worker GPU:{gpu_index}] Job {job_id} Failed")
                
            except Exception as e:
                print(f"[Worker GPU:{gpu_index}] Queue Error: {e}")
                time.sleep(1)
                
    except Exception as e:
        print(f"[Worker GPU:{gpu_index}] CRITICAL FAILURE during initialization: {e}")
        traceback.print_exc()

def result_listener():
    """
    Thread that updates global job_results from the result_listener_queue.
    """
    while True:
        try:
            res = result_listener_queue.get()
            job_id = res["job_id"]
            if job_id in job_results:
                job = job_results[job_id]
                if res["status"] == "SUCCESS":
                    job.result = res["result"]
                    job.status = JobStatus.COMPLETED
                else:
                    job.error = res["error"]
                    job.status = JobStatus.FAILED
        except Exception as e:
            print(f"Result Listener Error: {e}")

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Start Result Listener
    listener = threading.Thread(target=result_listener, daemon=True)
    listener.start()
    
    # --- ASSIGN GPUS ---
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs.")
    
    workers = []
    
    # Helper to start worker
    def start_worker(q, gpu, m_type):
        # Use simple Process class from the spawn context
        p = mp_ctx.Process(target=persistent_worker_process, args=(q, result_listener_queue, gpu, m_type))
        p.start()
        workers.append(p)

    if num_gpus >= 1:
        # GPU Assignment from Config
        gpu_config = config.get("gpu_assignment", {})
        
        # Removal
        for gpu_idx in gpu_config.get("removal", []):
            if gpu_idx < num_gpus:
                start_worker(queue_removal, gpu_idx, "removal")
            else:
                 print(f"WARNING: Configured GPU {gpu_idx} for removal is out of range (Found {num_gpus} GPUs)")

        # Standard
        for gpu_idx in gpu_config.get("standard", []):
            if gpu_idx < num_gpus:
                start_worker(queue_standard, gpu_idx, "standard")
            else:
                 print(f"WARNING: Configured GPU {gpu_idx} for standard is out of range (Found {num_gpus} GPUs)")

        # Advanced
        for gpu_idx in gpu_config.get("advanced", []):
             if gpu_idx < num_gpus:
                start_worker(queue_advanced, gpu_idx, "advanced")
             else:
                 print(f"WARNING: Configured GPU {gpu_idx} for advanced is out of range (Found {num_gpus} GPUs)")
    else:
        print("WARNING: No GPUs found! Workers will not start.")

    yield
    
    # Cleanup workers? (they are daemon processes mostly, or we kill them)
    for w in workers:
        w.terminate()

app = FastAPI(lifespan=lifespan)

class EditOperation(BaseModel):
    frame_index: int
    instance_image_path: str | None = None
    instance_video_path: str | None = None
    instance_video_frame_index: int = 0
    canvas_rect: dict
    depth_value: float
    rotation: float = 0.0

class GenerateRequest(BaseModel):
    video_path: str
    depth_video_path: str
    output_path: str
    edits: list[EditOperation]
    model_type: str = "standard"
    seed: int = 1

class RemoveRequest(BaseModel):
    video_path: str
    mask_video_path: str
    output_path: str
    seed: int = 1

@app.post("/generate")
def submit_generate_job(req: GenerateRequest):
    job_id = str(uuid.uuid4())
    job = Job(
        id=job_id,
        type=JobType.GENERATE,
        data=req.model_dump(),
        created_at=time.time(),
        status=JobStatus.QUEUED # Set explicitly
    )
    job_results[job_id] = job
    
    payload = {"job_id": job_id, "job_type": JobType.GENERATE, "data": req.model_dump()}
    
    if req.model_type == "standard":
        queue_standard.put(payload)
    elif req.model_type == "advanced":
        queue_advanced.put(payload)
    else:
        # Fallback?
        queue_standard.put(payload)
        
    return {"job_id": job_id, "status": JobStatus.QUEUED}

@app.post("/remove")
def submit_remove_job(req: RemoveRequest):
    job_id = str(uuid.uuid4())
    job = Job(
        id=job_id,
        type=JobType.REMOVE,
        data=req.model_dump(),
        created_at=time.time(),
        status=JobStatus.QUEUED
    )
    job_results[job_id] = job
    
    payload = {"job_id": job_id, "job_type": JobType.REMOVE, "data": req.model_dump()}
    queue_removal.put(payload)
    
    return {"job_id": job_id, "status": JobStatus.QUEUED}

@app.get("/job/{job_id}")
def get_job_status(job_id: str):
    if job_id not in job_results:
        raise HTTPException(404, "Job not found")
    job = job_results[job_id]
    return {
        "job_id": job.id,
        "status": job.status,
        "result": job.result,
        "error": job.error
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
