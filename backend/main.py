import os
import shutil
import time
import threading
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .config import VIDEOS_DIR, OUTPUT_DIR, THUMB_DIR, GENERATED_VIDEOS_DIR, init_dirs
from . import inference, wan_inference
from .utils import (
    sanitize_filename, decode_image, apply_mask_to_image, get_mask_overlay,
    transcode_to_h264, generate_thumbnail
)
from .app_logger import get_logger

logger = get_logger("pisco.backend")
from .schemas import (
    Point, SegmentationRequest, SaveRequest, DeleteRequest, FixVideoRequest, 
    CanvasGenerateRequest, VideoSessionRequest, VideoAddPointRequest, 
    VideoAddTextPromptRequest, VideoAddBoxPromptRequest,
    VideoPropagateRequest, VideoRemoveRequest, VideoSaveMaskRequest,
    DepthPredictRequest, EditItem
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_dirs()
    inference.load_sam3_model()
    # Load WanVideo model in background or on demand?
    # Loading it here might slow down startup significantly if using CPU offload, 
    # but let's load it so it's ready.
    thread = threading.Thread(target=wan_inference.load_wan_model)
    thread.start()
    yield
    # Shutdown

app = FastAPI(lifespan=lifespan)
JOBS = {}  # {job_id: {status: 'running'|'success'|'failed', message: str, result: dict, created_at: float}}

def run_generation_task(job_id, payload, diffsynth_url, output_path, thumb_path, output_filename):
    import requests
    try:
        print(f"Job {job_id}: Sending generation request to {diffsynth_url}...")
        res = requests.post(diffsynth_url, json=payload, timeout=600)
        
        if res.status_code != 200:
            raise Exception(f"DiffSynth Error: {res.text}")
            
        # Generate thumbnail
        generate_thumbnail(output_path, thumb_path)
        
        JOBS[job_id]["status"] = "success"
        JOBS[job_id]["result"] = {"filename": output_filename, "url": f"/videos/{output_filename}"}
        print(f"Job {job_id}: Success")
        
    except Exception as e:
        print(f"Job {job_id}: Failed: {e}")
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["message"] = str(e)




app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Resolve absolute paths based on this file's location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS_PATH = os.path.join(BASE_DIR, VIDEOS_DIR)
OUTPUT_PATH = os.path.join(BASE_DIR, OUTPUT_DIR)
THUMB_PATH = os.path.join(BASE_DIR, THUMB_DIR)
STATIC_PATH = os.path.join(BASE_DIR, "static")

# Mount static directories
app.mount("/videos", StaticFiles(directory=VIDEOS_PATH), name="videos")
app.mount("/outputs", StaticFiles(directory=OUTPUT_PATH), name="outputs")
app.mount("/thumbnails", StaticFiles(directory=THUMB_PATH), name="thumbnails")
app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")
app.mount("/generated_videos", StaticFiles(directory=os.path.join(BASE_DIR, GENERATED_VIDEOS_DIR)), name="generated_videos")

@app.get("/")
async def read_index():
    return FileResponse('index.html')

@app.get("/api/videos")
def list_videos():
    videos = []
    # 列出所有 MP4；temp_* 是上传后还在转码中的中间文件，转码完会被删掉，不能暴露给前端
    files = sorted([
        f for f in os.listdir(VIDEOS_DIR)
        if not f.startswith('.') and not f.startswith('temp_') and f.endswith('.mp4')
    ])
    
    for f in files:
        video_path = os.path.join(VIDEOS_DIR, f)
        thumb_name = f"{f}.jpg"
        thumb_path = os.path.join(THUMB_DIR, thumb_name)
        
        # Auto-generate missing thumbnail
        if not os.path.exists(thumb_path):
            try:
                # print(f"Generating missing thumbnail for {f}...")
                generate_thumbnail(video_path, thumb_path)
            except Exception as e:
                print(f"Failed to generate thumbnail for {f}: {e}")

        thumb_url = f"/thumbnails/{thumb_name}" if os.path.exists(thumb_path) else None
            
        videos.append({
            "name": f,
            "url": f"/videos/{f}",
            "thumbnail": thumb_url
        })
    
    instances = []
    inst_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')], reverse=True)
    for f in inst_files:
        instances.append({
            "filename": f,
            "url": f"/outputs/{f}"
        })

    generated = []
    gen_files = sorted([f for f in os.listdir(GENERATED_VIDEOS_DIR) if not f.startswith('.') and f.endswith('.mp4')], reverse=True)
    for f in gen_files:
        video_path = os.path.join(GENERATED_VIDEOS_DIR, f)
        thumb_name = f"{f}.jpg"
        thumb_path = os.path.join(THUMB_DIR, thumb_name)
        
        if not os.path.exists(thumb_path):
             try:
                 generate_thumbnail(video_path, thumb_path)
             except Exception as e:
                 print(f"Failed to generate thumbnail for {f}: {e}")

        thumb_url = f"/thumbnails/{thumb_name}" if os.path.exists(thumb_path) else None
        generated.append({
            "name": f,
            "url": f"/generated_videos/{f}",
            "thumbnail": thumb_url
        })

    return {"videos": videos, "instances": instances, "generated_videos": generated}

@app.post("/api/upload")
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    safe_filename = sanitize_filename(file.filename)
    base_name = os.path.splitext(safe_filename)[0]
    final_filename = f"{base_name}.mp4"
    
    temp_filename = f"temp_{int(time.time())}_{safe_filename}"
    temp_path = os.path.join(VIDEOS_DIR, temp_filename)
    final_path = os.path.join(VIDEOS_DIR, final_filename)
    thumb_path = os.path.join(THUMB_DIR, f"{final_filename}.jpg")

    def process_upload_task(temp, final, thumb):
        try:
            # 上传时直接尝试标准化转码，避免后续问题
            transcode_to_h264(temp, final)
            generate_thumbnail(final, thumb)
            logger.info(f"Upload ready: {os.path.basename(final)}")
        except Exception as e:
            logger.exception(f"Upload processing failed for {os.path.basename(temp)}: {e}")
        finally:
            if os.path.exists(temp): os.remove(temp)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Upload received: {file.filename} -> {temp_filename} "
                    f"({os.path.getsize(temp_path)} bytes), will transcode to {final_filename}")
        background_tasks.add_task(process_upload_task, temp_path, final_path, thumb_path)
        
        return {"status": "processing", "filename": final_filename}
    except Exception as e:
        if os.path.exists(temp_path): os.remove(temp_path)
        raise HTTPException(500, str(e))

@app.post("/api/fix_format")
def fix_video_format(req: FixVideoRequest, background_tasks: BackgroundTasks):
    filename = sanitize_filename(req.filename)
    file_path = os.path.join(VIDEOS_DIR, filename)
    
    if not os.path.exists(file_path):
        logger.warning(f"fix_format requested for missing file: {filename}")
        raise HTTPException(404, "File not found")

    def fix_task(original_path):
        backup_path = original_path + ".old_format"
        thumb_path = os.path.join(THUMB_DIR, f"{filename}.jpg")
        try:
            logger.info(f"Repair start: {filename}")
            # 1. 备份原文件
            if os.path.exists(backup_path): os.remove(backup_path)
            os.rename(original_path, backup_path)

            # 2. 转码
            transcode_to_h264(backup_path, original_path)

            # 3. 刷新缩略图
            generate_thumbnail(original_path, thumb_path)

            logger.info(f"Repair successful: {filename}")
            # 可选：修复成功后保留备份还是删除？这里保留以便调试
            # os.remove(backup_path)
        except Exception as e:
            logger.exception(f"Repair failed for {filename}: {e}")
            # 失败回滚
            if os.path.exists(backup_path):
                if os.path.exists(original_path): os.remove(original_path)
                os.rename(backup_path, original_path)

    background_tasks.add_task(fix_task, file_path)
    return {"status": "processing", "message": "Video repair started in background"}

@app.post("/api/delete_video")
def delete_video(req: DeleteRequest):
    filename = sanitize_filename(req.filename)
    path = os.path.join(VIDEOS_DIR, filename)
    thumb_path = os.path.join(THUMB_DIR, f"{filename}.jpg")
    try:
        if os.path.exists(path): os.remove(path)
        if os.path.exists(thumb_path): os.remove(thumb_path)
        return {"status": "deleted"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/delete_generated_video")
def delete_generated_video(req: DeleteRequest):
    filename = sanitize_filename(req.filename)
    path = os.path.join(GENERATED_VIDEOS_DIR, filename)
    thumb_path = os.path.join(THUMB_DIR, f"{filename}.jpg")
    try:
        if os.path.exists(path): os.remove(path)
        if os.path.exists(thumb_path): os.remove(thumb_path)
        return {"status": "deleted"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/delete_instance")
def delete_instance(req: DeleteRequest):
    filename = sanitize_filename(req.filename)
    path = os.path.join(OUTPUT_DIR, filename)
    try:
        if os.path.exists(path): os.remove(path)
        return {"status": "deleted"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/segment")
def segment_frame(req: SegmentationRequest):
    with inference.state_cache.lock:
        try:
            image = decode_image(req.image_base64)
            if inference.state_cache.last_image_id != req.image_id:
                inference.state_cache.inference_state = inference.processor.set_image(image)
                inference.state_cache.last_image_id = req.image_id
            
            input_points = np.array([[p.x, p.y] for p in req.points])
            input_labels = np.array([p.label for p in req.points])
            
            masks, scores, _ = inference.model.predict_inst(
                inference.state_cache.inference_state,
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            best_idx = np.argmax(scores)
            overlay_b64 = get_mask_overlay(masks[best_idx])
            return {"mask_overlay": overlay_b64}
        except Exception as e:
            print(e)
            raise HTTPException(500, str(e))

@app.post("/api/save")
def save_instance(req: SaveRequest):
    with inference.state_cache.lock:
        try:
            image = decode_image(req.image_base64)
            if inference.state_cache.last_image_id != "save_temp": 
                 inference.state_cache.inference_state = inference.processor.set_image(image)

            input_points = np.array([[p.x, p.y] for p in req.points])
            input_labels = np.array([p.label for p in req.points])
            
            masks, scores, _ = inference.model.predict_inst(
                inference.state_cache.inference_state,
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            best_mask = masks[np.argmax(scores)]
            cutout = apply_mask_to_image(image, best_mask)
            
            rows = np.any(best_mask, axis=1)
            cols = np.any(best_mask, axis=0)
            if rows.any() and cols.any():
                rmin, rmax = np.where(rows)[0][[0, -1]]
                cmin, cmax = np.where(cols)[0][[0, -1]]
                cutout = cutout.crop((cmin, rmin, cmax+1, rmax+1))
            
            filename = f"{sanitize_filename(req.video_name)}_{int(req.timestamp * 1000)}_{int(time.time())}.png"
            save_path = os.path.join(OUTPUT_DIR, filename)
            cutout.save(save_path)
            return {"status": "saved", "url": f"/outputs/{filename}", "filename": filename}
        except Exception as e:
            raise HTTPException(500, str(e))

@app.post("/api/segment/video/start")
def start_video_session(req: VideoSessionRequest):
    video_path = os.path.join(VIDEOS_PATH, sanitize_filename(req.video_name))
    if not os.path.exists(video_path):
        raise HTTPException(404, "Video not found")
    
    try:
        session_id, w, h, fps = inference.start_video_session(video_path)
        return {"session_id": session_id, "width": w, "height": h, "fps": fps}
    except Exception as e:
        print(f"Start session failed: {e}")
        raise HTTPException(500, str(e))

@app.post("/api/segment/video/add_points")
def add_video_points(req: VideoAddPointRequest):
    try:
        points = [[p.x, p.y] for p in req.points]
        labels = [p.label for p in req.points]
        outputs = inference.add_video_points(req.session_id, req.frame_index, points, labels, req.obj_id)

        if req.obj_id in outputs:
            mask = outputs[req.obj_id]
            # Convert to numpy
            if hasattr(mask, 'cpu'): mask = mask.cpu().numpy()
            if isinstance(mask, list): mask = np.array(mask)
            
            # Use utility to create overlay
            # mask expected to be 2D uint8 or bool
            if mask.ndim > 2: mask = mask.squeeze()
            overlay = get_mask_overlay(mask)
            return {"status": "success", "mask_overlay": overlay}
        else:
            print(f"DEBUG: obj_id {req.obj_id} not in outputs keys: {list(outputs.keys())}")
            return {"status": "success", "message": "No mask for object"}
    except Exception as e:
        print(f"Add points failed: {e}")
        raise HTTPException(500, str(e))

@app.post("/api/segment/video/add_text")
def add_video_text(req: VideoAddTextPromptRequest):
    print(f"Received add_text request: {req.text} at frame {req.frame_index}")
    try:
        outputs = inference.add_video_text(req.session_id, req.text, req.frame_index)
        return {"status": "success", "message": "Text prompt added", "outputs_keys": list(outputs.keys()) if outputs else []}
    except Exception as e:
        print(f"Error adding text prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/segment/video/add_box")
def add_video_box(req: VideoAddBoxPromptRequest):
    print(f"Received add_box request: {req.x},{req.y},{req.width},{req.height} at frame {req.frame_index}")
    try:
        outputs = inference.add_video_box(
            req.session_id, 
            req.frame_index, 
            req.x, req.y, req.width, req.height, 
            req.obj_id, req.label
        )
        return {"status": "success", "message": "Box prompt added"}
    except Exception as e:
        print(f"Error adding box prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/segment/video/propagate")
def propagate_video(req: VideoPropagateRequest):
    try:
        # Generate mask video path
        timestamp = int(time.time())
        # Binary mask for model input
        binary_mask_filename = f"mask_{req.session_id}_{timestamp}.mp4"
        binary_mask_path = os.path.join(OUTPUT_PATH, binary_mask_filename)
        
        # Visual cutout for user preview
        viz_mask_filename = f"viz_{req.session_id}_{timestamp}.mp4"
        viz_mask_path = os.path.join(OUTPUT_PATH, viz_mask_filename)
        
        num_frames = inference.propagate_video(req.session_id, binary_mask_path, viz_mask_path)
        
        return {
            "status": "success", 
            "mask_video": viz_mask_filename, # User sees the visual one 
            "mask_video_url": f"/outputs/{viz_mask_filename}",
            "frames_processed": num_frames
        }
    except Exception as e:
        print(f"Propagation failed: {e}")
        raise HTTPException(500, str(e))

@app.post("/api/vir/remove")
def remove_video_object(req: VideoRemoveRequest):
    # Call DiffSynth service
    video_path = os.path.join(VIDEOS_PATH, sanitize_filename(req.video_name))
    
    # Handle mask path (User might send the visual cutout 'viz_' file)
    mask_filename = sanitize_filename(req.mask_video_path)
    if mask_filename.startswith("viz_"):
        # Switch to binary mask file
        # Assumption: viz_{id}.mp4 -> mask_{id}.mp4
        binary_mask_filename = "mask_" + mask_filename[4:]
        mask_path = os.path.join(OUTPUT_PATH, binary_mask_filename)
        if not os.path.exists(mask_path):
             print(f"Warning: Binary mask {binary_mask_filename} not found, falling back to {mask_filename}")
             mask_path = os.path.join(OUTPUT_PATH, mask_filename)
    else:
        mask_path = os.path.join(OUTPUT_PATH, mask_filename)
    
    if not os.path.exists(video_path): raise HTTPException(404, "Video not found")
    if not os.path.exists(mask_path): raise HTTPException(404, "Mask video not found")

    output_filename = f"removed_{int(time.time())}.mp4"
    output_path = os.path.join(VIDEOS_PATH, output_filename)

    try:
        diffsynth_url = f"{wan_inference.DIFFSYNTH_SERVICE_URL}/remove" # Assume new endpoint
        payload = {
            "video_path": os.path.abspath(video_path),
            "mask_video_path": os.path.abspath(mask_path),
            "output_path": os.path.abspath(output_path)
        }
        
        import requests
        print(f"Sending removal request to {diffsynth_url}...")
        res = requests.post(diffsynth_url, json=payload, timeout=600)
        if res.status_code != 200:
            raise HTTPException(500, f"DiffSynth Error: {res.text}")
            
        # Generate thumbnail
        thumb_path = os.path.join(THUMB_PATH, f"{output_filename}.jpg")
        generate_thumbnail(output_path, thumb_path)
        
        return {"status": "success", "filename": output_filename, "url": f"/videos/{output_filename}"}

    except Exception as e:
        print(f"Removal failed: {e}")
        raise HTTPException(500, str(e))

@app.post("/api/depth_predict")
def predict_depth_video(req: DepthPredictRequest):
    video_path = os.path.join(VIDEOS_PATH, sanitize_filename(req.video_name))
    if not os.path.exists(video_path): raise HTTPException(404, "Video not found")

    output_filename = f"depth_{sanitize_filename(req.video_name)}"
    output_path = os.path.join(VIDEOS_PATH, output_filename)
    
    # Check if already exists? (Optional caching)
    # For now, always re-predict or assume user wants to force it.
    
    try:
        depth_url = f"{wan_inference.DEPTH_SERVICE_URL}/depth"
        payload = {
            "video_path": os.path.abspath(video_path),
            "output_path": os.path.abspath(output_path)
        }
        
        import requests
        print(f"Sending depth prediction request to {depth_url}...")
        res = requests.post(depth_url, json=payload, timeout=600)
        if res.status_code != 200:
            raise HTTPException(500, f"Depth Service Error: {res.text}")
            
        # Transcode to H264 for browser compatibility
        temp_path = output_path + ".tmp.mp4"
        os.rename(output_path, temp_path)
        transcode_to_h264(temp_path, output_path)
        if os.path.exists(temp_path): os.remove(temp_path)

        # Generate thumbnail
        thumb_path = os.path.join(THUMB_PATH, f"{output_filename}.jpg")
        generate_thumbnail(output_path, thumb_path)
        
        return {"status": "success", "filename": output_filename, "url": f"/videos/{output_filename}"}
    except Exception as e:
        print(f"Depth prediction failed: {e}")
        raise HTTPException(500, str(e))

@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    return JOBS[job_id]

@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id in JOBS:
        del JOBS[job_id]
        return {"status": "deleted"}
    return {"status": "not_found"}

@app.post("/api/canvas/generate")
def generate_canvas_video(req: CanvasGenerateRequest, background_tasks: BackgroundTasks):
    # Call DiffSynth service V2
    video_path = os.path.join(VIDEOS_PATH, sanitize_filename(req.background_video))
    if not os.path.exists(video_path): raise HTTPException(404, "Background video not found")

    depth_path = os.path.join(VIDEOS_PATH, sanitize_filename(req.depth_video_path))
    if not os.path.exists(depth_path): raise HTTPException(404, "Depth video not found. Please run depth prediction.")
    
    edits_payload = []
    for edit in req.edits:
        instance_path = os.path.join(OUTPUT_DIR, sanitize_filename(edit.instance_image))
        if not os.path.exists(instance_path): 
            print(f"Warning: Instance {edit.instance_image} not found, skipping.")
            continue
            
        edits_payload.append({
            "frame_index": edit.frame_index,
            "instance_image_path": os.path.abspath(instance_path),
            "canvas_rect": edit.rect.dict(),
            "depth_value": edit.depth_value,
            "rotation": edit.rotation
        })
        
    if not edits_payload:
        raise HTTPException(400, "No valid edits provided")

    # Handle multiple videos
    video_count = req.video_count if req.video_count > 0 else 1
    
    import uuid
    job_id = str(uuid.uuid4())
    
    # We will store results as a list
    JOBS[job_id] = {
        "status": "running",
        "created_at": time.time(),
        "description": f"Generating {video_count} video(s)...",
        "total": video_count,
        "results": []
    }
    
    diffsynth_url = f"{wan_inference.DIFFSYNTH_SERVICE_URL}/generate"

    # Define the task wrapper for multiple generations
    def multiple_generation_task(job_id, base_payload, count, diffsynth_url):
        import requests
        import random
        try:
            pending_jobs = []
            
            # 1. Submit ALL jobs immediately
            for i in range(count):
                timestamp = int(time.time())
                output_filename = f"generated_{timestamp}_{i+1}.mp4"
                output_path = os.path.join(BASE_DIR, GENERATED_VIDEOS_DIR, output_filename)
                thumb_path = os.path.join(THUMB_PATH, f"{output_filename}.jpg")
                
                # Generate random seed
                seed = random.randint(0, 2**32 - 1)
                
                current_payload = base_payload.copy()
                current_payload["output_path"] = os.path.abspath(output_path)
                current_payload["seed"] = seed
                
                print(f"Job {job_id} [{i+1}/{count}]: Submitting request...")
                
                try:
                    res = requests.post(diffsynth_url, json=current_payload, timeout=10)
                    if res.status_code != 200:
                        raise Exception(f"Submission Failed: {res.text}")
                    
                    data = res.json()
                    service_job_id = data.get("job_id")
                    if not service_job_id:
                        raise Exception("No job_id returned")
                    
                    pending_jobs.append({
                        "service_job_id": service_job_id,
                        "output_filename": output_filename,
                        "output_path": output_path,
                        "thumb_path": thumb_path,
                        "index": i + 1
                    })
                    print(f"Job {job_id} [{i+1}/{count}]: Submitted (ID: {service_job_id})")
                    
                except Exception as submission_e:
                    print(f"Job {job_id} [{i+1}/{count}]: Submission Failed: {submission_e}")
                    JOBS[job_id]["results"].append({
                        "filename": output_filename,
                        "error": str(submission_e)
                    })

            # 2. Poll pending jobs in parallel
            poll_start = time.time()
            while pending_jobs:
                if time.time() - poll_start > 3600: # 1 hour timeout for batch
                     raise Exception("Batch generation timeout")
                
                # Check status for each pending job
                still_pending = []
                for p_job in pending_jobs:
                    sid = p_job["service_job_id"]
                    try:
                        status_res = requests.get(f"{wan_inference.DIFFSYNTH_SERVICE_URL}/job/{sid}", timeout=5)
                        if status_res.status_code != 200:
                            still_pending.append(p_job) # Retry next loop
                            continue
                            
                        info = status_res.json()
                        status = info.get("status")
                        
                        if status == "COMPLETED":
                            # Process Success
                            generate_thumbnail(p_job["output_path"], p_job["thumb_path"])
                            JOBS[job_id]["results"].append({
                                "filename": p_job["output_filename"],
                                "path": p_job["output_path"],
                                "url": f"/generated_videos/{p_job['output_filename']}"
                            })
                            print(f"Job {job_id} [{p_job['index']}/{count}]: COMPLETED")
                            
                        elif status == "FAILED":
                            # Process Failure
                            err_msg = info.get('error', 'Unknown Error')
                            JOBS[job_id]["results"].append({
                                "filename": p_job["output_filename"],
                                "error": err_msg
                            })
                            print(f"Job {job_id} [{p_job['index']}/{count}]: FAILED: {err_msg}")
                            
                        else:
                            # Still running
                            still_pending.append(p_job)
                            
                    except Exception as poll_e:
                        print(f"Polling error for {sid}: {poll_e}")
                        still_pending.append(p_job) # Keep trying
                
                pending_jobs = still_pending
                if pending_jobs:
                    time.sleep(2) # Wait before next poll cycle
            
            # After all done
            JOBS[job_id]["status"] = "success"
            
        except Exception as e:
            print(f"Job {job_id}: Fatal Error: {e}")
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["message"] = str(e)

    payload = {
        "video_path": os.path.abspath(video_path),
        "depth_video_path": os.path.abspath(depth_path),
        "edits": edits_payload,
        "model_type": req.model_type
    }
    
    background_tasks.add_task(multiple_generation_task, job_id, payload, video_count, diffsynth_url, )
    
    return {"status": "queued", "job_id": job_id}

@app.post("/api/vir/save_mask")
def save_mask_video(req: VideoSaveMaskRequest):
    mask_path = os.path.join(OUTPUT_PATH, sanitize_filename(req.mask_video_path))
    if not os.path.exists(mask_path):
        raise HTTPException(404, "Mask video not found")
    
    # Generate new filename
    original_base = os.path.splitext(sanitize_filename(req.original_video_name))[0]
    timestamp = int(time.time())
    new_filename = f"{original_base}_mask_{timestamp}.mp4"
    new_path = os.path.join(VIDEOS_PATH, new_filename)
    
    try:
        shutil.copy2(mask_path, new_path)
        
        # Generate thumbnail
        thumb_path = os.path.join(THUMB_PATH, f"{new_filename}.jpg")
        generate_thumbnail(new_path, thumb_path)
        
        return {"status": "success", "filename": new_filename, "url": f"/videos/{new_filename}"}
    except Exception as e:
        print(f"Save mask failed: {e}")
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

