import os
import threading
import torch
import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

class InferenceState:
    def __init__(self):
        self.last_image_id = None
        self.inference_state = None
        self.lock = threading.Lock() 

state_cache = InferenceState()
model = None
processor = None

def load_sam3_model():
    global model, processor
    print("Loading SAM 3 Model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"

    try:
        model = build_sam3_image_model(bpe_path=bpe_path, enable_inst_interactivity=True)
        processor = Sam3Processor(model)
        model.to(device)
        print(f"SAM 3 Loaded on {device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Ensure sam3 is installed and bpe_path is correct.")

video_predictor = None
video_predictor_loading_error = None

def load_sam3_video_model():
    global video_predictor, video_predictor_loading_error
    if video_predictor is not None:
        return

    print("Loading SAM 3 Video Predictor...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # sam3_root logic
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        from sam3.model_builder import build_sam3_video_predictor
        gpus_to_use = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        
        video_predictor = build_sam3_video_predictor(
            gpus_to_use=gpus_to_use,
        )
        print(f"SAM 3 Video Predictor Loaded on {gpus_to_use}")
        video_predictor_loading_error = None
    except Exception as e:
        print(f"Error loading video predictor: {e}")
        video_predictor_loading_error = str(e)

# Video Session State Management
session_meta = {} # {session_id: {'width': int, 'height': int, 'video_path': str}}

import cv2
import numpy as np
import uuid

def start_video_session(video_path):
    load_sam3_video_model()
    if video_predictor is None:
        msg = "Video predictor not available."
        if video_predictor_loading_error:
            msg += f" Load Error: {video_predictor_loading_error}"
        raise RuntimeError(msg)
    
    # Get dimensions
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=video_path,
        )
    )
    session_id = response["session_id"]
    session_meta[session_id] = {
        'width': width, 
        'height': height, 
        'video_path': video_path,
        'fps': fps if fps > 0 else 25.0
    }
    return session_id, width, height, fps

def add_video_points(session_id, frame_idx, points, labels, obj_id):
    if session_id not in session_meta:
        raise ValueError("Invalid session ID")
    
    meta = session_meta[session_id]
    w, h = meta['width'], meta['height']
    
    # Normalize points [x, y] -> [x/w, y/h]
    # Ensure W and H are floats to avoid integer division issues (though in Py3 it's fine, but good practice).
    w, h = float(w), float(h)
    norm_points = [[p[0]/w, p[1]/h] for p in points]
    
    # Needs to be a tensor of shape [N, 2]
    points_tensor = torch.tensor(norm_points, dtype=torch.float32)
    # Labels needs to be a tensor of shape [N]
    labels_tensor = torch.tensor(labels, dtype=torch.int32)
    
    print(f"DEBUG: Session={session_id}, Frame={frame_idx}, Obj={obj_id}")
    print(f"DEBUG: Points (Norm)={norm_points}")
    print()
    
    # WORKAROUND v2: Pre-populate cached_frame_outputs to avoid Assertion Error in sam3 (bug in interactive mode)
    # AND set previous_stages_out so propagation knows there is a prompt.
    try:
        if hasattr(video_predictor, "_ALL_INFERENCE_STATES") and session_id in video_predictor._ALL_INFERENCE_STATES:
            session = video_predictor._ALL_INFERENCE_STATES[session_id]
            inference_state = session["state"]
            
            # Fix 1: Cache assertion
            if "cached_frame_outputs" in inference_state:
                f_idx = int(frame_idx)
                if f_idx not in inference_state["cached_frame_outputs"]:
                    inference_state["cached_frame_outputs"][f_idx] = {}
            
            # Fix 2: Propagation "No prompts" error
            if "previous_stages_out" in inference_state:
                f_idx = int(frame_idx)
                if inference_state["previous_stages_out"][f_idx] is None:
                    inference_state["previous_stages_out"][f_idx] = "_THIS_FRAME_HAS_OUTPUTS_"
                    
    except Exception as e:
        print(f"Warning: Failed to apply cache workaround: {e}")

    try:
        # Fix 3: Wrap in autocast to handle potential BFloat16/Float mismatch after propagation
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            response = video_predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=int(frame_idx),
                    points=points_tensor,
                    point_labels=labels_tensor,
                    obj_id=int(obj_id),
                )
            )
        
        raw_outputs = response["outputs"]
        if "out_obj_ids" in raw_outputs and "out_binary_masks" in raw_outputs:
            reformatted_outputs = {}
            out_obj_ids = raw_outputs["out_obj_ids"]
            out_masks = raw_outputs["out_binary_masks"]
            
            # Iterate and Map
            for idx, oid in enumerate(out_obj_ids):
                if idx < len(out_masks):
                    mask = out_masks[idx]
                    
                    # Convert to numpy if needed
                    if isinstance(mask, torch.Tensor):
                        mask = mask.squeeze().cpu().numpy()
                    elif isinstance(mask, np.ndarray):
                        pass
                    
                    # Resize to match video dimensions for correct overlay
                    if mask.ndim >= 2:
                        h_mask, w_mask = mask.shape[-2:]
                        if h_mask != h or w_mask != w:
                             try:
                                 mask = cv2.resize(mask.astype(np.uint8), (int(w), int(h)), interpolation=cv2.INTER_NEAREST)
                             except Exception as e:
                                 print(f"Warning: Failed to resize output mask: {e}")
                    
                    reformatted_outputs[int(oid)] = mask
            
            return reformatted_outputs
        else:
            return raw_outputs

    except RuntimeError as e:
        raise e

def add_video_text(session_id, text, frame_idx=0):
    if session_id not in session_meta:
        raise ValueError("Invalid session ID")
    
    print(f"DEBUG: Adding Text Prompt: '{text}' at frame {frame_idx}")
    response = video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=int(frame_idx),
            text=text,
        )
    )
    return response["outputs"]

def add_video_box(session_id, frame_idx, x, y, width, height, obj_id, label=1):
    if session_id not in session_meta:
        raise ValueError("Invalid session ID")
    
    meta = session_meta[session_id]
    w, h = float(meta['width']), float(meta['height'])
    
    # Normalize
    nx = x / w
    ny = y / h
    nw = width / w
    nh = height / h
    
    box_tensor = torch.tensor([[nx, ny, nw, nh]], dtype=torch.float32)
    label_tensor = torch.tensor([label], dtype=torch.long)
    
    if torch.cuda.is_available():
        box_tensor = box_tensor.cuda()
        label_tensor = label_tensor.cuda()

    print(f"DEBUG: Adding Box Prompt: {nx:.2f},{ny:.2f},{nw:.2f},{nh:.2f} at frame {frame_idx}")

    response = video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=int(frame_idx),
            boxes_xywh=box_tensor,
            box_labels=label_tensor,
        )
    )
    return response["outputs"]

def propagate_video(session_id, output_mask_path, output_viz_path=None):
    """
    Propagate masks, generate a black-and-white mask video, and optionally a cutout video.
    """
    if session_id not in session_meta:
        raise ValueError("Invalid session ID")
    
    meta = session_meta[session_id]
    w, h = meta['width'], meta['height']
    fps = meta['fps']
    
    outputs_per_frame = {}
    
    # Propagate
    # Using 'propagate_in_video' request
    # Propagate
    # Using 'propagate_in_video' request
    # Fix: Wrap in autocast to avoid BFloat16/Float mismatch error during propagation (bias add)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for response in video_predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
            )
        ):
            outputs_per_frame[response["frame_index"]] = response["outputs"]

    # Generate Mask Videos using OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Binary Mask Writer (Model Input) - Always Color compatible (3 channels B&W)
    out_binary = cv2.VideoWriter(output_mask_path, fourcc, fps, (w, h), isColor=True)
    
    # Visual Cutout Writer (User Preview)
    out_viz = None
    if output_viz_path:
        out_viz = cv2.VideoWriter(output_viz_path, fourcc, fps, (w, h), isColor=True)
    
    # Sort frames
    sorted_frames = sorted(outputs_per_frame.keys())
    if not sorted_frames:
         out_binary.release()
         if out_viz: out_viz.release()
         return 0
         
    max_frame = sorted_frames[-1]
    
    # Open original video to extract foreground
    video_path = meta['video_path']
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path} for propagation output generation.")
    
    for i in range(max_frame + 1):
        ret, frame_bgr = cap.read()
        if not ret:
            print(f"Warning: Could not read frame {i} from original video.")
            frame_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Ensure frame size matches
        if frame_bgr.shape[0] != h or frame_bgr.shape[1] != w:
            frame_bgr = cv2.resize(frame_bgr, (w, h))

        if i in outputs_per_frame:
            frame_outputs = outputs_per_frame[i]
            # Combine masks
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            
            # Parse SAM3 Output
            if "out_obj_ids" in frame_outputs and "out_binary_masks" in frame_outputs:
                out_obj_ids = frame_outputs["out_obj_ids"]
                out_masks = frame_outputs["out_binary_masks"]
                
                for idx, oid in enumerate(out_obj_ids):
                    if idx < len(out_masks):
                        m = out_masks[idx]
                        if isinstance(m, torch.Tensor):
                            m = m.squeeze().cpu().numpy()
                        elif isinstance(m, np.ndarray):
                            pass
                            
                        if m.ndim < 2: continue
                        
                        if m.shape[0] != h or m.shape[1] != w:
                            try:
                                m = cv2.resize(m.astype(np.uint8), (int(w), int(h)), interpolation=cv2.INTER_NEAREST)
                            except Exception as e:
                                print(f"Resize failed: {e}")
                                continue
                        
                        combined_mask = np.maximum(combined_mask, (m > 0).astype(np.uint8))
            else:
                # Fallback
                for obj_id, mask_data in frame_outputs.items():
                    if isinstance(mask_data, torch.Tensor):
                         m = mask_data.squeeze().cpu().numpy()
                    elif isinstance(mask_data, np.ndarray):
                         m = mask_data
                    else: continue
                         
                    if m.ndim < 2: continue
                    
                    if m.shape[0] != h or m.shape[1] != w:
                         try:
                             m = cv2.resize(m.astype(np.uint8), (int(w), int(h)), interpolation=cv2.INTER_NEAREST)
                         except: continue
                    
                    combined_mask = np.maximum(combined_mask, (m > 0).astype(np.uint8))
            
            # 1. Write Binary Mask (White object, Black background)
            # combined_mask is 0/1, so * 255
            binary_frame = cv2.cvtColor(combined_mask * 255, cv2.COLOR_GRAY2BGR)
            out_binary.write(binary_frame)

            # 2. Write Visual Cutout (Color object, Black background)
            if out_viz:
                masked_frame = np.zeros_like(frame_bgr)
                valid_mask = combined_mask > 0
                if valid_mask.any():
                    masked_frame[valid_mask] = frame_bgr[valid_mask]
                out_viz.write(masked_frame)

        else:
            # Empty frame (Black)
            black_frame = np.zeros((h, w, 3), dtype=np.uint8)
            out_binary.write(black_frame)
            if out_viz:
                out_viz.write(black_frame)
            
    cap.release()
    out_binary.release()
    if out_viz: out_viz.release()
    return len(outputs_per_frame) 
