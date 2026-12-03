import os
import io
import base64
import subprocess
import time
import numpy as np
from PIL import Image

from .app_logger import get_logger

logger = get_logger("pisco.video")

def sanitize_filename(filename: str) -> str:
    return os.path.basename(filename)

def decode_image(base64_string):
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    image_data = base64.b64decode(base64_string)
    return Image.open(io.BytesIO(image_data)).convert("RGB")

def apply_mask_to_image(image_pil, mask_np):
    image_np = np.array(image_pil)
    h, w = mask_np.shape[-2:]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = image_np
    rgba[..., 3] = (mask_np * 255).astype(np.uint8)
    return Image.fromarray(rgba)

def get_mask_overlay(mask_np):
    h, w = mask_np.shape[-2:]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    color = np.array([0, 255, 200]) 
    mask_indices = mask_np > 0
    rgba[mask_indices, :3] = color
    rgba[mask_indices, 3] = 128
    img = Image.fromarray(rgba)
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def transcode_to_h264(input_path: str, output_path: str):
    """
    核心转码逻辑：
    强制转换为 H.264 + AAC + yuv420p (浏览器兼容性最好)
    """
    cmd = [
        'ffmpeg', '-y', 
        '-i', input_path,
        '-c:v', 'libx264',      
        '-preset', 'fast',      
        '-pix_fmt', 'yuv420p',  # 关键：修复 Chrome/Safari 黑屏问题
        '-c:a', 'aac',          
        '-b:a', '128k',
        '-movflags', '+faststart', 
        output_path
    ]
    logger.info(f"Transcode start: {input_path} -> {output_path}")
    t0 = time.time()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        # 只留 stderr 末尾，ffmpeg 真正的报错在最后几行
        tail = "\n".join(result.stderr.strip().splitlines()[-15:])
        logger.error(f"Transcode FAILED ({input_path}): exit {result.returncode}\n{tail}")
        raise subprocess.CalledProcessError(result.returncode, cmd, stderr=result.stderr)
    logger.info(f"Transcode done in {time.time() - t0:.1f}s: {output_path} "
                f"({os.path.getsize(output_path)} bytes)")

def generate_thumbnail(video_path, thumb_path):
    cmd = [
        'ffmpeg', '-y', '-ss', '00:00:01', '-i', video_path,
        '-vframes', '1', '-q:v', '5', thumb_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not os.path.exists(thumb_path):
        # 视频不足 1s 时 -ss 00:00:01 取不到帧，回退到首帧
        cmd_first = [
            'ffmpeg', '-y', '-i', video_path,
            '-vframes', '1', '-q:v', '5', thumb_path
        ]
        result = subprocess.run(cmd_first, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0 or not os.path.exists(thumb_path):
            tail = "\n".join(result.stderr.strip().splitlines()[-8:])
            logger.warning(f"Thumbnail failed for {video_path}: exit {result.returncode}\n{tail}")
