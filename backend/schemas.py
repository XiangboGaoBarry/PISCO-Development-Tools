from typing import List
from pydantic import BaseModel

class Point(BaseModel):
    x: float
    y: float
    label: int

class SegmentationRequest(BaseModel):
    image_base64: str
    points: List[Point]
    image_id: str

class SaveRequest(BaseModel):
    image_base64: str
    points: List[Point]
    video_name: str
    timestamp: float

class DeleteRequest(BaseModel):
    filename: str

class FixVideoRequest(BaseModel):
    filename: str

class Rect(BaseModel):
    x: float
    y: float
    width: float
    height: float

class EditItem(BaseModel):
    frame_index: int
    instance_image: str
    rect: Rect
    depth_value: float
    rotation: float = 0.0

class CanvasGenerateRequest(BaseModel):
    background_video: str
    edits: List[EditItem]
    depth_video_path: str = "" # Path to depth video (or empty if not used/legacy, but V2 requires it)
    model_type: str = "standard" # "standard" or "advanced"
    video_count: int = 1

class DepthPredictRequest(BaseModel):
    video_name: str

# VIR Schemas
class VideoSessionRequest(BaseModel):
    video_name: str # Filename in videos directory

class VideoAddPointRequest(BaseModel):
    session_id: str
    frame_index: int
    points: List[Point]
    obj_id: int

class VideoPropagateRequest(BaseModel):
    session_id: str

class VideoRemoveRequest(BaseModel):
    video_name: str
    mask_video_path: str # Path to the generated mask video (relative or absolute)

class VideoAddTextPromptRequest(BaseModel):
    session_id: str
    text: str
    frame_index: int = 0

class VideoAddBoxPromptRequest(BaseModel):
    session_id: str
    frame_index: int
    x: float
    y: float
    width: float
    height: float
    obj_id: int
    label: int = 1

class VideoSaveMaskRequest(BaseModel):
    mask_video_path: str # Path to the generated mask video
    original_video_name: str # Name of original video for naming convention
