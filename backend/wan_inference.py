import requests
import json
import os
import time

# Configuration for the external service
DIFFSYNTH_SERVICE_URL = "http://localhost:8001"
DEPTH_SERVICE_URL = "http://localhost:8002"

def load_wan_model():
    """
    Check if the separate DiffSynth service is reachable.
    """
    try:
        # We can try a simple health check or just assume it's there.
        # For now, just print a message that we expect the service to be running.
        print(f"WanVideo inference configured to use external service at {DIFFSYNTH_SERVICE_URL}")
    except Exception as e:
        print(f"Warning: Could not configure WanVideo service: {e}")

def generate_video(video_path, instance_image_path, canvas_rect, output_path):
    """
    Forward the generation request to the external DiffSynth service.
    Now uses polling for Async Queue.
    """
    url = f"{DIFFSYNTH_SERVICE_URL}/generate"
    
    payload = {
        "video_path": os.path.abspath(video_path),
        "instance_image_path": os.path.abspath(instance_image_path),
        "canvas_rect": canvas_rect,
        "output_path": os.path.abspath(output_path)
    }

    print(f"Sending generation job to {url}...")
    try:
        # 1. Submit Job
        response = requests.post(url, json=payload, timeout=10)
        
        if response.status_code != 200:
             raise RuntimeError(f"Service returned error {response.status_code}: {response.text}")
        
        job_data = response.json()
        job_id = job_data.get("job_id")
        if not job_id:
             raise RuntimeError(f"Service did not return a job_id: {response.text}")

        print(f"Job submitted. ID: {job_id}. Waiting for completion...")
        
        # 2. Poll for Result
        start_time = time.time()
        timeout = 600 # 10 minutes timeout
        
        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError("Timed out waiting for video generation")
            
            status_res = requests.get(f"{DIFFSYNTH_SERVICE_URL}/job/{job_id}", timeout=5)
            if status_res.status_code != 200:
                 print(f"Warning: Failed to check status: {status_res.status_code}")
                 time.sleep(2)
                 continue
            
            info = status_res.json()
            status = info.get("status")
            
            if status == "COMPLETED":
                # Success!
                print(f"Job {job_id} Completed!")
                # Optional: Check if output exists locally if filesystem is shared
                return output_path
            elif status == "FAILED":
                raise RuntimeError(f"Job failed: {info.get('error')}")
            else:
                # QUEUED or PROCESSING
                # print(f"Status: {status}...")
                time.sleep(2)
            
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Could not connect to DiffSynth service at {DIFFSYNTH_SERVICE_URL}. Please ensure 'diffsynth_service/main.py' is running on port 8001.")
    except Exception as e:
        raise RuntimeError(f"Generation failed: {str(e)}")
