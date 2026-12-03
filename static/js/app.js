const { createApp, ref, onMounted, nextTick, computed } = Vue;
const BACKEND_URL = "";

createApp({
    setup() {
        const workspaceMode = ref('segment'); // 'segment' | 'canvas'

        const videos = ref([]);
        const generatedVideos = ref([]);
        const savedInstances = ref([]);
        const currentVideoName = ref(null);
        const currentVideoUrl = ref('');

        const videoRef = ref(null);
        const canvasRef = ref(null);
        const points = ref([]);
        const maskImage = ref(null);

        const loading = ref(false);
        const uploading = ref(false);
        const processingUpload = ref(false);
        const videoHasError = ref(false);
        const fixing = ref(false);
        const generating = ref(false);
        const selectedModel = ref('standard');
        const videoCount = ref(1);

        // --- Playback Controls State ---
        const isPlaying = ref(false);
        const currentTime = ref(0);
        const duration = ref(0);

        // --- Canvas State ---
        // canvasInstance replaced by activeInstance and keyframes
        const activeInstance = ref(null);
        const compositionKeyframes = ref([]); // List of { frame_index, instance_image, rect, depth_value }
        const compositionFps = ref(25); // Assume 25 or fetch?

        const canvasVideoRef = ref(null);
        const depthVideoRef = ref(null);
        const depthCanvasRef = ref(null);

        const depthVideoUrl = ref('');
        const predictingDepth = ref(false);
        const mousePos = ref({ x: 0, y: 0 }); // Track mouse for depth picking
        const hoverDepth = ref(null); // Track depth under mouse

        const dragOffset = ref({ x: 0, y: 0 });
        const isDragging = ref(false);
        const isResizing = ref(false);

        const displayTitle = computed(() => {
            return currentVideoName.value || 'Select a video';
        });

        const refreshData = async () => {
            try {
                const res = await fetch(`${BACKEND_URL}/api/videos`);
                const data = await res.json();
                videos.value = data.videos;
                generatedVideos.value = data.generated_videos || [];
                savedInstances.value = data.instances;
            } catch (e) { console.error(e); }
        };
        onMounted(() => refreshData());

        const selectVideo = (vid) => {
            currentVideoName.value = vid.name;
            currentVideoUrl.value = vid.url.split('?')[0];
            videoHasError.value = false;

            // Reset playback state
            isPlaying.value = false;
            currentTime.value = 0;
            duration.value = 0;

            clearPoints();
            activeInstance.value = null;
            compositionKeyframes.value = [];
            depthVideoUrl.value = '';
        };

        const handleVideoLoad = () => {
            videoHasError.value = false;
            setupCanvas();
        };

        const handleVideoError = (e) => {
            if (currentVideoName.value && videoRef.value.error) {
                console.warn("Video Playback Error:", videoRef.value.error);
                videoHasError.value = true;
            }
        };

        // --- Playback Logic ---
        const getActiveVideo = () => {
            if (workspaceMode.value === 'removal') return removalVideoRef.value;
            if (workspaceMode.value === 'canvas') return canvasVideoRef.value;
            return videoRef.value;
        };

        const formatTime = (seconds) => {
            if (!seconds || isNaN(seconds)) return "00:00";
            const m = Math.floor(seconds / 60);
            const s = Math.floor(seconds % 60);
            return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
        };

        const onLoadedMetadata = (e) => {
            // Update duration for the event source
            // But valid only if it's the active one?
            // Or just update global duration since we only show one video at a time
            if (e && e.target) duration.value = e.target.duration;
            else {
                const v = getActiveVideo();
                if (v) duration.value = v.duration;
            }
        };

        const onTimeUpdate = (e) => {
            if (e && e.target) {
                currentTime.value = e.target.currentTime;
                // Sync depth video if in canvas mode
                if (workspaceMode.value === 'canvas' && depthVideoRef.value) {
                    // Check if difference is large (seek)
                    if (Math.abs(depthVideoRef.value.currentTime - currentTime.value) > 0.1) {
                        depthVideoRef.value.currentTime = currentTime.value;
                    } else if (isPlaying.value && depthVideoRef.value.paused) {
                        depthVideoRef.value.play();
                    }
                }
            } else {
                const v = getActiveVideo();
                if (v) currentTime.value = v.currentTime;
            }
        };

        const togglePlay = () => {
            const v = getActiveVideo();
            if (!v) return;
            if (v.paused) {
                v.play();
                isPlaying.value = true;
            } else {
                v.pause();
                isPlaying.value = false;
            }
        };

        const handleSeek = (e) => {
            const val = parseFloat(e.target.value);
            const v = getActiveVideo();
            if (v) {
                v.currentTime = val;
                currentTime.value = val;
                if (workspaceMode.value === 'segment') clearMaskOnly();
                // Explicitly sync depth video on seek
                if (workspaceMode.value === 'canvas' && depthVideoRef.value) {
                    depthVideoRef.value.currentTime = val;
                }
            }
        };

        const onDepthSeeked = () => {
            // Force redraw hover depth when seeked manually
            if (workspaceMode.value === 'canvas') {
                // Trigger mouse move logic or a dummy move?
                // For now, next mouse move will update it.
            }
        };

        const fixVideoFormat = async () => {
            fixing.value = true;
            try {
                await fetch(`${BACKEND_URL}/api/fix_format`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ filename: currentVideoName.value })
                });

                setTimeout(() => {
                    alert("Transcoding request sent. Reloading video...");
                    // 去掉旧的 query 再加时间戳，避免 ?t=...?t=... 叠加
                    currentVideoUrl.value = currentVideoUrl.value.split('?')[0] + "?t=" + Date.now();
                    videoHasError.value = false;
                    fixing.value = false;
                }, 5000);

            } catch (e) {
                alert("Fix failed: " + e);
                fixing.value = false;
            }
        };

        const setupCanvas = () => {
            // Setup Segmentation Canvas
            if (videoRef.value && canvasRef.value) {
                const v = videoRef.value;
                const c = canvasRef.value;
                if (v.videoWidth && v.videoHeight) {
                    c.width = v.videoWidth;
                    c.height = v.videoHeight;
                    drawOverlay();
                }
            }
            // Setup Removal Canvas
            if (removalVideoRef.value && removalCanvasRef.value) {
                const v = removalVideoRef.value;
                const c = removalCanvasRef.value;
                if (v.videoWidth && v.videoHeight) {
                    c.width = v.videoWidth;
                    c.height = v.videoHeight;
                    // No persistent overlay state to redraw for removal currently, 
                    // but this ensures correct resolution for future draws
                }
            }
        };

        const getCursorPosition = (canvas, event, video) => {
            const rect = canvas.getBoundingClientRect();
            const v = video || videoRef.value;
            const elW = rect.width;
            const elH = rect.height;
            const vidW = v.videoWidth;
            const vidH = v.videoHeight;
            if (vidW === 0 || vidH === 0) return { x: 0, y: 0 };

            const scale = Math.min(elW / vidW, elH / vidH);
            const displayW = vidW * scale;
            const displayH = vidH * scale;
            const offsetX = (elW - displayW) / 2;
            const offsetY = (elH - displayH) / 2;
            const clientX = event.clientX - rect.left;
            const clientY = event.clientY - rect.top;
            const x = (clientX - offsetX) / scale;
            const y = (clientY - offsetY) / scale;
            return {
                x: Math.max(0, Math.min(x, vidW)),
                y: Math.max(0, Math.min(y, vidH))
            };
        };

        const handleCanvasClick = (e) => addPoint(e, 1);
        const handleRightClick = (e) => addPoint(e, 0);

        const addPoint = async (e, label) => {
            if (!currentVideoName.value) return;
            // 如果视频在播放，点击自动暂停方便抠图
            if (!videoRef.value.paused) {
                togglePlay();
            }

            const pos = getCursorPosition(canvasRef.value, e, videoRef.value);
            points.value.push({ x: pos.x, y: pos.y, label });
            drawOverlay();
            await runSegmentation();
        };

        const drawOverlay = () => {
            const ctx = canvasRef.value.getContext('2d');
            ctx.clearRect(0, 0, canvasRef.value.width, canvasRef.value.height);
            if (maskImage.value) ctx.drawImage(maskImage.value, 0, 0);
            points.value.forEach(p => {
                ctx.beginPath();
                ctx.arc(p.x, p.y, 8, 0, 2 * Math.PI);
                ctx.fillStyle = p.label === 1 ? '#4ade80' : '#f87171';
                ctx.lineWidth = 2;
                ctx.strokeStyle = 'black';
                ctx.fill();
                ctx.stroke();
            });
        };

        const runSegmentation = async () => {
            if (points.value.length === 0) return;
            loading.value = true;
            try {
                const t = document.createElement('canvas');
                t.width = videoRef.value.videoWidth;
                t.height = videoRef.value.videoHeight;
                t.getContext('2d').drawImage(videoRef.value, 0, 0);
                const b64 = t.toDataURL('image/jpeg', 0.85);

                const res = await fetch(`${BACKEND_URL}/api/segment`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        image_base64: b64,
                        points: points.value,
                        image_id: `${currentVideoName.value}_${videoRef.value.currentTime}`
                    })
                });
                const data = await res.json();
                if (data.mask_overlay) {
                    const img = new Image();
                    img.onload = () => { maskImage.value = img; drawOverlay(); loading.value = false; };
                    img.src = "data:image/png;base64," + data.mask_overlay;
                }
            } catch (e) { console.error(e); loading.value = false; }
        };

        const saveInstance = async () => {
            loading.value = true;
            try {
                const t = document.createElement('canvas');
                t.width = videoRef.value.videoWidth;
                t.height = videoRef.value.videoHeight;
                t.getContext('2d').drawImage(videoRef.value, 0, 0);
                const b64 = t.toDataURL('image/jpeg', 0.85);

                await fetch(`${BACKEND_URL}/api/save`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        image_base64: b64,
                        points: points.value,
                        video_name: currentVideoName.value,
                        timestamp: videoRef.value.currentTime
                    })
                });
                await refreshData();
            } catch (e) { alert("Error saving"); }
            finally { loading.value = false; }
        };

        const clearPoints = () => { points.value = []; maskImage.value = null; if (canvasRef.value) drawOverlay(); };
        const clearMaskOnly = () => clearPoints();

        const handleUpload = async (e) => {
            const file = e.target.files[0];
            if (!file) return;
            uploading.value = true;
            processingUpload.value = true;
            const formData = new FormData();
            formData.append('file', file);
            try {
                const res = await fetch(`${BACKEND_URL}/api/upload`, { method: 'POST', body: formData });
                if (!res.ok) {
                    const data = await res.json().catch(() => ({}));
                    alert("Upload failed: " + (data.detail || res.statusText));
                    throw new Error("Upload failed");
                }
                const { filename } = await res.json();
                // 后端在后台转码，轮询列表直到最终文件出现（最多 60s）
                for (let i = 0; i < 30; i++) {
                    await new Promise(r => setTimeout(r, 2000));
                    await refreshData();
                    if (videos.value.some(v => v.name === filename)) break;
                }
            } catch (err) { console.error(err); if (!err.message.includes("Upload failed")) alert("Upload failed: " + err); }
            finally { uploading.value = false; processingUpload.value = false; }
        };

        const deleteVideo = async (name) => {
            if (!confirm("Delete video?")) return;
            await fetch(`${BACKEND_URL}/api/delete_video`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filename: name })
            });
            if (currentVideoName.value === name) { currentVideoName.value = null; currentVideoUrl.value = ''; }
            refreshData();
        };

        const deleteInstance = async (name) => {
            if (!confirm("Delete saved object?")) return;
            await fetch(`${BACKEND_URL}/api/delete_instance`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filename: name })
            });
            refreshData();
        };

        const deleteGeneratedVideo = async (name) => {
            if (!confirm("Delete generated video?")) return;
            await fetch(`${BACKEND_URL}/api/delete_generated_video`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filename: name })
            });
            if (currentVideoName.value === name) { currentVideoName.value = null; currentVideoUrl.value = ''; }
            refreshData();
        };

        // --- Canvas Logic V2 ---

        const handleDragStart = (e, inst) => {
            e.dataTransfer.setData('text/plain', JSON.stringify(inst));
            e.dataTransfer.effectAllowed = 'copy';
        };

        const handleDrop = (e) => {
            e.preventDefault();
            const data = e.dataTransfer.getData('text/plain');
            if (!data) return;
            const inst = JSON.parse(data);

            const rect = e.currentTarget.getBoundingClientRect();
            const x = e.clientX - rect.left - 50;
            const y = e.clientY - rect.top - 50;

            // Create new active instance for editing
            activeInstance.value = {
                instance_image: inst.filename,
                rect: {
                    x: Math.max(0, x),
                    y: Math.max(0, y),
                    width: 150,
                    height: 150
                },
                rotation: 0,
                depth_value: 0.5, // Default depth
                frame_index: Math.round(currentTime.value * compositionFps.value)
            };
        };

        const saveKeyframe = () => {
            if (!activeInstance.value) return;
            // Update frame index to current time if user moved slider? 
            // Or stick to where they dropped it?
            // "User can move progress bar... place another".
            // So we use current time.
            const frame = Math.round(currentTime.value * compositionFps.value);
            activeInstance.value.frame_index = frame;

            // Push or Update?
            // If editing existing (how to track?), replace.
            // For now just push.
            compositionKeyframes.value.push(JSON.parse(JSON.stringify(activeInstance.value)));
            activeInstance.value = null; // Clear active
        };

        const cancelEdit = () => {
            activeInstance.value = null;
        };

        const selectKeyframe = (idx) => {
            // Load into active
            activeInstance.value = JSON.parse(JSON.stringify(compositionKeyframes.value[idx]));
            // Remove from list (move to edit mode)
            compositionKeyframes.value.splice(idx, 1);
            // Seek to that frame?
            // currentTime.value = activeInstance.value.frame_index / compositionFps.value;
            // handleSeek?
        };

        const isFrameVisible = (frameIdx) => {
            const currentFrame = Math.round(currentTime.value * compositionFps.value);
            return Math.abs(currentFrame - frameIdx) < 5; // Show if within 5 frames
        };

        const startDragInstance = (e) => {
            if (!activeInstance.value) return;
            isDragging.value = true;

            if (e.shiftKey) {
                // Rotation Mode
                const cx = activeInstance.value.rect.x + activeInstance.value.rect.width / 2;
                const cy = activeInstance.value.rect.y + activeInstance.value.rect.height / 2;

                // Get canvas position to calculate screen center
                // Assuming #workspace contains the relevant container or we use event.target logic
                // Simple approach: we need cx, cy in screen coordinates to compare with e.clientX/Y
                // activeInstance.rect is relative to the "relative border" container (832x480)
                // We need to find that container's bounding rect
                const container = document.querySelector('#workspace .relative.border');
                if (container) {
                    const rect = container.getBoundingClientRect();
                    const screenCx = rect.left + cx;
                    const screenCy = rect.top + cy;

                    const angle = Math.atan2(e.clientY - screenCy, e.clientX - screenCx);

                    dragOffset.value = {
                        type: 'rotate',
                        startAngle: angle,
                        initialRot: activeInstance.value.rotation || 0,
                        cx: screenCx,
                        cy: screenCy
                    };
                }
            } else {
                // Move Mode
                dragOffset.value = {
                    type: 'move',
                    x: e.clientX - activeInstance.value.rect.x,
                    y: e.clientY - activeInstance.value.rect.y
                };
            }
            window.addEventListener('mousemove', onDragInstance);
            window.addEventListener('mouseup', stopDragInstance);
        };

        const onDragInstance = (e) => {
            if (!isDragging.value || !activeInstance.value) return;

            if (dragOffset.value.type === 'rotate') {
                const angle = Math.atan2(e.clientY - dragOffset.value.cy, e.clientX - dragOffset.value.cx);
                const delta = angle - dragOffset.value.startAngle;
                activeInstance.value.rotation = (dragOffset.value.initialRot + delta * (180 / Math.PI));
            } else {
                const x = e.clientX - dragOffset.value.x;
                const y = e.clientY - dragOffset.value.y;
                activeInstance.value.rect.x = x;
                activeInstance.value.rect.y = y;
            }
        };

        const stopDragInstance = () => {
            isDragging.value = false;
            window.removeEventListener('mousemove', onDragInstance);
            window.removeEventListener('mouseup', stopDragInstance);
        };

        const startResizeInstance = (e) => {
            isResizing.value = true;
            dragOffset.value = { x: e.clientX, y: e.clientY };
            window.addEventListener('mousemove', onResizeInstance);
            window.addEventListener('mouseup', stopResizeInstance);
        };

        const onResizeInstance = (e) => {
            if (!isResizing.value || !activeInstance.value) return;
            const dx = e.clientX - dragOffset.value.x;
            const dy = e.clientY - dragOffset.value.y;
            activeInstance.value.rect.width = Math.max(20, activeInstance.value.rect.width + dx);
            activeInstance.value.rect.height = Math.max(20, activeInstance.value.rect.height + dy);
            dragOffset.value = { x: e.clientX, y: e.clientY };
        };

        const stopResizeInstance = () => {
            isResizing.value = false;
            window.removeEventListener('mousemove', onResizeInstance);
            window.removeEventListener('mouseup', stopResizeInstance);
        };

        const onCanvasMouseMove = (e) => {
            // Track mouse relative to canvas for depth picking
            const rect = e.currentTarget.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            mousePos.value = { x, y };

            // Update hover depth
            if (depthVideoUrl.value && depthVideoRef.value) {
                try {
                    const v = depthVideoRef.value;
                    const c = depthCanvasRef.value;
                    const ctx = c.getContext('2d');
                    ctx.drawImage(v, 0, 0, c.width, c.height);
                    const pixel = ctx.getImageData(x, y, 1, 1).data;
                    hoverDepth.value = pixel[0]; // 0-255
                } catch (err) {
                    console.warn("Could not read depth:", err);
                    hoverDepth.value = null;
                }
            } else {
                hoverDepth.value = null;
            }
        };

        const pickDepthFromMouse = () => {
            if (!depthVideoUrl.value || !depthVideoRef.value || !activeInstance.value) {
                alert("Load depth video first");
                return;
            }
            // Draw current frame of depth video to canvas to read pixel
            const v = depthVideoRef.value;
            const c = depthCanvasRef.value;
            const ctx = c.getContext('2d');
            ctx.drawImage(v, 0, 0, c.width, c.height);

            // Pick at center of instance?
            const cx = activeInstance.value.rect.x + activeInstance.value.rect.width / 2;
            const cy = activeInstance.value.rect.y + activeInstance.value.rect.height / 2;

            const pixel = ctx.getImageData(cx, cy, 1, 1).data;
            activeInstance.value.depth_value = pixel[0];
        };

        const predictDepth = async () => {
            if (!currentVideoName.value) return;
            predictingDepth.value = true;
            try {
                const res = await fetch(`${BACKEND_URL}/api/depth_predict`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ video_name: currentVideoName.value })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    // Load depth video
                    depthVideoUrl.value = data.url;
                } else {
                    alert("Depth prediction error: " + data.message);
                }
            } catch (e) { alert("Error: " + e); }
            finally { predictingDepth.value = false; }
        };

        const generateComposition = async () => {
            if (!currentVideoName.value) return;
            // Include active instance if any?
            if (activeInstance.value) saveKeyframe();

            if (compositionKeyframes.value.length === 0) {
                alert("Add at least one object!");
                return;
            }

            if (!depthVideoUrl.value) {
                if (!confirm("Depth video not loaded (or prediction failed). Proceeding might fail. Continue?")) return;
            }

            const depthName = depthVideoUrl.value.split('/').pop();

            generating.value = true;
            try {
                const req = {
                    background_video: currentVideoName.value,
                    depth_video_path: depthName,
                    edits: compositionKeyframes.value,
                    model_type: selectedModel.value,
                    video_count: videoCount.value
                };

                const res = await fetch(`${BACKEND_URL}/api/canvas/generate`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(req)
                });
                const data = await res.json();

                if (data.status === 'queued') {
                    // Start job
                    jobs.value.push({
                        id: data.job_id,
                        status: 'running',
                        description: `Generating video...`,
                        createdAt: Date.now()
                    });

                    alert("Job Started! You can continue working.");
                    compositionKeyframes.value = []; // Clear current buffer so user can start new one
                } else if (data.status === 'success') {
                    // Fallback if sync (old backend?)
                    alert("Video generated!");
                    refreshData();
                    compositionKeyframes.value = [];
                } else {
                    alert("Failed: " + (data.message || data.detail));
                }

            } catch (e) {
                alert("Error: " + e);
            } finally {
                generating.value = false;
            }
        };


        // --- VIR Logic ---
        const removalSessionId = ref(null);
        const removalMaskVideo = ref(null); // Filename of generated mask video
        const removalMaskVideoUrl = ref(''); // Full URL for the hidden video element
        const removalVideoRef = ref(null);
        const removalMaskVideoRef = ref(null);
        const removalCanvasRef = ref(null);
        let animationFrameId = null;

        // Sync Logic
        const onRemovalPlay = () => {
            if (removalMaskVideoRef.value) removalMaskVideoRef.value.play();
            startOverlayLoop();
        };
        const onRemovalPause = () => {
            if (removalMaskVideoRef.value) removalMaskVideoRef.value.pause();
            cancelAnimationFrame(animationFrameId);
            // Draw one last frame to ensure sync
            drawMaskOverlayFrame();
        };
        const onRemovalSeek = () => {
            if (removalMaskVideoRef.value && removalVideoRef.value) {
                removalMaskVideoRef.value.currentTime = removalVideoRef.value.currentTime;
                // Draw immediately after seek
                requestAnimationFrame(drawMaskOverlayFrame);
            }
        };

        const startOverlayLoop = () => {
            const loop = () => {
                drawMaskOverlayFrame();
                if (!removalVideoRef.value.paused) {
                    animationFrameId = requestAnimationFrame(loop);
                }
            };
            loop();
        };

        const drawMaskOverlayFrame = () => {
            const v = removalVideoRef.value;
            const m = removalMaskVideoRef.value;
            const c = removalCanvasRef.value;
            if (!v || !m || !c) return;

            const ctx = c.getContext('2d');
            ctx.clearRect(0, 0, c.width, c.height);

            // 1. Draw points if any (optional, reusing existing logic if points stored)
            // But main goal is mask video overlay

            // 2. Draw Mask Video Overlay
            if (removalMaskVideoUrl.value && !m.paused || m.readyState >= 2) {
                ctx.save();
                ctx.globalAlpha = 0.6; // Semi-transparent
                // Tinting? The mask video is B&W.
                // To make it red/green, we might need composite operations or just show B&W as overlay.
                // User requirement: "visualize... segmentation map".
                // Simple overlay is fine.
                // If we want colored, we need offscreen canvas processing (multiply color).
                // Let's stick to screen blending or simple overlay for performance first.
                // "screen" blend mode makes white parts show up bright, black parts transparent? 
                // Actually Screen mode: Black is transparent. White is white.
                // If mask video is black background, white mask.
                ctx.globalCompositeOperation = 'screen';
                ctx.drawImage(m, 0, 0, c.width, c.height);
                ctx.restore();
            }
        };

        // ... startRemovalSession ...
        // const removalCanvasRef = ref(null); -- REMOVED
        const processingRemoval = ref(false);
        const removalFps = ref(25); // Default, updated on session start
        const interactionMode = ref('click'); // 'click', 'box'
        const textPrompt = ref('');
        const dragStart = ref(null);
        // isDragging already declared at line 36. Reusing it.
        // If we want separate dragging state for removal canvas, we should rename it or ensure they don't conflict.
        // Since we are in the same component setup, they share state. 
        // Line 36: const isDragging = ref(false); used for Canvas Instance dragging.
        // We can reuse, but better to have separate if they are independent.
        // But `isDragging` is top level.
        // Let's use `isRemovalDragging` to avoid conflict.
        const isRemovalDragging = ref(false);

        const startRemovalSession = async () => {
            if (!currentVideoName.value) return;

            // Reset State for Restart
            if (removalSessionId.value) {
                if (!confirm("Start new session? Current points will be cleared.")) return;
                // Reset internal state
                removalSessionId.value = null;
                removalMaskVideo.value = null;
                removalMaskVideoUrl.value = '';
                // Clear canvas points visualization if any (though currently drawn on frame update)
                // We might need to ensure backend clears session too, but backend creates new session on request.
            }

            processingRemoval.value = true;
            try {
                const res = await fetch(`${BACKEND_URL}/api/segment/video/start`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ video_name: currentVideoName.value })
                });
                const data = await res.json();

                if (!res.ok) {
                    alert("Error starting session: " + (data.detail || JSON.stringify(data)));
                    return;
                }

                if (data.session_id) {
                    removalSessionId.value = data.session_id;
                    removalFps.value = data.fps || 25;
                    // alert("Session Started! Navigate frames and click to select object.");
                }
            } catch (e) { alert("Error starting session: " + e); }
            finally { processingRemoval.value = false; }
        };

        const handleRemovalClick = async (e) => {
            await addRemovalPoint(e, 1);
        };

        const handleRemovalRightClick = async (e) => {
            await addRemovalPoint(e, 0);
        };

        const addTextPrompt = async () => {
            if (!removalSessionId.value) { alert("Start a session first"); return; }
            try {
                const res = await fetch('/api/segment/video/add_text', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_id: removalSessionId.value,
                        text: textPrompt.value,
                        frame_index: 0
                    })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    alert("Text prompt added!");
                    textPrompt.value = '';
                } else {
                    alert("Failed: " + data.message);
                }
            } catch (e) { alert("Error: " + e); }
        };

        const handleRemovalCanvasMouseDown = (e) => {
            if (interactionMode.value === 'box') {
                const v = removalVideoRef.value;
                const pos = getCursorPosition(removalCanvasRef.value, e, v);
                dragStart.value = pos;
                isRemovalDragging.value = true;
            }
        };

        const handleRemovalCanvasMouseUp = async (e) => {
            if (interactionMode.value === 'box' && isRemovalDragging.value) {
                isRemovalDragging.value = false;
                const v = removalVideoRef.value;
                const pos = getCursorPosition(removalCanvasRef.value, e, v);
                const start = dragStart.value;
                const x = Math.min(start.x, pos.x);
                const y = Math.min(start.y, pos.y);
                const width = Math.abs(pos.x - start.x);
                const height = Math.abs(pos.y - start.y);

                if (width < 5 || height < 5) return;

                const frameIdx = Math.round(v.currentTime * removalFps.value);
                try {
                    const res = await fetch('/api/segment/video/add_box', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            session_id: removalSessionId.value,
                            frame_index: frameIdx,
                            x, y, width, height,
                            obj_id: 1,
                            label: 1
                        })
                    });
                    const data = await res.json();
                    if (data.status === 'success') console.log("Box prompt added");
                } catch (err) { console.error(err); }
            } else if (interactionMode.value === 'click') {
                addRemovalPoint(e, 1); // Use original logic if click mode
            }
        };

        const addRemovalPoint = async (e, label) => {
            if (!removalSessionId.value) {
                alert("Please click 'Start Session' first.");
                return;
            }
            // Pause if playing
            const v = removalVideoRef.value;
            if (v && !v.paused) v.pause();

            const pos = getCursorPosition(removalCanvasRef.value, e, v);
            // Frame index? 
            // removalVideoRef.currentTime / duration * fps?
            // Better: currentTime * fps. FPS used in backend is stored in session.
            // We can approximate or just send frame index?
            // Backend stored FPS. We need it.
            // Let's assume 25fps for now or try to get it from formatted time?
            // Better: use current time and let backend map to frame if possible?
            // Unfortuantely `add_video_points` asks for `frame_index`.
            // Let's assume standard variable frame rate or just use time * 25.
            // Or better, calculate from duration and frame count... but we don't have frame count easily in JS.
            // Let's look at `start_video_session` response. It returned W, H. We didn't return FPS/FrameCount.
            // I'll update it to use a safe estimate: index = Math.round(currentTime * 25).
            // NOTE: This might be slightly off if video is not 25fps.
            // But SAM3 treats video as sequence of frames. 


            const frameIdx = Math.round(v.currentTime * removalFps.value);

            processingRemoval.value = true;
            try {
                const res = await fetch(`${BACKEND_URL}/api/segment/video/add_points`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_id: removalSessionId.value,
                        frame_index: frameIdx,
                        points: [{ x: pos.x, y: pos.y, label }],
                        obj_id: 1 // Use 1 as default object ID
                    })
                });
                const data = await res.json();

                if (!res.ok) {
                    alert("Error adding point: " + (data.detail || JSON.stringify(data)));
                    return;
                }

                if (data.mask_overlay) {
                    const img = new Image();
                    img.onload = () => {
                        const ctx = removalCanvasRef.value.getContext('2d');
                        ctx.clearRect(0, 0, removalCanvasRef.value.width, removalCanvasRef.value.height);
                        ctx.drawImage(img, 0, 0);

                        // Draw point
                        ctx.beginPath();
                        ctx.arc(pos.x, pos.y, 5, 0, 2 * Math.PI);
                        ctx.fillStyle = label ? 'lime' : 'red';
                        ctx.fill();
                    };
                    img.src = "data:image/png;base64," + data.mask_overlay;
                }
            } catch (e) { console.error(e); alert("Error: " + e); }
            finally { processingRemoval.value = false; }
        };

        const propagateMask = async () => {
            if (!removalSessionId.value) return;
            processingRemoval.value = true;
            try {
                const res = await fetch(`${BACKEND_URL}/api/segment/video/propagate`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ session_id: removalSessionId.value })
                });
                const data = await res.json();

                if (!res.ok) {
                    alert("Propagation failed: " + (data.detail || JSON.stringify(data)));
                    return;
                }

                if (data.status === 'success') {
                    removalMaskVideo.value = data.mask_video;
                    removalMaskVideoUrl.value = data.mask_video_url; // Triggers video load
                    alert(`Propagation Complete! processed ${data.frames_processed} frames. Ready to remove.`);

                    // Force a draw once metadata loaded? 
                    // Video element will handle loading. We can just wait for user to play.
                    // Or auto-seek mask video to match current time
                    nextTick(() => {
                        if (removalMaskVideoRef.value && removalVideoRef.value) {
                            removalMaskVideoRef.value.currentTime = removalVideoRef.value.currentTime;
                            setTimeout(drawMaskOverlayFrame, 500); // Delay for seek
                        }
                    });
                }
            } catch (e) { alert("Propagation failed: " + e); }
            finally { processingRemoval.value = false; }
        };

        const removeObject = async () => {
            if (!removalMaskVideo.value) return;
            processingRemoval.value = true;
            try {
                const res = await fetch(`${BACKEND_URL}/api/vir/remove`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        video_name: currentVideoName.value,
                        mask_video_path: removalMaskVideo.value
                    })
                });
                const data = await res.json();

                if (!res.ok) {
                    alert("Removal failed: " + (data.detail || JSON.stringify(data)));
                    return;
                }

                if (data.status === 'success') {
                    alert("Object Removed! New video saved to library.");
                    refreshData();
                }
            } catch (e) { alert("Removal failed: " + e); }
            finally { processingRemoval.value = false; }
        };

        const saveMaskVideo = async () => {
            if (!removalMaskVideo.value) return;
            // Ask for confirmation? Nah, just save.
            try {
                const res = await fetch(`${BACKEND_URL}/api/vir/save_mask`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        mask_video_path: removalMaskVideo.value,
                        original_video_name: currentVideoName.value
                    })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    alert("Mask video saved to library as: " + data.filename);
                    refreshData();
                } else {
                    alert("Save failed: " + (data.message || data.detail));
                }
            } catch (e) { alert("Error saving mask: " + e); }
        };

        // Frame Navigation
        const prevFrame = () => {
            const v = removalVideoRef.value || videoRef.value;
            if (v) v.currentTime = Math.max(0, v.currentTime - 0.04);
        };
        const nextFrame = () => {
            if (v) v.currentTime = Math.min(v.duration, v.currentTime + 0.04);
        };

        // --- Clipboard & Controls Logic ---
        const clipboard = ref(null);

        onMounted(() => {
            window.addEventListener('keydown', handleGlobalKeydown);
        });

        // Computed to determine if controls should be at top
        const controlsAtTop = computed(() => {
            if (!activeInstance.value) return false;
            // If bottom of instance (y + height) is > 400 (canvas height 480 - 80 margin), flip to top
            const bottomY = activeInstance.value.rect.y + activeInstance.value.rect.height;
            return bottomY > 440;
        });

        const handleGlobalKeydown = (e) => {
            if (workspaceMode.value !== 'canvas') return;

            // Copy
            if ((e.ctrlKey || e.metaKey) && e.key === 'c') {
                if (activeInstance.value) {
                    clipboard.value = JSON.parse(JSON.stringify(activeInstance.value));
                }
            }
            // Paste
            if ((e.ctrlKey || e.metaKey) && e.key === 'v') {
                if (clipboard.value) {
                    if (activeInstance.value) saveKeyframe(); // save current first

                    const newInst = JSON.parse(JSON.stringify(clipboard.value));
                    // Check bounds to shift slightly
                    newInst.rect.x += 20;
                    newInst.rect.y += 20;

                    activeInstance.value = newInst;
                }
            }
        };


        // --- Job System ---
        const jobs = ref([]); // List of { id, status, description, error? }

        const pollJobs = async () => {
            const activeJobs = jobs.value.filter(j => j.status === 'running');
            if (activeJobs.length === 0) return;

            for (const job of activeJobs) {
                try {
                    const res = await fetch(`${BACKEND_URL}/api/jobs/${job.id}`);
                    if (res.status === 404) {
                        job.status = 'failed';
                        job.error = "Job lost";
                        continue;
                    }
                    const data = await res.json();
                    if (data.status !== 'running') {
                        job.status = data.status;
                        if (data.status === 'success') {
                            alert(`Job Complete: ${job.description}`);
                            refreshData();
                        } else if (data.status === 'failed') {
                            job.error = data.message;
                            alert(`Job Failed: ${data.message}`);
                        }
                    }
                } catch (e) { console.error("Poll error", e); }
            }
        };

        // Poll every 2 seconds
        setInterval(pollJobs, 2000);

        return {
            workspaceMode,
            videos, savedInstances, currentVideoName, currentVideoUrl,
            videoRef, canvasRef, points, loading, uploading, processingUpload,
            videoHasError, fixing, generating, selectedModel, videoCount,
            displayTitle,
            refreshData, selectVideo, handleVideoLoad, handleVideoError, fixVideoFormat,
            handleCanvasClick, handleRightClick, clearPoints, clearMaskOnly, saveInstance,
            handleUpload, deleteVideo, deleteInstance,
            // New Controls
            activeInstance, compositionKeyframes, startDragInstance, startResizeInstance, handleDragStart, handleDrop,
            saveKeyframe, cancelEdit, selectKeyframe, isFrameVisible,
            depthVideoUrl, predictingDepth, predictDepth, pickDepthFromMouse, onCanvasMouseMove, hoverDepth,
            canvasVideoRef, depthVideoRef, depthCanvasRef,
            generateComposition,
            isPlaying, currentTime, duration,
            getSavedInstanceUrl: (filename) => `${BACKEND_URL}/outputs/${filename}`,
            togglePlay, handleSeek, onTimeUpdate, onLoadedMetadata, formatTime,
            // VIR
            removalSessionId, removalMaskVideo, removalVideoRef, removalCanvasRef, processingRemoval,
            startRemovalSession, handleRemovalClick, handleRemovalRightClick, propagateMask, removeObject, saveMaskVideo,
            prevFrame, nextFrame,
            interactionMode, textPrompt, addTextPrompt, handleRemovalCanvasMouseDown, handleRemovalCanvasMouseUp,
            removalMaskVideoRef, removalMaskVideoUrl, onRemovalPlay, onRemovalPause, onRemovalSeek,
            controlsAtTop,
            jobs,
            generatedVideos, deleteGeneratedVideo
        };
    }
}).mount('#app');
