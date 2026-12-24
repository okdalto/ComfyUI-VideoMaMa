"""
VideoMaMa ComfyUI Custom Nodes
Video matting with mask conditioning for ComfyUI

Installation:
    cd /path/to/ComfyUI/custom_nodes/
    git clone https://github.com/okdalto/ComfyUI-VideoMaMa.git

Then restart ComfyUI and the nodes will appear under the "VideoMaMa" category.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Web directory for custom frontend widgets
WEB_DIRECTORY = "./web/js"

# Register server routes for video frame extraction
try:
    import io
    import folder_paths
    from aiohttp import web
    from server import PromptServer
    from .utils.video_path import resolve_input_video, parse_frame_index

    @PromptServer.instance.routes.get("/videomama/video_frame")
    async def get_video_frame(request):
        """Return one frame of a video in the ComfyUI input directory as a JPEG image."""
        frame_index = parse_frame_index(request.query.get("frame", "0"))
        if frame_index is None:
            return web.Response(status=400, text="Invalid frame parameter")

        # Same answer for "not there" and "not allowed", and never repeat the requested path
        video_path = resolve_input_video(
            folder_paths.get_input_directory(),
            request.query.get("filename", "")
        )
        if video_path is None:
            return web.Response(status=404, text="Video not found in the ComfyUI input directory")

        try:
            import cv2
            from PIL import Image

            # Open video and extract frame
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return web.Response(status=500, text="Failed to open video file")

            # Seek to requested frame
            if frame_index > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

            ret, frame = cap.read()
            cap.release()

            if not ret or frame is None:
                return web.Response(status=500, text="Failed to read video frame")

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert to PIL Image and save to bytes
            img = Image.fromarray(frame_rgb)
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='JPEG', quality=90)
            img_bytes.seek(0)

            return web.Response(
                body=img_bytes.read(),
                content_type='image/jpeg',
                headers={'Cache-Control': 'private, max-age=3600'}
            )

        except ImportError as e:
            print(f"[VideoMaMa] Missing dependency for the frame preview: {e}")
            return web.Response(status=500, text="Missing dependency, see the ComfyUI console")
        except Exception as e:
            print(f"[VideoMaMa] Error extracting frame: {e}")
            return web.Response(status=500, text="Error extracting frame, see the ComfyUI console")

    print("[VideoMaMa] Registered /videomama/video_frame API endpoint")

except Exception as e:
    print(f"[VideoMaMa] Failed to register server routes: {e}")

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
