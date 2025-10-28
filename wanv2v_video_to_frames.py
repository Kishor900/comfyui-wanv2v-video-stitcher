# Video -> Images (batch) for ComfyUI
# - Accepts the "VIDEO" object produced by your Veo2/Veo3 nodes (e.g., VideoFromFile(BytesIO))
# - Decodes frames with PyAV
# - Returns a batched IMAGE tensor shaped [B, H, W, C], float32 in [0,1]
#
# Place this file in ComfyUI/custom_nodes/, then restart ComfyUI.

import io
from typing import Tuple, Any, Optional

import av
import torch
import numpy as np

class VideoToImages:
    """
    Inputs:
      - video (VIDEO): A video object (e.g., VideoFromFile from your Veo node), a BytesIO, or a file path (str)
      - start_frame (INT): 0-based index of the first frame to extract
      - end_frame (INT): 0-based inclusive index of the last frame to extract; -1 = till the end
      - stride (INT): Keep every Nth frame (1 = keep all)
      - max_frames (INT): Hard cap on number of frames to return (0 = unlimited)

    Output:
      - IMAGE: A batch of frames [B, H, W, C], float32 in [0,1]
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
            },
            "optional": {
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 10_000_000, "step": 1}),
                "end_frame": ("INT", {"default": -1, "min": -1, "max": 10_000_000, "step": 1}),
                "stride": ("INT", {"default": 1, "min": 1, "max": 10_000, "step": 1}),
                "max_frames": ("INT", {"default": 0, "min": 0, "max": 10_000_000, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "extract"
    CATEGORY = "video/utils"

    # ---- helpers ----

    def _resolve_source(self, video: Any):
        """
        Accept multiple possible 'video' shapes:
          - ComfyAPI's VideoFromFile: has get_stream_source()
          - BytesIO directly
          - str path
        Returns a source acceptable by av.open(...).
        """
        # Veo nodes return comfy_io.NodeOutput(VideoFromFile(...)) in some stacks;
        # unwrap if wrapped.
        # Try common 'value' attribute used by wrappers.
        if hasattr(video, "value"):
            video = video.value

        # If it looks like the ComfyAPI VideoFromFile, use its stream source
        if hasattr(video, "get_stream_source") and callable(getattr(video, "get_stream_source")):
            src = video.get_stream_source()
            # Ensure BytesIO is rewound
            if isinstance(src, io.BytesIO):
                src.seek(0)
            return src

        # If it's already a BytesIO
        if isinstance(video, io.BytesIO):
            video.seek(0)
            return video

        # If it's a file path (string/Path-like)
        if isinstance(video, (str, bytes)):
            return video

        # If it's a dict-like with raw bytes
        if isinstance(video, dict) and "bytes" in video:
            return io.BytesIO(video["bytes"])

        raise TypeError("Unsupported 'video' input type for VideoToImages node.")

    def _frame_to_tensor(self, frame: av.VideoFrame) -> torch.Tensor:
        """
        Convert a single PyAV frame to torch [H, W, C] float32 in [0,1], RGB.
        """
        arr = frame.to_ndarray(format="rgb24")  # H, W, 3, uint8
        t = torch.from_numpy(arr).to(torch.float32) / 255.0
        return t

    # ---- core ----

    def extract(
        self,
        video: Any,
        start_frame: int = 0,
        end_frame: int = -1,
        stride: int = 1,
        max_frames: int = 0,
    ) -> Tuple[torch.Tensor]:
        """
        Decode and return frames as a batch [B, H, W, C].
        """
        src = self._resolve_source(video)

        frames_out = []
        with av.open(src, mode="r") as container:
            # Select first video stream
            vstream = next((s for s in container.streams if s.type == "video"), None)
            if vstream is None:
                raise ValueError("No video stream found in provided input.")

            # Iterate & filter frames
            i = 0
            taken = 0
            for frame in container.decode(video=0):
                # Bounds
                if i < start_frame:
                    i += 1
                    continue
                if end_frame >= 0 and i > end_frame:
                    break
                # Stride
                if ((i - start_frame) % stride) != 0:
                    i += 1
                    continue

                # Convert and collect
                t = self._frame_to_tensor(frame)  # [H, W, 3]
                frames_out.append(t)
                taken += 1

                if max_frames > 0 and taken >= max_frames:
                    break

                i += 1

        if not frames_out:
            # Return an empty tensor with a reasonable shape if no frames extracted
            # (Comfy usually prefers a proper error; choose what fits your pipeline.)
            raise ValueError("No frames extracted (check start_frame/end_frame/stride).")

        # Stack to [B, H, W, C]
        batch = torch.stack(frames_out, dim=0)

        return (batch,)