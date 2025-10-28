# Wanv2vControlnetManager package entrypoint (with error logging)
import os, traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    from .numbered_batch_debugger import NumberedBatchDebugger
    from .wanv2v_iter_control_group import WanV2VIterControlGroup
    from .wanv2v_merge_deoverlap import WanV2VMergeDeOverlap
    from .wanv2v_mix_color_by_mask import MixColorByMaskBatched
    from .wanv2v_upscaler import WanV2VUpscaler  # <--- ADD THIS LINE
    from .wanv2v_video_to_frames import VideoToImages

    NODE_CLASS_MAPPINGS.update({
        "NumberedBatchDebugger": NumberedBatchDebugger,
        "WanV2VIterControlGroup": WanV2VIterControlGroup,
        "WanV2VMergeDeOverlap": WanV2VMergeDeOverlap,
        "MixColorByMaskBatched": MixColorByMaskBatched,
        "WanV2VUpscaler": WanV2VUpscaler,  # <--- ADD THIS LINE
        "VideoToImages": VideoToImages,
    })
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "NumberedBatchDebugger": "WanV2V Debug: Number Batch",
        "WanV2VIterControlGroup": "WanV2V: Iter Control Group",
        "WanV2VMergeDeOverlap": "WanV2V: Merge De-Overlap (10x)",
        "MixColorByMaskBatched": "Wanv2v: Mix Color By Mask",
        "WanV2VUpscaler": "Wanv2v: Upscaler",  # <--- ADD THIS LINE
        "VideoToImages": "WanV2V: Video To Frames",
    })

    __all__ = [
        "NumberedBatchDebugger",
        "WanV2VIterControlGroup",
        "WanV2VMergeDeOverlap",
        "MixColorByMaskBatched",
        "WanV2VUpscaler",  # <--- ADD THIS LINE
        "VideoToImages",
    ]

except Exception:
    err_path = os.path.join(os.path.dirname(__file__), "Wanv2v_load_error.txt")
    with open(err_path, "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
    raise