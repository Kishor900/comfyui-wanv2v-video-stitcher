import torch
import folder_paths
import comfy.utils
import comfy.model_management
import logging
from spandrel import ModelLoader, ImageModelDescriptor

# --- Spandrel Compatibility ---
# Attempt to import extra architectures for broader model support.
try:
    from spandrel_extra_arches import EXTRA_REGISTRY
    from spandrel import MAIN_REGISTRY
    MAIN_REGISTRY.add(*EXTRA_REGISTRY)
    logging.info("Successfully imported spandrel_extra_arches for wider model support.")
except ImportError:
    pass # This is not a critical error, just means fewer models are supported.

class WanV2VUpscaler:
    """
    A custom node to upscale a batch of images (video frames) using modern,
    VRAM-efficient techniques. It combines user-defined batching for handling many
    frames with tiled processing for handling high-resolution frames.
    """
    @classmethod
    def INPUT_TYPES(s):
        upscale_model_names = folder_paths.get_filename_list("upscale_models")
        return {
            "required": {
                "images": ("IMAGE",),
                "upscale_model_name": (upscale_model_names,),
                "batch_size": ("INT", {"default": 4, "min": 1, "max": 64, "step": 1}),
                "device": (["gpu", "cpu"], {"default": "gpu"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("upscaled_images",)
    FUNCTION = "process"
    CATEGORY = "Wanv2v/upscaling"

    def process(self, images, upscale_model_name, batch_size, device):
        # 1. --- Device and Model Setup ---
        if device == "gpu":
            process_device = comfy.model_management.get_torch_device()
        else:
            process_device = torch.device("cpu")

        model_path = folder_paths.get_full_path_or_raise("upscale_models", upscale_model_name)
        sd = comfy.utils.load_torch_file(model_path, safe_load=True)
        upscale_model = ModelLoader().load_from_state_dict(sd).eval()

        if not isinstance(upscale_model, ImageModelDescriptor):
            raise Exception("This node requires a single-image upscale model.")

        print(f"Wanv2v Upscaler: Loaded '{upscale_model_name}' with Spandrel.")

        # 2. --- Batch and Frame Processing ---
        total_frames = images.shape[0]
        # *** CHANGE: Use a single list for all processed frames ***
        all_upscaled_frames = []
        pbar = comfy.utils.ProgressBar(total_frames)

        # Move model to the processing device once before the loops
        upscale_model.to(process_device)

        for i in range(0, total_frames, batch_size):
            mini_batch = images[i:i + batch_size]
            
            # Inner loop to process each frame in the current batch
            for frame in mini_batch:
                # Add a batch dimension to the single frame
                frame = frame.unsqueeze(0)
                in_img = frame.movedim(-1, -3).to(process_device)

                # --- Tiled Upscaling Logic ---
                tile = 512
                overlap = 32
                oom = True
                
                while oom:
                    try:
                        s = comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a), tile_x=tile, tile_y=tile, overlap=overlap, upscale_amount=upscale_model.scale)
                        oom = False
                    except comfy.model_management.OOM_EXCEPTION as e:
                        tile //= 2
                        if tile < 128:
                            # Move model to CPU before raising the error to free VRAM
                            upscale_model.to("cpu")
                            raise e

                # Format the output and move it to CPU immediately to free VRAM
                upscaled_frame_tensor = torch.clamp(s.movedim(-3, -1), min=0, max=1.0).cpu()
                
                # *** CHANGE: Append the single processed frame to our main list ***
                all_upscaled_frames.append(upscaled_frame_tensor.squeeze(0))
                pbar.update(1)

            # It's good practice to clear the cache between larger batches
            comfy.model_management.soft_empty_cache()

        # Move the model back to CPU for other nodes to use VRAM
        upscale_model.to("cpu")

        print("Wanv2v Upscaler: Processing complete. Assembling final tensor.")

        if not all_upscaled_frames:
            return (torch.zeros((0, 1, 1, 3), dtype=torch.float32),)
            
        # *** CHANGE: Stack all CPU frames into the final tensor once. ***
        # This is the step that was causing the OOM before. Now it happens on the CPU.
        # ComfyUI will handle moving it to the GPU if needed, but the creation is safe.
        final_output = torch.stack(all_upscaled_frames, dim=0)
        
        return (final_output,)