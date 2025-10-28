import torch

class MixColorByMaskBatched:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "r": ("INT", {"default": 0, "min": 0, "max": 255, "step": 1}),
                "g": ("INT", {"default": 0, "min": 0, "max": 255, "step": 1}),
                "b": ("INT", {"default": 0, "min": 0, "max": 255, "step": 1}),
                "mask": ("IMAGE",),
                "batch_size": ("INT", {"default": 8, "min": 1, "max": 4096, "step": 1}),
                # <<< MODIFIED: Added COMBO for boolean-like behavior
                "repeat_image": (["false", "true"],),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "mix_batched"
    CATEGORY = "Masquerade Nodes"

    # <<< MODIFIED: Added repeat_image to the function signature
    def mix_batched(self, image, r, g, b, mask, batch_size, repeat_image):
        # Normalize color values once at the beginning
        r, g, b = r / 255.0, g / 255.0, b / 255.0

        # <<< MODIFIED: Logic to repeat a single image to match the mask batch size
        num_images = image.shape[0]
        num_masks = mask.shape[0]

        if repeat_image == "true" and num_images == 1 and num_masks > 1:
            print(f"Repeating single image {num_masks} times to match mask batch.")
            image = image.repeat(num_masks, 1, 1, 1)
        # The main processing loop will now use the repeated image tensor

        # Determine the number of frames to loop over (either original or repeated)
        num_frames = image.shape[0]
        
        # Now we must loop over the masks, as they determine the final frame count
        if num_masks > num_frames:
             num_frames = num_masks
        
        processed_chunks = []

        # Loop through the frames in steps of batch_size
        for i in range(0, num_frames, batch_size):
            start_idx = i
            end_idx = min(i + batch_size, num_frames)

            # Slice the image and mask tensors for the current chunk
            image_chunk = image[start_idx:end_idx]
            mask_chunk = mask[start_idx:end_idx]
            
            chunk_size = image_chunk.size()

            # --- THE CORE OPTIMIZATION ---
            color_chunk = torch.tensor([r, g, b], device=image.device).view(1, 1, 1, 3).repeat(chunk_size[0], chunk_size[1], chunk_size[2], 1)

            # Ensure mask and image chunks have the same batch size for processing
            if mask_chunk.shape[0] != image_chunk.shape[0]:
                # This handles the case where the last image chunk is smaller than the mask chunk
                if image_chunk.shape[0] == 1 and mask_chunk.shape[0] > 1:
                    image_chunk = image_chunk.repeat(mask_chunk.shape[0], 1, 1, 1)
                else: # Fallback or error case
                    pass

            processed_chunk = image_chunk * (1. - mask_chunk[..., :1]) + color_chunk * mask_chunk[..., :1]
            
            processed_chunks.append(processed_chunk)

        final_image = torch.cat(processed_chunks, dim=0)
        
        return (final_image,)