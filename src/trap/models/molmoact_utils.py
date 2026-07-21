
import torch
import torch.nn.functional as F
import numpy as np
import einops
from typing import List, Tuple, Union, Optional, Dict, Any

# Constants
OPENAI_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
def scale_pt(pt, w, h):
    """
    Convert a point whose coordinates are in 0–255 space
    to image-pixel space (0‥w-1, 0‥h-1).
    """
    x, y = pt
    return (int(round(x / 255.0 * (w - 1))),
            int(round(y / 255.0 * (h - 1))))

def _ensure_pyint_size2(size):
    if isinstance(size, (list, tuple, torch.Tensor, np.ndarray)):
        if len(size) == 2:
            return (int(size[0]), int(size[1]))
        elif len(size) == 1:
            s = int(size[0])
            return (s, s)
    s = int(size)
    return (s, s)

def normalize_image_torch(image: torch.Tensor, normalize_mode: str) -> torch.Tensor:
    # image: [C, H, W]
    if normalize_mode == "openai":
        mean = torch.tensor(OPENAI_CLIP_MEAN, device=image.device, dtype=image.dtype).view(3, 1, 1)
        std = torch.tensor(OPENAI_CLIP_STD, device=image.device, dtype=image.dtype).view(3, 1, 1)
        image = (image - mean) / std
    elif normalize_mode == "siglip":
        image = -1.0 + image * 2.0
    elif normalize_mode == "dino":
        mean = torch.tensor([0.485, 0.456, 0.406], device=image.device, dtype=image.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=image.device, dtype=image.dtype).view(3, 1, 1)
        image = (image - mean) / std
    else:
        raise NotImplementedError(normalize_mode)
    return image

def resize_and_pad_torch(
    image: torch.Tensor,
    desired_output_size,
    resize_method="torch-bilinear",
    pad_value=0.0,
):
    # image: [C, H, W]
    desired_output_size = _ensure_pyint_size2(desired_output_size)
    desired_height, desired_width = desired_output_size
    c, height, width = image.shape

    image_scale_y = float(desired_height) / float(height)
    image_scale_x = float(desired_width) / float(width)
    image_scale = min(image_scale_x, image_scale_y)
    scaled_height = int(height * image_scale)
    scaled_width = int(width * image_scale)

    if resize_method == "torch-bilinear":
        # image is [C, H, W]
        # F.interpolate expects [N, C, H, W]
        image = F.interpolate(image.unsqueeze(0), size=(scaled_height, scaled_width), mode='bilinear', align_corners=False, antialias=True).squeeze(0)
        image = torch.clamp(image, 0.0, 1.0)
    else:
        raise NotImplementedError(resize_method)

    top_pad = (desired_height - scaled_height) // 2
    left_pad = (desired_width - scaled_width) // 2
    
    # Padding: [left, right, top, bottom]
    padding = [left_pad, desired_width - scaled_width - left_pad, top_pad, desired_height - scaled_height - top_pad]
    
    mask = torch.ones((scaled_height, scaled_width), device=image.device, dtype=torch.bool)
    mask = F.pad(mask, padding, value=False) 
    
    image = F.pad(image, padding, value=pad_value)
    
    return image, mask

def siglip_resize_and_pad_torch(image: torch.Tensor, desired_output_size) -> Tuple[torch.Tensor, torch.Tensor]:
    # image: [C, H, W]
    desired_output_size = _ensure_pyint_size2(desired_output_size)
    
    # Assuming float input [0, 1]
    resized = F.interpolate(image.unsqueeze(0), size=desired_output_size, mode='bilinear', align_corners=False, antialias=False).squeeze(0)
    resized = torch.clamp(resized, 0.0, 1.0)
    
    mask = torch.ones((desired_output_size[0], desired_output_size[1]), device=image.device, dtype=torch.bool)
    return resized, mask

def dino_resize_and_pad_torch(image: torch.Tensor, desired_output_size) -> Tuple[torch.Tensor, torch.Tensor]:
    # image: [C, H, W]
    desired_output_size = _ensure_pyint_size2(desired_output_size)
    
    resized = F.interpolate(image.unsqueeze(0), size=desired_output_size, mode='bicubic', align_corners=False, antialias=True).squeeze(0)
    resized = torch.clamp(resized, 0.0, 1.0)
    
    mask = torch.ones((desired_output_size[0], desired_output_size[1]), device=image.device, dtype=torch.bool)
    return resized, mask

def resize_image_torch(
    image: torch.Tensor,
    resize_mode: str,
    output_size: Tuple[int, int],
    pad_value: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if resize_mode == "siglip":
        return siglip_resize_and_pad_torch(image, output_size)
    elif resize_mode == "dino":
        return dino_resize_and_pad_torch(image, output_size)
    else:
        resize = "torch-bilinear" if resize_mode == "default" else resize_mode
        return resize_and_pad_torch(image, output_size, resize_method=resize, pad_value=pad_value)

def select_tiling(h, w, patch_size, max_num_crops):
    # Keep original logic
    original_size = np.stack([h, w])
    tilings = []
    for i in range(1, max_num_crops + 1):
        for j in range(1, max_num_crops + 1):
            if i*j <= max_num_crops:
                tilings.append((i, j))
    tilings.sort(key=lambda x: (x[0]*x[1], x[0]))
    candidate_tilings = np.array(tilings, dtype=np.int32)
    candidate_resolutions = candidate_tilings * patch_size
    
    original_size = np.stack([h, w], dtype=np.float32)
    with np.errstate(divide='ignore'):
        required_scale_d = candidate_resolutions.astype(np.float32) / original_size
    required_scale = np.min(required_scale_d, axis=-1, keepdims=True)
    if np.all(required_scale < 1):
        ix = np.argmax(required_scale)
    else:
        required_scale = np.where(required_scale < 1.0, 10e9, required_scale)
        ix = np.argmin(required_scale)
    return candidate_tilings[ix]

def build_resized_image_torch(
    image: torch.Tensor,
    resize_mode: str,
    normalize_mode: str,
    base_image_input_size: List[int],
    pad_value: float,
    image_patch_size: int,
):
    resized, resized_mask = resize_image_torch(image, resize_mode, base_image_input_size, pad_value)
    resized = normalize_image_torch(resized, normalize_mode)
    
    # resized: [C, H, W]
    # resized_mask: [H, W]
    
    resized = resized.unsqueeze(0) # [1, C, H, W]
    resized_mask = resized_mask.unsqueeze(0) # [1, H, W]
    
    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size
    
    # resize_idx is for pooling, doesn't need grad
    resize_idx = torch.arange(crop_patch_w*crop_patch_h, device=image.device).reshape(crop_patch_h, crop_patch_w)
    
    return resized, resized_mask, resize_idx

def build_overlapping_crops_torch(
    image: torch.Tensor,
    resize_mode: str,
    normalize_mode: str,
    max_crops: int,
    overlap_margins: List[int],
    base_image_input_size: List[int],
    pad_value: float,
    image_patch_size: int,
):
    # image: [C, H, W]
    c, original_image_h, original_image_w = image.shape
    crop_size = base_image_input_size[0]
    
    left_margin, right_margin = overlap_margins
    total_margin_pixels = image_patch_size * (right_margin + left_margin)
    crop_patches = base_image_input_size[0] // image_patch_size
    crop_window_patches = crop_patches - (right_margin + left_margin)
    crop_window_size = crop_window_patches * image_patch_size
    
    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size
    
    tiling = select_tiling(
        original_image_h - total_margin_pixels,
        original_image_w - total_margin_pixels,
        crop_window_size,
        max_crops,
    )
    
    src, img_mask = resize_image_torch(
        image,
        resize_mode,
        [tiling[0]*crop_window_size+total_margin_pixels, tiling[1]*crop_window_size+total_margin_pixels],
        pad_value,
    )
    src = normalize_image_torch(src, normalize_mode)
    # src: [C, H_new, W_new]
    
    n_crops = tiling[0] * tiling[1]
    
    # Pre-allocate tensors
    crop_arr = []
    mask_arr = []
    patch_idx_arr = []
    
    on_crop = 0
    for i in range(tiling[0]):
        y0 = i*crop_window_size
        for j in range(tiling[1]):
            x0 = j*crop_window_size
            
            # Crop
            crop = src[:, y0:y0+crop_size, x0:x0+crop_size]
            mask = img_mask[y0:y0+crop_size, x0:x0+crop_size]
            
            crop_arr.append(crop)
            mask_arr.append(mask)
            
            # Patch indices (numpy/torch int)
            patch_idx = torch.arange(crop_patch_w*crop_patch_h, device=image.device).reshape(crop_patch_h, crop_patch_w)
            patch_idx += on_crop * crop_patch_h * crop_patch_w
            
            if i != 0:
                patch_idx[:left_margin, :] = -1
            if j != 0:
                patch_idx[:, :left_margin] = -1
            if i != tiling[0]-1:
                patch_idx[-right_margin:, :] = -1
            if j != tiling[1]-1:
                patch_idx[:, -right_margin:] = -1
            
            patch_idx_arr.append(patch_idx)
            on_crop += 1
            
    crop_arr = torch.stack(crop_arr) # [n_crops, C, H, W]
    mask_arr = torch.stack(mask_arr) # [n_crops, H, W]
    patch_idx_arr = torch.stack(patch_idx_arr) # [n_crops, h_p, w_p]
    
    # Reorder patch_idx_arr
    patch_idx_arr = patch_idx_arr.reshape(tiling[0], tiling[1], crop_patch_h, crop_patch_w)
    patch_idx_arr = patch_idx_arr.permute(0, 2, 1, 3).reshape(-1)
    
    # Filter
    patch_idx_arr = patch_idx_arr[patch_idx_arr >= 0].reshape(
        src.shape[1]//image_patch_size,
        src.shape[2]//image_patch_size,
    )
    
    return crop_arr, mask_arr, patch_idx_arr

def batch_pixels_to_patches_torch(array: torch.Tensor, patch_size: int) -> torch.Tensor:
    # array: [n_crops, C, H, W]
    n_crops, c, h, w = array.shape
    h_patches = h // patch_size
    w_patches = w // patch_size
    
    # Reshape to patches
    # [n_crops, C, h_patches, patch_size, w_patches, patch_size]
    array = array.reshape(n_crops, c, h_patches, patch_size, w_patches, patch_size)
    
    # We want [n_crops, h_patches, w_patches, patch_size, patch_size, C] effectively flattened
    
    array = array.permute(0, 2, 4, 3, 5, 1) # [n_crops, h_patches, w_patches, patch_size, patch_size, c]
    array = array.reshape(n_crops, h_patches*w_patches, patch_size*patch_size*c)
    
    return array

def arange_for_pooling_torch(idx_arr: torch.Tensor, pool_h: int, pool_w: int) -> torch.Tensor:
    # idx_arr: [H, W]
    h, w = idx_arr.shape
    h_pad = pool_h * ((h + pool_h - 1) // pool_h) - h
    w_pad = pool_w * ((w + pool_w - 1) // pool_w) - w
    
    idx_arr = F.pad(idx_arr, (0, w_pad, 0, h_pad), value=-1)
    
    # rearrange
    # "(h dh) (w dw) -> h w (dh dw)"
    return einops.rearrange(idx_arr, "(h dh) (w dw) -> h w (dh dw)", dh=pool_h, dw=pool_w)

def image_to_patches_and_grids_torch(
    image: torch.Tensor,
    crop_mode: str,
    resize_mode: str,
    normalize_mode: str,
    max_crops: int,
    overlap_margins: List[int],
    base_image_input_size: List[int],
    pad_value: float,
    image_patch_size: int,
    image_pooling_w: int,
    image_pooling_h: int,
):
    # image: [C, H, W]
    if isinstance(base_image_input_size, int):
        base_image_input_size = (base_image_input_size, base_image_input_size)
        
    pooling_w = image_pooling_w
    pooling_h = image_pooling_h
    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size
    
    if crop_mode == "overlap-and-resize-c2" or crop_mode == "overlap-and-resize":
        crop_arr, mask_arr, patch_idx_arr = build_overlapping_crops_torch(
            image, resize_mode, normalize_mode, max_crops, overlap_margins,
            base_image_input_size, pad_value, image_patch_size
        )
        
        pooling_idx = arange_for_pooling_torch(patch_idx_arr, pooling_h, pooling_w)
        h, w = pooling_idx.shape[:2]
        pooling_idx = pooling_idx.reshape(-1, pooling_h*pooling_w)
        image_grid = torch.tensor([[h, w]], device=image.device)
        
        # Global image
        resized, resized_mask, resize_idx = build_resized_image_torch(
            image, resize_mode, normalize_mode, base_image_input_size, pad_value, image_patch_size
        )
        
        crop_arr = torch.cat([resized, crop_arr], dim=0)
        mask_arr = torch.cat([resized_mask, mask_arr], dim=0)
        
        resize_idx = arange_for_pooling_torch(resize_idx, pooling_h, pooling_w)
        h, w = resize_idx.shape[:2]
        resize_idx = resize_idx.reshape(-1, pooling_h*pooling_w)
        
        pooling_idx = torch.where(
            pooling_idx >= 0,
            pooling_idx + crop_patch_h*crop_patch_w,
            torch.tensor(-1, device=pooling_idx.device, dtype=pooling_idx.dtype)
        )
        pooling_idx = torch.cat([resize_idx, pooling_idx], dim=0)
        
        image_grid = torch.cat([torch.tensor([[h, w]], device=image.device), image_grid], dim=0)
        
        # Process masks
        # mask_arr: [n_crops, H, W] -> patches
        mask_arr_expanded = mask_arr.unsqueeze(1).float() # [N, 1, H, W]
        mask_patches = batch_pixels_to_patches_torch(mask_arr_expanded, image_patch_size) # [N, n_patches, patch_size*patch_size*1]
        mask_patches = mask_patches.mean(dim=-1) # [N, n_patches]
        
        crop_patches = batch_pixels_to_patches_torch(crop_arr, image_patch_size)
        
        return image_grid, crop_patches, mask_patches, pooling_idx

    else:
        raise NotImplementedError(crop_mode)

def preprocess_torch(
    images: torch.Tensor,
    crop_mode: str = "overlap-and-resize-c2",
    resize_mode: str = "siglip",
    normalize_mode: str = "siglip",
    max_crops: int = 8,
    overlap_margins: List[int] = [4, 4],
    base_image_input_size: List[int] = (378, 378),
    pad_value: float = 0.0,
    image_patch_size: int = 14,
    image_pooling_w: int = 2,
    image_pooling_h: int = 2,
):
    # images: [B, C, H, W]
    batch_image_grids = []
    batch_crops = []
    batch_crop_masks = []
    batch_pooled_patches_idx = []
    
    for i in range(images.shape[0]):
        image = images[i]
        image_grid, crops, img_mask, pooled_idx = image_to_patches_and_grids_torch(
            image, crop_mode, resize_mode, normalize_mode, max_crops, overlap_margins,
            base_image_input_size, pad_value, image_patch_size, image_pooling_w, image_pooling_h
        )
        batch_image_grids.append(image_grid)
        batch_crops.append(crops)
        batch_crop_masks.append(img_mask)
        batch_pooled_patches_idx.append(pooled_idx)
        
    return {
        "images": batch_crops, # List of tensors
        "pooled_patches_idx": batch_pooled_patches_idx,
        "image_masks": batch_crop_masks,
        "image_grids": batch_image_grids
    }

if __name__ == "__main__":
    # Test case
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Create a random image tensor requiring grad
    img = torch.rand(1, 3, 512, 512, device=device, requires_grad=True)
    
    print("Input shape:", img.shape)
    
    output = preprocess_torch(img)
    
    crops = output["images"][0]
    print("Crops shape:", crops.shape)
    
    # Compute a dummy loss
    loss = crops.sum()
    print("Loss:", loss.item())
    
    loss.backward()
    
    print("Input grad norm:", img.grad.norm().item())
    if img.grad is not None and img.grad.norm().item() > 0:
        print("Gradient propagation successful!")
    else:
        print("Gradient propagation failed!")
