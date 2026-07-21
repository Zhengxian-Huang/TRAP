import cv2
import json
import PIL
import io
import os
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from vla_network.type import RawVLAData
from vla_network.data_preprocessing.prompt import COT_PROMPT


def process_img(obs: dict, bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None):
    """
    Log a single frame with optional bounding box visualization.
    
    Args:
        obs: Observation dictionary containing images
        bbox: Optional bounding box tuple (front_bbox, wrist_bbox)
    """
    
    # Get images and flip them
    front_img = obs["front_view_image"][0]
    wrist_img = obs["side_view_image"][0]

    # Draw bounding boxes if provided
    if bbox is not None:
        front_img = draw_bbox(front_img, bbox[0])
        wrist_img = draw_bbox(wrist_img, bbox[1])

    # Concatenate images and convert color format
    combined_img = np.concatenate([front_img, wrist_img], axis=1)
    combined_img = cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR)

    return combined_img

def draw_bbox(img: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """
    Draw bounding box on image.
    
    Args:
        img: Input image
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        
    Returns:
        Image with bounding box drawn
    """
    # Resize bbox from 224 to 256
    resized_bbox = (bbox / 224 * 256).astype(int)
    # 复制图像以避免修改原始数组
    img = np.ascontiguousarray(img.copy()).astype(np.uint8)
    
    # Draw rectangle
    cv2.rectangle(
        img, 
        (resized_bbox[0], resized_bbox[1]), 
        (resized_bbox[2], resized_bbox[3]), 
        (0, 255, 0), 
        2
    )
    
    return img

def preprocess_sample(sample: dict):
    input_data = []
    if sample.get('compressed', False):
        for key in ['front_view_image', 'side_view_image']:
            decompressed_image_array = []
            for compressed_image in sample[key]:
                decompressed_image_array.append(np.array(PIL.Image.open(io.BytesIO(compressed_image))))
            sample[key] = decompressed_image_array
        sample['compressed'] = False
    proprio_array = np.array([sample['proprio_array'][-4], sample['proprio_array'][-1]])
    proprio_array[:, -1] = (proprio_array[:, -1] + 1) / 2
    input_data.append({
        'env_id': 0,
        'text': COT_PROMPT(sample['text']),
        'proprio_array': proprio_array,
        'front_view_image': [sample['front_view_image'][-1]],
        'side_view_image': [sample['side_view_image'][-1]],
    })
    return input_data

def preprocess_raw_vla_data(sample: dict) -> RawVLAData:
    return RawVLAData(
        dataset_name="dummy",
        data_id=str(sample['env_id']),
        frame=0,
        instruction=sample['text'],
        images=dict(
            front=np.stack(sample['front_view_image']),
            side=np.stack(sample['side_view_image']),
        ),
        proprio=np.stack(sample['proprio_array']),
    )