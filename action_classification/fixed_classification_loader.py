"""
Fixed Action Classification Loader with Proper Sampling
"""
import os
import numpy as np
import json
import boto3
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.datasets as datasets
import torchvision.transforms.functional as F
import pandas as pd
import cv2
import time
import random
import math
import shutil
import logging
import argparse
import sys
import datetime
import io
import pickle
from typing import Tuple, Optional, List
from dataclasses import dataclass

# BoundingBox class for handling bbox operations
@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1

def _expand_box(box: BoundingBox, width: int, height: int) -> BoundingBox:
    """Expand raw box by 10% width and 10% height, then clip to image boundaries"""
    delta_x = int((box.width) * 0.10)
    delta_y = int((box.height) * 0.10)
    x1 = max(0, box.x1 - delta_x)
    y1 = max(0, box.y1 - delta_y)
    x2 = min(width, box.x2 + delta_x)
    y2 = min(height, box.y2 + delta_y)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

# S3 configuration
source_bucket = 'scalable-training-dataset'
output_bucket = 'veesion-data-analyses'
prefix_grounding = 'gemini_fine_tuning/32k/grounding_results/'
prefix_results = 'gemini_fine_tuning/32k/people_masks/'
prefix_videos = 'Simone_28_full/videos'
prefix_labels = 'sandbox/mohammed/labels/'
prefix_track_ids = 'sandbox/mohammed/track_ids/'

# Train/Val split directories
TRAIN_LABEL_DIR = 'sandbox/mohammed/labels/train/'
VAL_LABEL_DIR = 'sandbox/mohammed/labels/val/'

# Action class mapping
action_ids = {
    'Normal': 0,
    'Dissimulation sac': 1,
    'Dissimulation haut du corps': 2,
    'geste bizarre': 3,
    'Dissimulation bas du corps': 4,
    'Prise en rafale': 5,
    'Regards bizarres': 6,
    'Consommation sur place': 7,
    'Deblisterage': 8
}

# Default transforms
default_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FixedActionClassificationLoader(data.Dataset):
    """
    Fixed action classification loader with proper sampling implementation
    """
    
    def __init__(self, 
                 split: str = 'train',  # 'train' or 'val'
                 subset: str = 'full',  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'full'
                 work_memory_length: int = 16,
                 work_memory_sample_rate: int = 1,
                 transform: Optional[transforms.Compose] = None,
                 cache_dir: str = "/tmp/video_cache",
                 max_cache_size: int = 10):
        """
        Initialize the fixed action classification loader
        
        Args:
            split: 'train' or 'val'
            subset: Subset size for training ('tiny', 'small', 'medium', 'large', 'xlarge', 'full')
            work_memory_length: Length of work memory
            work_memory_sample_rate: Frame sampling rate
            transform: Image transforms
            cache_dir: Directory for caching videos
            max_cache_size: Maximum number of videos to cache
        """
        self.split = split
        self.subset = subset
        self.transform = transform or default_transforms
        self.work_memory_length = work_memory_length
        self.work_memory_sample_rate = work_memory_sample_rate
        self.cache_dir = cache_dir
        self.max_cache_size = max_cache_size
        self.video_cache = {}
        
        # Load split lookup
        self.split_lookup = self._load_split_lookup()
        
        # Load training subsets
        self.training_subsets = self._load_training_subsets()
        
        # Load dataset
        self.dataset = []
        self.load_labels()
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
    def _load_split_lookup(self):
        """Load split lookup from pickle file"""
        try:
            with open('/home/ec2-user/split_lookup.pkl', 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            logging.error("Split lookup file not found. Please run create_split_lookup.py first.")
            return {'train': [], 'val': []}
    
    def _load_training_subsets(self):
        """Load training subsets from JSON file"""
        try:
            with open('/home/ec2-user/training_subsets.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logging.warning("Training subsets file not found. Using all training videos.")
            return None
    
    def _get_video_list(self) -> List[str]:
        """Get list of videos for current split and subset"""
        if self.split == 'train':
            if self.training_subsets and self.subset in self.training_subsets:
                return self.training_subsets[self.subset]['videos']
            else:
                logging.warning(f"Subset '{self.subset}' not found. Using all training videos.")
                return list(self.split_lookup['train'])
        else:
            # For validation, use all validation videos
            return list(self.split_lookup['val'])
    
    def load_labels(self):
        """Load labels from train.json and match with grounding data"""
        try:
            # Load train.json from local file
            with open('/home/ec2-user/train.json', 'r') as f:
                train_data = json.load(f)
            
            # Get video list for current split/subset
            video_list = self._get_video_list()
            logging.info(f"Loading labels for {self.split} split, {self.subset} subset: {len(video_list)} videos")
            
            self.dataset = []
            
            for filename in video_list:
                try:
                    # Get grounding data
                    s3 = boto3.client('s3')
                    grounding_key = os.path.join(prefix_grounding, filename + '.mp4_results.json')
                    response = s3.get_object(Bucket=source_bucket, Key=grounding_key)
                    grounding_data = json.loads(response['Body'].read().decode('utf-8'))
                    
                    # Get annotation data from train.json
                    annotation_data = train_data[filename + '.mp4']
                    
                    # Process each action in the grounding data
                    for i in range(len(grounding_data)):
                        track_id = grounding_data[i]['track_id']
                        action_start, action_end = grounding_data[i]['timespan'][0], grounding_data[i]['timespan'][1]
                        timespan = grounding_data[i]['timespan']
                        
                        # Skip if track_id is None
                        if track_id is None:
                            print(f"DEBUG: Skipping action {i} for {filename} - track_id is None")
                            continue
                        
                        # Match timespan with action class from train.json
                        actionstimespan = annotation_data['actions_timespans']
                        action_class = None
                        for action in actionstimespan.keys():
                            if timespan in actionstimespan[action]:
                                action_class = action
                                break
                        
                        if action_class:
                            self.dataset.append([filename, track_id, action_start, action_end, action_class])
                            print(f"DEBUG: Added to dataset: {filename} track {track_id} class {action_class}")
                            
                except Exception as e:
                    logging.warning(f"Error processing {filename}: {e}")
                    continue
                    
        except Exception as e:
            logging.error(f"Error loading labels: {e}")
            self.dataset = []
    
    def _get_cached_video(self, filename: str) -> Optional[str]:
        """Get cached video path if available"""
        cache_path = os.path.join(self.cache_dir, f"{filename}.mp4")
        if os.path.exists(cache_path):
            return cache_path
        return None
    
    def _cache_video(self, filename: str) -> str:
        """Cache video to local storage"""
        cache_path = os.path.join(self.cache_dir, f"{filename}.mp4")
        video_key = os.path.join(prefix_videos, filename + '.mp4')
        
        try:
            s3 = boto3.client('s3')
            s3.download_file(source_bucket, video_key, cache_path)
            return cache_path
        except Exception as e:
            logging.error(f"Error caching video {filename}: {e}")
            raise
    
    def _cleanup_cache(self) -> None:
        """Clean up old cached videos"""
        if len(self.video_cache) > self.max_cache_size:
            # Remove oldest cached video
            oldest_key = min(self.video_cache.keys(), key=lambda k: self.video_cache[k])
            oldest_path = self.video_cache[oldest_key]
            if os.path.exists(oldest_path):
                os.remove(oldest_path)
            del self.video_cache[oldest_key]
    
    def segment_sampler(self, start, end, num_samples, sample_rate):
        """Sample segments uniformly - CORRECT VERSION matching original logic"""
        num_frames = end - start + 1
        
        if num_frames <= 0:
            # If no frames available, return empty array
            return np.array([]).astype(np.int32)
        
        if num_frames < num_samples:
            # If we have fewer frames than needed, use all available frames
            indices = np.linspace(start, end, num_frames).astype(np.int32)
        else:
            if num_frames >= num_samples * sample_rate:
                # Random start within the valid range
                tsart = np.random.randint(0, num_frames - num_samples * sample_rate)
                indices = np.arange(tsart, tsart + num_samples * sample_rate, sample_rate)
            else:
                # Not enough frames for full sampling, use all available
                tsart = 0
                indices = np.linspace(tsart, end, num_frames).astype(np.int32)
        
        return np.sort(indices).astype(np.int32)
    
    def get_cropped_frames(self, filename, track_id, action_start, action_end):
        """
        FIXED: Get cropped frames with proper sampling
        """
        # Check cache first
        cached_path = self._get_cached_video(filename)
        if cached_path is None:
            cached_path = self._cache_video(filename)
            self._cleanup_cache()
            self.video_cache[filename] = cached_path
        
        try:
            cap = cv2.VideoCapture(cached_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            action_start_frame = int(action_start * fps)
            action_end_frame = int(action_end * fps)
            
            # Get bbox data
            s3 = boto3.client('s3')
            pkl_key = os.path.join(prefix_results, filename + '.pkl')
            response = s3.get_object(Bucket=source_bucket, Key=pkl_key)
            pkl_data = pickle.loads(response['Body'].read())
            
            # FIXED: Calculate which frames we need using proper sampling
            # segment_sampler returns relative indices, but we need absolute frame indices
            relative_indices = self.segment_sampler(
                0, action_end_frame - action_start_frame,  # Use relative range
                self.work_memory_length, self.work_memory_sample_rate
            )
            # Convert relative indices to absolute frame indices
            work_indices = relative_indices + action_start_frame
            
            print(f"DEBUG: {filename} track {track_id}: action_start={action_start}, action_end={action_end}")
            print(f"DEBUG: FPS={fps}, action_start_frame={action_start_frame}, action_end_frame={action_end_frame}")
            print(f"DEBUG: work_indices={work_indices}")
            
            # Debug PKL data structure
            pkl_frames = list(pkl_data.keys())
            print(f"DEBUG: PKL data has {len(pkl_frames)} frames: {pkl_frames[:5]}...{pkl_frames[-5:] if len(pkl_frames) > 5 else ''}")
            
            # Check which frames from work_indices exist in PKL data
            missing_frames = []
            for frame_idx in work_indices:
                if frame_idx not in pkl_data:
                    missing_frames.append(frame_idx)
            
            if missing_frames:
                print(f"DEBUG: Missing frames in PKL data: {missing_frames}")
            
            # Check if track_id exists in any frame
            track_found = False
            track_frames = []
            for frame_idx in pkl_frames:
                if track_id in pkl_data[frame_idx]:
                    track_found = True
                    track_frames.append(frame_idx)
            
            if track_found:
                print(f"DEBUG: Track {track_id} found in frames: {track_frames[:5]}...{track_frames[-5:] if len(track_frames) > 5 else ''}")
            else:
                print(f"DEBUG: Track {track_id} not found in any PKL frame")
                raise ValueError(f"Track {track_id} not found in PKL data for {filename}")
            
            if len(work_indices) == 0:
                print(f"DEBUG: No work_indices for {filename} track {track_id}")
                raise ValueError(f"No frames to sample for {filename} track {track_id}")
            
            frames = []
            for frame_idx in work_indices:
                # Set video to specific frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    print(f"DEBUG: Failed to read frame {frame_idx}")
                    continue
                
                # Check if frame exists in PKL data
                if frame_idx not in pkl_data:
                    print(f"DEBUG: Frame {frame_idx} not found in PKL data")
                    continue
                
                # Check if track_id exists in this frame
                if track_id not in pkl_data[frame_idx]:
                    print(f"DEBUG: Track {track_id} not found in frame {frame_idx}")
                    continue
                
                # Get bbox data
                bbox, confidence, class_id = pkl_data[frame_idx][track_id]
                
                # Create BoundingBox object and expand it by 10%
                original_box = BoundingBox(x1=int(bbox[0]), y1=int(bbox[1]), x2=int(bbox[2]), y2=int(bbox[3]))
                expanded_box = _expand_box(original_box, frame.shape[1], frame.shape[0])
                
                # Check if bbox is within frame bounds
                if (expanded_box.x1 >= 0 and expanded_box.y1 >= 0 and 
                    expanded_box.x2 <= frame.shape[1] and expanded_box.y2 <= frame.shape[0]):
                    
                    # Crop frame using expanded bbox
                    frame_cropped = frame[expanded_box.y1:expanded_box.y2, expanded_box.x1:expanded_box.x2]
                    if frame_cropped.size > 0:  # Check if crop is valid
                        frame_cropped = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                        frame_tensor = self.transform(frame_cropped)
                        frames.append(frame_tensor)
                        print(f"DEBUG: Successfully processed frame {frame_idx}")
                    else:
                        print(f"DEBUG: Invalid crop for frame {frame_idx}")
                else:
                    print(f"DEBUG: Bbox out of bounds for frame {frame_idx}")
            
            cap.release()
            
            if not frames:
                raise ValueError(f"No frames loaded for {filename} track {track_id}")
            
            # FIXED: Ensure we have exactly work_memory_length frames
            if len(frames) < self.work_memory_length:
                # Pad with the last frame if we don't have enough frames
                last_frame = frames[-1] if frames else torch.zeros(3, 224, 224)
                while len(frames) < self.work_memory_length:
                    frames.append(last_frame)
            elif len(frames) > self.work_memory_length:
                # Take only the first work_memory_length frames
                frames = frames[:self.work_memory_length]
                
            return torch.stack(frames)
            
        except Exception as e:
            logging.error(f"Error getting cropped frames for {filename}: {e}")
            raise

    def __getitem__(self, index):
        """Get item from dataset"""
        try:
            session, track_id, action_start, action_end, action_class = self.dataset[index]
            frames = self.get_cropped_frames(
                session, track_id, action_start, action_end
            )
            target = action_ids[action_class]
            return frames, target
            
        except Exception as e:
            logging.error(f"Error getting item {index}: {e}")
            # Return a dummy sample to prevent training from crashing
            dummy_frames = torch.zeros(self.work_memory_length, 3, 224, 224)
            dummy_target = 0  # Normal class
            return dummy_frames, dummy_target

    def __len__(self):
        """Get dataset length"""
        return len(self.dataset)
    
    def get_dataset_info(self) -> dict:
        """Get information about the current dataset"""
        return {
            'split': self.split,
            'subset': self.subset,
            'total_samples': len(self.dataset),
            'unique_videos': len(set(item[0] for item in self.dataset)),
            'work_memory_length': self.work_memory_length,
            'work_memory_sample_rate': self.work_memory_sample_rate
        }
    
    def cleanup(self) -> None:
        """Clean up cached files"""
        for cached_path in self.video_cache.values():
            if os.path.exists(cached_path):
                os.remove(cached_path)
        self.video_cache.clear()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.cleanup()

# Example usage and testing
if __name__ == "__main__":
    # Test the fixed loader
    print("Testing fixed action classification loader...")
    
    loader = FixedActionClassificationLoader(
        split='train',
        subset='tiny'
    )
    
    print(f"Dataset info: {loader.get_dataset_info()}")
    print(f"Total samples: {len(loader)}")
    
    # Test a few samples
    for i in range(min(3, len(loader))):
        try:
            frames, target = loader[i]
            print(f"Sample {i}: frames shape {frames.shape}, target {target}")
        except Exception as e:
            print(f"Error with sample {i}: {e}")
    
    loader.cleanup()
    print("Test completed!")
