"""
Improved Action Detection Data Loader with better error handling and caching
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
from typing import Tuple, Optional, List
from config import Config
from transforms import get_x3d_transforms, get_alternative_transforms

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedActionDetectionLoader(data.Dataset):
    """
    Improved data loader for action detection with better error handling and caching
    """
    
    def __init__(self, 
                 label_dir: str, 
                 work_memory_length: int, 
                 long_memory_length: int,
                 transform: Optional[transforms.Compose] = None,
                 cache_dir: str = "/tmp/video_cache",
                 max_cache_size: int = 10,
                 training: bool = True):
        """
        Initialize the data loader
        
        Args:
            label_dir: Directory containing labels
            work_memory_length: Length of work memory
            long_memory_length: Length of long memory
            transform: Image transforms to apply
            cache_dir: Directory to cache video frames
            max_cache_size: Maximum number of videos to cache
        """
        self.label_dir = label_dir
        self.training = training
        self.transform = transform or self._get_default_transform()
        self.work_memory_length = work_memory_length
        self.long_memory_length = long_memory_length
        self.cache_dir = cache_dir
        self.max_cache_size = max_cache_size
        self.video_cache = {}
        
        # S3 client
        self.s3 = boto3.client('s3')
        
        # Load dataset
        self.dataset = []
        self.load_labels()
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
    def _get_default_transform(self) -> transforms.Compose:
        """Get default image transforms"""
        if Config.USE_X3D_TRANSFORMS:
            # Use X3D-specific transforms
            return get_x3d_transforms(Config.X3D_MODEL_SIZE, 'train' if self.training else 'val')
        else:
            # Use alternative transforms
            return get_alternative_transforms('train' if self.training else 'val')
    
    def load_labels(self) -> None:
        """Load labels from S3"""
        try:
            paginator = self.s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=Config.OUTPUT_BUCKET, Prefix=Config.PREFIX_LABELS):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    filename = key.split("/")[-1].split(".")[0]
                    
                    try:
                        array = np.load(io.BytesIO(
                            self.s3.get_object(Bucket=Config.OUTPUT_BUCKET, Key=key)['Body'].read()
                        ))
                        
                        # Filter out sequences with no positive labels
                        if np.where(array == 1)[0].shape[0] == 0:
                            continue
                            
                        # Get action boundaries
                        min_indice = np.where(array == 1)[0][0]
                        max_indice = np.where(array == 1)[0][-1]
                        
                        # Create work memory segments
                        seed = max(0, min_indice - np.random.randint(self.work_memory_length))
                        for work_start, work_end in zip(
                            range(seed, max_indice, self.work_memory_length),
                            range(seed + self.work_memory_length, max_indice, self.work_memory_length)
                        ):
                            self.dataset.append([
                                filename, work_start, work_end, array[work_start: work_end]
                            ])
                            
                    except Exception as e:
                        logger.warning(f"Error loading label {key}: {e}")
                        continue
                        
        except Exception as e:
            logger.error(f"Error loading labels: {e}")
            raise
    
    def _get_cached_video(self, filename: str) -> Optional[str]:
        """Get cached video path if available"""
        cache_path = os.path.join(self.cache_dir, f"{filename}.mp4")
        if os.path.exists(cache_path):
            return cache_path
        return None
    
    def _cache_video(self, filename: str) -> str:
        """Cache video to local storage"""
        cache_path = os.path.join(self.cache_dir, f"{filename}.mp4")
        video_key = os.path.join(Config.PREFIX_VIDEOS, f"{filename}.mp4")
        
        try:
            self.s3.download_file(Config.SOURCE_BUCKET, video_key, cache_path)
            return cache_path
        except Exception as e:
            logger.error(f"Error caching video {filename}: {e}")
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
    
    def load_frames(self, filename: str, start: int, end: int) -> torch.Tensor:
        """Load frames from video with caching"""
        # Check cache first
        cached_path = self._get_cached_video(filename)
        if cached_path is None:
            cached_path = self._cache_video(filename)
            self._cleanup_cache()
            self.video_cache[filename] = cached_path
        
        try:
            cap = cv2.VideoCapture(cached_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            
            frames = []
            frame_idx = start
            
            while frame_idx <= end:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if start <= frame_idx <= end:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = self.transform(frame)
                    frames.append(frame)
                    
                frame_idx += 1
            
            cap.release()
            
            if not frames:
                raise ValueError(f"No frames loaded for {filename} from {start} to {end}")
                
            return torch.stack(frames)
            
        except Exception as e:
            logger.error(f"Error loading frames for {filename}: {e}")
            raise
    
    def load_long_frames(self, filename: str, indices: np.ndarray) -> torch.Tensor:
        """Load long memory frames"""
        cached_path = self._get_cached_video(filename)
        if cached_path is None:
            cached_path = self._cache_video(filename)
            self._cleanup_cache()
            self.video_cache[filename] = cached_path
        
        try:
            cap = cv2.VideoCapture(cached_path)
            frames = []
            
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = self.transform(frame)
                    frames.append(frame)
            
            cap.release()
            
            if not frames:
                raise ValueError(f"No frames loaded for {filename} at indices {indices}")
                
            return torch.stack(frames)
            
        except Exception as e:
            logger.error(f"Error loading long frames for {filename}: {e}")
            raise
    
    def segment_sampler(self, start: int, end: int, num_samples: int) -> np.ndarray:
        """Sample segments uniformly"""
        indices = np.linspace(start, end, num_samples)
        return np.sort(indices).astype(np.int32)
    
    def uniform_sampler(self, start: int, end: int, num_samples: int, sample_rate: int) -> np.ndarray:
        """Sample uniformly with given rate"""
        indices = np.arange(start, end + 1)[::sample_rate]
        padding = num_samples - indices.shape[0]
        if padding > 0:
            indices = np.concatenate((np.zeros(padding), indices))
        return np.sort(indices).astype(np.int32)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item from dataset"""
        try:
            session, work_start, work_end, target = self.dataset[index]
            
            # Load work memory frames
            frames = self.load_frames(session, work_start, work_end)
            
            # Get target
            work_memory_sample_rate = getattr(self, 'work_memory_sample_rate', 1)
            target = target[::work_memory_sample_rate]
            
            # Get work memory indices
            work_indices = np.arange(work_start, work_end).clip(0)
            work_indices = work_indices[::work_memory_sample_rate]
            work_visual_inputs = frames[work_indices]
            
            # Get long memory
            long_memory_num_samples = getattr(self, 'long_memory_num_samples', 0)
            if long_memory_num_samples > 0:
                long_start = max(0, work_start - self.long_memory_length)
                long_end = work_start - 1
                
                if hasattr(self, 'training') and self.training:
                    long_indices = self.segment_sampler(
                        long_start, long_end, long_memory_num_samples
                    ).clip(0)
                else:
                    long_memory_sample_rate = getattr(self, 'long_memory_sample_rate', 1)
                    long_indices = self.uniform_sampler(
                        long_start, long_end, long_memory_num_samples, long_memory_sample_rate
                    ).clip(0)
                
                long_visual_inputs = self.load_long_frames(session, long_indices)
            else:
                long_visual_inputs = None
            
            # Combine visual inputs
            if long_visual_inputs is not None:
                fusion_visual_inputs = torch.cat((long_visual_inputs, work_visual_inputs))
            else:
                fusion_visual_inputs = work_visual_inputs
            
            # Reshape to (C, T, H, W)
            fusion_visual_inputs = fusion_visual_inputs.permute(1, 0, 2, 3)
            target = torch.as_tensor(target.astype(np.float32))
            
            return fusion_visual_inputs, target
            
        except Exception as e:
            logger.error(f"Error getting item {index}: {e}")
            # Return a dummy sample to prevent training from crashing
            dummy_visual = torch.zeros(3, self.work_memory_length, 224, 224)
            dummy_target = torch.zeros(self.work_memory_length)
            return dummy_visual, dummy_target
    
    def __len__(self) -> int:
        """Get dataset length"""
        return len(self.dataset)
    
    def cleanup(self) -> None:
        """Clean up cached files"""
        for cached_path in self.video_cache.values():
            if os.path.exists(cached_path):
                os.remove(cached_path)
        self.video_cache.clear()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.cleanup()
