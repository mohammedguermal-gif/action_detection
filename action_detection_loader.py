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



s3 = boto3.client('s3')
source_bucket = 'scalable-training-dataset'  # Bucket to read from
prefix_grounding = 'gemini_fine_tuning/32k/grounding_results/'
prefix_results = 'gemini_fine_tuning/32k/people_masks/'
prefix_videos = 'Simone_28_full/videos'

# S3 configuration for saving processed arrays
output_bucket = 'veesion-data-analyses'  # Your S3 bucket for saving
prefix_labels = 'sandbox/mohammed/labels/'  # S3 path for label arrays (using OUTPUT_BUCKET)
prefix_track_ids = 'sandbox/mohammed/track_ids/'  # S3 path for track_ids arrays
transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class ActionDetectionLoader(data.Dataset):
    def __init__(self, label_dir, work_memory_length, long_memory_length,transform=None):
        self.label_dir = label_dir
        self.transform = transform
        self.labels = []
        self.videos = []
        self.work_memory_length = work_memory_length
        self.long_memory_length = long_memory_length
        self.load_labels()
        self.load_videos()
        self.load_labels()
        
    def load_labels(self):
        self.dataset = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=output_bucket, Prefix=prefix_labels):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                filename = key.split("/")[-1].split(".")[0]
                array = np.load(io.BytesIO(s3.get_object(Bucket=output_bucket, Key=key)['Body'].read()))
                seq_len = array.shape[0]
                if np.where(array == 1)[0].shape[0] == 0:
                    continue
        #get the min indice where array is 1
        min_indice = np.where(array == 1)[0][0]
        #get the max indice where array is 1
        max_indice = np.where(array == 1)[0][-1]
        seed = max(0, min_indice - np.random.randint(self.work_memory_length)) if hasattr(self, 'training') and self.training else 0
        for work_start, work_end in zip(
            range(seed, max_indice, self.work_memory_length),
            range(seed + self.work_memory_length, max_indice, self.work_memory_length)):
            self.dataset.append([
                filename, work_start, work_end, array[work_start: work_end],
            ])
    def segment_sampler(self, start, end, num_samples):
        indices = np.linspace(start, end, num_samples)
        return np.sort(indices).astype(np.int32)

    def uniform_sampler(self, start, end, num_samples, sample_rate):
        indices = np.arange(start, end + 1)[::sample_rate]
        padding = num_samples - indices.shape[0]
        if padding > 0:
            indices = np.concatenate((np.zeros(padding), indices))
        return np.sort(indices).astype(np.int32)
    
    def load_frames(self, filename,start,end):
        video_key = os.path.join(prefix_videos, filename+'.mp4')
        video_local_path = f"/tmp/{video_key}"
        s3.download_file(source_bucket, video_key, video_local_path)
        cap = cv2.VideoCapture(video_local_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ret, frame = cap.read()
        frames = []
        idx = start
        while ret:
            ret, frame = cap.read()
            if idx >= start and idx <= end:
                frame = self.transform(frame)
                frames.append(frame)
            if idx == end:
                break
            idx += 1
        cap.release()
        os.remove(video_local_path)
        frames = torch.stack(frames)
        return frames
    def load_long_frames(self, filename,indices):
        video_key = os.path.join(prefix_videos, filename+'.mp4')
        video_local_path = f"/tmp/{video_key}"
        s3.download_file(source_bucket, video_key, video_local_path)
        cap = cv2.VideoCapture(video_local_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        ret, frame = cap.read()
        frames = []
        idx = 0
        while ret:
            ret, frame = cap.read()
            if idx >= indices[0] and idx <= indices[1]:
                if idx in indices:
                    #apply transforms to frame
                    frame = self.transform(frame)
                    frames.append(frame)
            if idx == indices[1]:
                break
            idx += 1
        cap.release()
        os.remove(video_local_path)
        frames = torch.stack(frames)
        return frames

    def __getitem__(self, index):
        session, work_start, work_end, target = self.dataset[index]
        frames = self.load_frames(session, work_start, work_end)

        

        # Get target
        work_memory_sample_rate = getattr(self, 'work_memory_sample_rate', 1)
        target = target[::work_memory_sample_rate]

        # Get work memory
        work_indices = np.arange(work_start, work_end).clip(0)
        work_indices = work_indices[::work_memory_sample_rate]
        work_visual_inputs = frames[work_indices]
        

        # Get long memory
        long_memory_num_samples = getattr(self, 'long_memory_num_samples', 0)
        if long_memory_num_samples > 0:
            long_start, long_end = max(0, work_start - self.long_memory_length), work_start - 1
            if hasattr(self, 'training') and self.training:
                long_indices = self.segment_sampler(
                    long_start,
                    long_end,
                    long_memory_num_samples).clip(0)
            else:
                long_memory_sample_rate = getattr(self, 'long_memory_sample_rate', 1)
                long_indices = self.uniform_sampler(
                    long_start,
                    long_end,
                    long_memory_num_samples,
                    long_memory_sample_rate).clip(0)
            long_visual_inputs = self.load_long_frames(session, long_indices)
            

            # Get memory key padding mask
            
        else:
            long_visual_inputs = None
            long_motion_inputs = None
            memory_key_padding_mask = None

        # Get all memory
        if long_visual_inputs is not None:
            fusion_visual_inputs = np.concatenate((long_visual_inputs, work_visual_inputs))
            
        else:
            fusion_visual_inputs = work_visual_inputs
            

        # Convert to tensor
        fusion_visual_inputs = torch.as_tensor(fusion_visual_inputs.astype(np.float32))
        # resize fusion_visual_inputs to size C,T,H,W
        fusion_visual_inputs = fusion_visual_inputs.permute(1, 0, 2, 3)

        
        target = torch.as_tensor(target.astype(np.float32))

        
        return fusion_visual_inputs, target

    def __len__(self):
        return len(self.dataset)