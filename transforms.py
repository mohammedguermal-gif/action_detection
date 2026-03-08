"""
Custom transforms for X3D action detection model
"""
import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import numpy as np
import random
from PIL import Image


class MultiScaleRandomCropMultigrid(object):
    """Multi-scale random crop for multigrid training"""
    
    def __init__(self, scales, size):
        self.scales = scales
        self.size = size
    
    def __call__(self, img):
        scale = random.choice(self.scales)
        scaled_size = int(self.size * scale)
        return F.resize(img, (scaled_size, scaled_size))


class CenterCropScaled(object):
    """Center crop with scaling"""
    
    def __init__(self, size):
        self.size = size
    
    def __call__(self, img):
        # Scale to maintain aspect ratio
        w, h = img.size
        if w > h:
            new_w = int(w * self.size / h)
            img = F.resize(img, (self.size, new_w))
        else:
            new_h = int(h * self.size / w)
            img = F.resize(img, (new_h, self.size))
        
        # Center crop
        return F.center_crop(img, self.size)


class Scale(object):
    """Scale image maintaining aspect ratio"""
    
    def __init__(self, size):
        self.size = size
    
    def __call__(self, img):
        w, h = img.size
        if w > h:
            new_w = int(w * self.size / h)
            img = F.resize(img, (self.size, new_w))
        else:
            new_h = int(h * self.size / w)
            img = F.resize(img, (new_h, self.size))
        return img


class MultiScaleCornerCrop(object):
    """Multi-scale corner crop for data augmentation"""
    
    def __init__(self, scales, size):
        self.scales = scales
        self.size = size
    
    def __call__(self, img):
        scale = random.choice(self.scales)
        scaled_size = int(self.size * scale)
        
        # Scale image
        w, h = img.size
        if w > h:
            new_w = int(w * scaled_size / h)
            img = F.resize(img, (scaled_size, new_w))
        else:
            new_h = int(h * scaled_size / w)
            img = F.resize(img, (new_h, scaled_size))
        
        # Random corner crop
        w, h = img.size
        th, tw = self.size, self.size
        
        if w == tw and h == th:
            return img
        
        corner = random.randint(0, 3)
        if corner == 0:  # Top-left
            x1, y1 = 0, 0
        elif corner == 1:  # Top-right
            x1, y1 = w - tw, 0
        elif corner == 2:  # Bottom-left
            x1, y1 = 0, h - th
        else:  # Bottom-right
            x1, y1 = w - tw, h - th
        
        return F.crop(img, y1, x1, th, tw)


class ToTensor255(object):
    """Convert PIL image to tensor and scale to [0, 1]"""
    
    def __call__(self, img):
        return F.to_tensor(img)


def get_x3d_transforms(model_size='M', mode='train'):
    """
    Get appropriate transforms for X3D model
    
    Args:
        model_size: X3D model size ('S', 'M', 'XL')
        mode: 'train' or 'val'
    
    Returns:
        Compose transform
    """
    # X3D model configurations
    crop_sizes = {'S': 160, 'M': 224, 'XL': 312}
    resize_sizes = {'S': [180., 225.], 'M': [256., 256.], 'XL': [360., 450.]}
    
    crop_size = crop_sizes[model_size]
    resize_size = resize_sizes[model_size]
    
    # Normalization parameters
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    if mode == 'train':
        # Training transforms with augmentation
        train_transforms = transforms.Compose([
            MultiScaleRandomCropMultigrid([crop_size/i for i in resize_size], crop_size),
            transforms.RandomHorizontalFlip(),
            ToTensor255(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return train_transforms
    
    else:
        # Validation transforms without augmentation
        val_transforms = transforms.Compose([
            CenterCropScaled(crop_size),
            ToTensor255(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return val_transforms


def get_alternative_transforms(mode='train'):
    """
    Alternative transform configuration
    
    Args:
        mode: 'train' or 'val'
    
    Returns:
        Compose transform
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    normalize = transforms.Normalize(mean=mean, std=std)
    
    if mode == 'train':
        train_transforms = transforms.Compose([
            Scale(256),
            transforms.RandomHorizontalFlip(),
            MultiScaleCornerCrop([1, 0.875, 0.75, 0.65625], 224),
            transforms.ToTensor(),
            normalize
        ])
        return train_transforms
    
    else:
        val_transforms = transforms.Compose([
            Scale(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])
        return val_transforms


# Default transforms for easy import
DEFAULT_TRAIN_TRANSFORMS = get_x3d_transforms('M', 'train')
DEFAULT_VAL_TRANSFORMS = get_x3d_transforms('M', 'val')

