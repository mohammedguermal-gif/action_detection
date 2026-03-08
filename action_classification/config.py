"""
Configuration file for Action Classification
"""
import os
from typing import Dict

class ClassificationConfig:
    """Configuration class for action classification"""
    
    # Model parameters
    NUM_CLASSES = 9  # Number of action classes
    MODEL_TYPE = 'x3d'  # 'x3d', 'i3d', 'resnext', 'vit'
    MODEL_SIZE = 'M'  # For X3D: 'S', 'M', 'XL'
    MODEL_DEPTH = 50  # For ResNeXt: 50, 101
    
    # ViT parameters
    VIT_MODEL_NAME = 'ViT-L-14-336'  # ViT model name
    VIT_PRETRAINED = 'openai'  # Pretrained weights
    VIT_SSL_CHECKPOINT = '/home/ec2-user/ssl_training/outputs/simclr_vitl14_336/checkpoints/last.pt'  # SSL checkpoint path
    VIT_FREEZE_BACKBONE = False  # Whether to freeze ViT backbone
    
    # Training parameters
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    DROPOUT = 0.5
    
    # Data parameters
    WORK_MEMORY_LENGTH = 16  # Number of frames per sample
    WORK_MEMORY_SAMPLE_RATE = 1  # Frame sampling rate
    FRAME_SIZE = (224, 224)
    NUM_WORKERS = 4
    
    # Data split parameters
    TRAIN_SUBSET = 'full'  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'full'
    USE_SPLIT_LOADER = True  # Use improved loader with split support
    
    # S3 configuration
    SOURCE_BUCKET = 'scalable-training-dataset'
    OUTPUT_BUCKET = 'veesion-data-analyses'
    PREFIX_GROUNDING = 'gemini_fine_tuning/32k/grounding_results/'
    PREFIX_RESULTS = 'gemini_fine_tuning/32k/people_masks/'
    PREFIX_VIDEOS = 'Simone_28_full/videos'
    ANNOTATION_FILE = 'train.json'
    
    # Label directories for train/val split (using OUTPUT_BUCKET)
    TRAIN_LABEL_DIR = 'sandbox/mohammed/labels/train/'
    VAL_LABEL_DIR = 'sandbox/mohammed/labels/val/'
    PREFIX_LABELS = 'sandbox/mohammed/labels/'  # Labels prefix for OUTPUT_BUCKET
    
    # Pretrained model paths (all using S3)
    X3D_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/x3d_multigrid_kinetics_fb_pretrained.pt'
    I3D_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/rgb_imagenet.pt'
    RESNEXT_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/resnext-101-kinetics.pth'
    
    # S3 checkpoint paths (S3 only, no local storage)
    S3_CHECKPOINT_BASE = 's3://veesion-data-analyses/sandbox/mohammed/checkpoints'
    
    # Normalization parameters
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Action class mapping
    ACTION_IDS = {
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
    
    # Reverse mapping for class names
    ID_TO_ACTION = {v: k for k, v in ACTION_IDS.items()}
    
    @classmethod
    def get_model_config(cls):
        """Get model configuration"""
        config = {
            'num_classes': cls.NUM_CLASSES,
            'dropout': cls.DROPOUT
        }
        
        if cls.MODEL_TYPE == 'x3d':
            config.update({
                'model_size': cls.MODEL_SIZE,
                'pretrained_path': cls.X3D_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'i3d':
            config.update({
                'pretrained_path': cls.I3D_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'resnext':
            config.update({
                'model_depth': cls.MODEL_DEPTH,
                'pretrained_path': cls.RESNEXT_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'vit':
            config.update({
                'model_name': cls.VIT_MODEL_NAME,
                'pretrained': cls.VIT_PRETRAINED,
                'ssl_checkpoint_path': cls.VIT_SSL_CHECKPOINT,
                'freeze_backbone': cls.VIT_FREEZE_BACKBONE
            })
        
        return config
    
    @classmethod
    def get_checkpoint_paths(cls, model_type: str, model_size: str = 'M', model_depth: int = 50) -> Dict[str, str]:
        """Get checkpoint paths for a model (S3 only)"""
        if model_type == 'x3d':
            model_name = f'x3d_{model_size.lower()}'
        elif model_type == 'i3d':
            model_name = 'i3d'
        elif model_type == 'resnext':
            model_name = f'resnext{model_depth}'
        elif model_type == 'vit':
            model_name = 'vit_l14_336'
        else:
            model_name = f'{model_type}_{model_size.lower()}'
        
        return {
            's3_base': f"{cls.S3_CHECKPOINT_BASE}/{model_name}",
            'best_model_s3': f"{cls.S3_CHECKPOINT_BASE}/{model_name}/best_model.pth"
        }
    
    @classmethod
    def get_data_config(cls):
        """Get data configuration"""
        return {
            'work_memory_length': cls.WORK_MEMORY_LENGTH,
            'work_memory_sample_rate': cls.WORK_MEMORY_SAMPLE_RATE,
            'frame_size': cls.FRAME_SIZE,
            'mean': cls.MEAN,
            'std': cls.STD
        }
    
    @classmethod
    def get_training_config(cls):
        """Get training configuration"""
        return {
            'batch_size': cls.BATCH_SIZE,
            'learning_rate': cls.LEARNING_RATE,
            'weight_decay': cls.WEIGHT_DECAY,
            'epochs': cls.EPOCHS,
            'num_workers': cls.NUM_WORKERS
        }
