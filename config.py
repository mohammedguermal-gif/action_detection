"""
Configuration file for Action Detection Model
"""
import os

class Config:
    """Configuration class for online action detection model"""
    
    # Model parameters
    NUM_CLASSES = 10  # Adjust based on your dataset
    WORK_MEMORY_LENGTH = 16  # Current window for online detection
    LONG_MEMORY_LENGTH = 32  # Historical context
    NUM_HEADS = 8
    DROPOUT = 0.1
    ACTIVATION = 'relu'
    
    # X3D model parameters
    X3D_VERSION = 'M'
    X3D_PRETRAINED_PATH = './x3d_multigrid_kinetics_fb_pretrained.pt'
    
    # S3 checkpoint paths (S3 only, no local storage)
    S3_CHECKPOINT_BASE = 's3://veesion-data-analyses/sandbox/mohammed/checkpoints'
    
    # Data loading parameters
    BATCH_SIZE = 4
    NUM_WORKERS = 4
    FRAME_SIZE = (224, 224)
    
    # X3D model size and transforms
    X3D_MODEL_SIZE = 'M'  # 'S', 'M', or 'XL'
    USE_X3D_TRANSFORMS = True  # Use X3D-specific transforms
    
    # Normalization parameters
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # S3 configuration
    SOURCE_BUCKET = 'scalable-training-dataset'
    OUTPUT_BUCKET = 'veesion-data-analyses'
    PREFIX_GROUNDING = 'gemini_fine_tuning/32k/grounding_results/'
    PREFIX_RESULTS = 'gemini_fine_tuning/32k/people_masks/'
    PREFIX_VIDEOS = 'Simone_28_full/videos'
    
    # Label directories for train/val split (using OUTPUT_BUCKET)
    TRAIN_LABEL_DIR = 'sandbox/mohammed/labels/train/'  # Training labels
    VAL_LABEL_DIR = 'sandbox/mohammed/labels/val/'      # Validation labels
    PREFIX_TRACK_IDS = 'sandbox/mohammed/track_ids/'
    PREFIX_LABELS = 'sandbox/mohammed/labels/'  # Labels prefix for OUTPUT_BUCKET
    
    # Training parameters
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    
    # Memory parameters
    WORK_MEMORY_SAMPLE_RATE = 1
    LONG_MEMORY_SAMPLE_RATE = 2
    
    # Normalization parameters
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    @classmethod
    def get_transform_config(cls):
        """Get transform configuration"""
        return {
            'mean': cls.MEAN,
            'std': cls.STD,
            'frame_size': cls.FRAME_SIZE
        }
    
    @classmethod
    def get_model_config(cls):
        """Get model configuration"""
        return {
            'num_classes': cls.NUM_CLASSES,
            'work_memory_length': cls.WORK_MEMORY_LENGTH,
            'long_memory_length': cls.LONG_MEMORY_LENGTH,
            'num_heads': cls.NUM_HEADS,
            'dropout': cls.DROPOUT,
            'activation': cls.ACTIVATION
        }
    
    @classmethod
    def get_checkpoint_paths(cls, model_name: str = 'action_detection') -> dict:
        """Get checkpoint paths for the model (S3 only)"""
        return {
            's3_base': f"{cls.S3_CHECKPOINT_BASE}/{model_name}",
            'best_model_s3': f"{cls.S3_CHECKPOINT_BASE}/{model_name}/best_model.pth"
        }
