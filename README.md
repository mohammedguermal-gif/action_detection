# Multi-Label Action Detection System

A spatio-temporal action detection system for real-time multi-label action classification in videos using X3D backbone and Transformer-based temporal modeling.

## 🎯 Project Overview

This project implements a deep learning system for **multi-label action detection** in videos, where each frame can contain multiple simultaneous actions. The system uses:

- **X3D (3D CNN)** backbone for spatial feature extraction
- **Transformer encoder** for temporal modeling
- **Multi-label classification** with sigmoid activation
- **mAP (mean Average Precision)** as the primary evaluation metric

## 🏗️ Architecture

```
Input Video (B, T, C, H, W) 
    ↓
X3D Backbone (Spatial Features)
    ↓
Transformer Encoder (Temporal Modeling)
    ↓
Linear Classifier
    ↓
Sigmoid Activation
    ↓
Output (B, T, num_classes) - Multi-label predictions
```

## 📁 Project Structure

```
action_detection/
├── SpatioTemporal_model.py      # Main model implementation
├── action_detection_loader.py   # Original data loader
├── improved_data_loader.py      # Enhanced data loader with caching
├── x3d_model.py                 # X3D backbone implementation
├── transformer/                 # Transformer components
│   ├── __init__.py
│   ├── multihead_attention.py
│   ├── position_encoding.py
│   ├── transformer.py
│   └── utils.py
├── normalized_linear.py         # Custom linear layer
├── config.py                    # Configuration management
├── metrics.py                   # Multi-label evaluation metrics
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
├── online_detection_example.py  # Online detection example
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install required dependencies
pip install torch torchvision opencv-python boto3 numpy pandas scikit-learn matplotlib
```

### 2. Configuration

Edit `config.py` to match your setup:

```python
class Config:
    # Model parameters
    NUM_CLASSES = 10  # Number of action classes
    WORK_MEMORY_LENGTH = 16  # Current detection window
    LONG_MEMORY_LENGTH = 32  # Historical context
    
    # S3 configuration
    SOURCE_BUCKET = 'your-bucket-name'
    TRAIN_LABEL_DIR = 'path/to/train/labels/'
    VAL_LABEL_DIR = 'path/to/val/labels/'
    PREFIX_VIDEOS = 'path/to/videos/'
```

### 3. Data Preparation

Organize your data in S3:

```
your-bucket/
├── path/to/videos/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
├── path/to/train/labels/
│   ├── video1_labels.npy
│   ├── video2_labels.npy
│   └── ...
└── path/to/val/labels/
    ├── video10_labels.npy
    ├── video11_labels.npy
    └── ...
```

**Label Format**: Each `.npy` file should contain a binary array of shape `(T, num_classes)` where:
- `T` = number of frames in the video
- `num_classes` = number of action classes
- `1` = action present, `0` = action absent

### 4. Training

```bash
# Basic training
python train.py --epochs 100 --batch_size 4 --lr 1e-4

# Resume from checkpoint
python train.py --resume checkpoint_epoch_50.pt --epochs 100
```

### 5. Evaluation

```bash
# Evaluate trained model
python evaluate.py
```

## 📊 Data Loaders

### Original Data Loader (`action_detection_loader.py`)

**Features:**
- Loads video frames from S3
- Applies image transforms
- Handles work and long memory windows
- Basic error handling

**Usage:**
```python
from action_detection_loader import ActionDetectionLoader

loader = ActionDetectionLoader(
    label_dir="path/to/labels/",
    work_memory_length=16,
    long_memory_length=32,
    transform=transforms
)
```

### Improved Data Loader (`improved_data_loader.py`)

**Enhanced Features:**
- **Video caching** to reduce S3 API calls
- **Better error handling** and recovery
- **Memory management** with configurable cache size
- **Type hints** and comprehensive documentation
- **Graceful degradation** for corrupted data

**Usage:**
```python
from improved_data_loader import ImprovedActionDetectionLoader

loader = ImprovedActionDetectionLoader(
    label_dir="path/to/labels/",
    work_memory_length=16,
    long_memory_length=32,
    cache_dir="/tmp/video_cache",
    max_cache_size=10
)
```

**Key Improvements:**
- Downloads videos once and caches locally
- Handles network failures gracefully
- Automatic cache cleanup
- Better memory efficiency

## 🎯 Model Architecture

### SpatioTemporalModel

**Input:** Video frames `(B, T, C, H, W)`
**Output:** Action predictions `(B, T, num_classes)`

**Components:**
1. **X3D Backbone**: Extracts spatial features from video frames
2. **Transformer Encoder**: Models temporal relationships
3. **Linear Classifier**: Maps features to action classes
4. **Sigmoid Activation**: Produces multi-label probabilities

**Key Features:**
- Multi-label classification (multiple actions per frame)
- Temporal context modeling
- Memory-efficient design
- Real-time inference capable

## 📈 Evaluation Metrics

### Primary Metrics

1. **mAP (mean Average Precision)**
   - Primary metric for multi-label classification
   - Considers confidence scores and ranking
   - Range: 0.0 to 1.0 (higher is better)

2. **Frame Accuracy**
   - Percentage of frames with exact label matches
   - Binary metric (exact match or not)
   - Range: 0.0 to 1.0 (higher is better)

### Additional Metrics

- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **Per-class AP**: Average precision for each action class

## 🔧 Configuration

### Model Parameters

```python
# In config.py
NUM_CLASSES = 10              # Number of action classes
WORK_MEMORY_LENGTH = 16       # Current detection window
LONG_MEMORY_LENGTH = 32       # Historical context
NUM_HEADS = 8                 # Transformer attention heads
DROPOUT = 0.1                 # Dropout rate
ACTIVATION = 'relu'           # Activation function
```

### Data Parameters

```python
BATCH_SIZE = 4                # Training batch size
NUM_WORKERS = 4               # Data loading workers
FRAME_SIZE = (224, 224)       # Input frame size
```

### Training Parameters

```python
LEARNING_RATE = 1e-4          # Learning rate
WEIGHT_DECAY = 1e-5           # Weight decay
EPOCHS = 100                  # Number of training epochs
```

## 🚀 Usage Examples

### Training with S3 Checkpoints

All checkpoints are automatically saved to S3: `s3://veesion-data-analyses/sandbox/mohammed/checkpoints/action_detection/`

```bash
# Train action detection model
python train.py --epochs 100 --batch_size 4 --lr 1e-4

# Resume training from S3 checkpoint
python train.py --epochs 100 --resume_from s3://veesion-data-analyses/sandbox/mohammed/checkpoints/action_detection/checkpoint_epoch_50.pth

# Train with custom data path
python train.py --epochs 100 --data_path /path/to/custom/data
```

### Evaluation

```bash
# Evaluate with S3 checkpoint
python evaluate.py --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/action_detection/best_model.pth

# Evaluate with custom threshold
python evaluate.py --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/action_detection/best_model.pth --threshold 0.3

# Evaluate with custom data path
python evaluate.py --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/action_detection/best_model.pth --data_path /path/to/custom/data
```

## 📊 Evaluation Metrics Explained

### **mAP vs Accuracy in Action Detection**

| Metric | Description | Threshold Dependent | Use Case |
|--------|-------------|-------------------|----------|
| **mAP** | Mean Average Precision across all thresholds | ❌ **No** | **Primary metric** - measures overall model quality |
| **Accuracy** | Exact match accuracy per frame | ✅ **Yes** | **Secondary metric** - measures frame-level correctness |

#### **mAP (Mean Average Precision):**
- ✅ **Threshold-independent** - calculated across all possible thresholds (0.0 to 1.0)
- ✅ **Gold standard** for multi-label classification
- ✅ **Range**: 0.0 to 1.0 (higher is better)
- ✅ **Formula**: Average of per-class AP across all classes

#### **Accuracy (Frame-level):**
- ✅ **Threshold-dependent** - requires a threshold to convert probabilities to binary predictions
- ✅ **Measures**: How many frames have **exact match** between predicted and ground truth classes
- ✅ **Range**: 0.0 to 1.0 (higher is better)
- ✅ **Formula**: `correct_frames / total_frames`

#### **Example:**
```python
# Ground truth: [1, 0, 1, 0]  (classes 0 and 2 are active)
# Predictions: [0.8, 0.2, 0.9, 0.1]  (after sigmoid)

# With threshold = 0.5:
# Binary preds: [1, 0, 1, 0]  → Accuracy = 1.0 (perfect match)

# With threshold = 0.7:
# Binary preds: [1, 0, 1, 0]  → Accuracy = 1.0 (still perfect)

# With threshold = 0.9:
# Binary preds: [0, 0, 1, 0]  → Accuracy = 0.75 (class 0 missed)
```

### **Why mAP is Primary:**
- **mAP** considers the **confidence scores** and **ranking** of predictions
- **Accuracy** only considers **binary decisions** at a specific threshold
- **mAP** is more robust and informative for model comparison

## 🔄 Action Detection vs Action Classification Metrics

### **Action Detection (Multi-label, Frame-level):**
- **Task**: Multiple actions per frame, frame-by-frame prediction
- **Output**: `(B, T, num_classes)` - predictions for each frame
- **Primary Metric**: **mAP** (threshold-independent)
- **Secondary Metric**: **Frame Accuracy** (threshold-dependent)
- **Loss**: `BCEWithLogitsLoss` (sigmoid activation)

### **Action Classification (Single-label, Clip-level):**
- **Task**: One action per video clip
- **Output**: `(B, num_classes)` - single prediction per clip
- **Primary Metric**: **Accuracy** (threshold-independent with softmax)
- **Secondary Metric**: **Per-class Precision/Recall/F1**
- **Loss**: `CrossEntropyLoss` (softmax activation)

### **Key Differences:**

| Aspect | Action Detection | Action Classification |
|--------|------------------|----------------------|
| **Granularity** | Frame-level | Clip-level |
| **Labels per sample** | Multiple | Single |
| **Primary metric** | mAP | Accuracy |
| **Threshold dependency** | Yes (for accuracy) | No (softmax) |
| **Activation** | Sigmoid | Softmax |
| **Loss function** | BCEWithLogitsLoss | CrossEntropyLoss |

### **Why Different Metrics:**
- **Action Detection**: Needs to handle **multiple simultaneous actions** → mAP is better for ranking
- **Action Classification**: Simple **single-label task** → accuracy is sufficient and intuitive

### Basic Training (Programmatic)

```python
from SpatioTemporal_model import SpatioTemporalModel
from improved_data_loader import ImprovedActionDetectionLoader
from config import Config

# Create model
model = SpatioTemporalModel(
    num_classes=Config.NUM_CLASSES,
    work_memory_length=Config.WORK_MEMORY_LENGTH,
    long_memory_length=Config.LONG_MEMORY_LENGTH,
    num_heads=Config.NUM_HEADS,
    drop_out=Config.DROPOUT,
    activation=Config.ACTIVATION
)

# Create data loader
train_loader = ImprovedActionDetectionLoader(
    label_dir=Config.TRAIN_LABEL_DIR,
    work_memory_length=Config.WORK_MEMORY_LENGTH,
    long_memory_length=Config.LONG_MEMORY_LENGTH
)
```

### Online Detection

```python
from online_action_detection import create_online_detector

# Create online detector
model, detector = create_online_detector(
    num_classes=10,
    work_memory_length=16,
    long_memory_length=32
)

# Process frames in real-time
for frame in video_frames:
    prediction = detector.process_frame(frame)
    if prediction is not None:
        action_class = torch.argmax(prediction).item()
        confidence = prediction[action_class].item()
        print(f"Action: {action_class}, Confidence: {confidence:.3f}")
```

### Evaluation

```python
from metrics import calculate_map, MultiLabelMetrics

# Calculate mAP
mAP = calculate_map(predictions, targets)

# Track metrics during training
metrics_tracker = MultiLabelMetrics(num_classes=10)
metrics_tracker.update(predictions, targets)
metrics = metrics_tracker.compute()
```

## 📊 Training Output

### Per Batch (every 10 batches)
```
Epoch 1, Batch 0, Loss: 0.6931, Batch mAP: 0.5000, Batch Acc: 0.2500
Epoch 1, Batch 10, Loss: 0.6452, Batch mAP: 0.5200, Batch Acc: 0.3000
```

### Per Epoch
```
Epoch 1 - Train Loss: 0.6234, Val Loss: 0.5891, Train mAP: 0.5123, Val mAP: 0.5256, Val Accuracy: 0.3125
Epoch 2 - Train Loss: 0.5678, Val Loss: 0.5432, Train mAP: 0.5789, Val mAP: 0.5923, Val Accuracy: 0.3750
```

## 🛠️ Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install torch torchvision opencv-python boto3
   ```

2. **S3 Access Issues**
   - Verify AWS credentials
   - Check bucket permissions
   - Ensure correct bucket names in config

3. **Memory Issues**
   - Reduce batch size in config
   - Use gradient checkpointing
   - Clear video cache regularly

4. **Video Loading Issues**
   - Check video file formats
   - Verify codec support
   - Check S3 file paths

### Performance Tips

1. **Use SSD storage** for video cache
2. **Increase cache size** for better performance
3. **Use multiple workers** for data loading
4. **Enable mixed precision** training
5. **Monitor GPU memory** usage

## 📝 Data Format

### Video Files
- Format: MP4
- Resolution: Any (will be resized to 224x224)
- Color: RGB

### Label Files
- Format: NumPy arrays (.npy)
- Shape: (T, num_classes)
- Values: 0 or 1 (binary)
- Example:
  ```python
  # video1_labels.npy
  array([[1, 0, 1, 0],  # Frame 0: actions 0 and 2 present
         [1, 0, 1, 0],  # Frame 1: actions 0 and 2 present
         [0, 1, 0, 1],  # Frame 2: actions 1 and 3 present
         ...])
  ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- X3D model from Facebook Research
- Transformer implementation from PyTorch
- Multi-label metrics from scikit-learn

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the configuration settings
3. Check data format requirements
4. Open an issue on GitHub

---

**Happy Action Detecting! 🎬🎯**