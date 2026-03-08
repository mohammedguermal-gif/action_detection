"""
Evaluation script for multi-label action detection
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List

from SpatioTemporal_model import SpatioTemporalModel
from improved_data_loader import ImprovedActionDetectionLoader
from config import Config
from metrics import calculate_map, calculate_per_class_ap, MultiLabelMetrics
from checkpoint_utils import create_checkpoint_manager


def load_model_from_checkpoint(checkpoint_path: str, config: Config) -> SpatioTemporalModel:
    """
    Load model from S3 or local checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint (S3 or local)
        config: Configuration object
        
    Returns:
        Loaded model
    """
    # Create checkpoint manager
    checkpoint_manager = create_checkpoint_manager()
    
    # Load checkpoint
    checkpoint = checkpoint_manager.load_checkpoint(checkpoint_path)
    if checkpoint is None:
        raise ValueError(f"Failed to load checkpoint from {checkpoint_path}")
    
    # Create model
    model = SpatioTemporalModel(
        num_classes=config.NUM_CLASSES,
        work_memory_length=config.WORK_MEMORY_LENGTH,
        long_memory_length=config.LONG_MEMORY_LENGTH,
        num_heads=config.NUM_HEADS,
        dropout=config.DROPOUT,
        activation=config.ACTIVATION
    )
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model state from checkpoint")
    else:
        raise ValueError("No model state found in checkpoint")
    
    return model


def evaluate_model(model: SpatioTemporalModel, data_loader: DataLoader, 
                  device: str = 'cuda', threshold: float = 0.5) -> Dict:
    """
    Evaluate model on dataset
    
    Args:
        model: Trained model
        data_loader: Data loader for evaluation
        device: Device to run evaluation on
        threshold: Threshold for binary classification
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    metrics_tracker = MultiLabelMetrics(Config.NUM_CLASSES, threshold)
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx, (visual_inputs, targets) in enumerate(data_loader):
            visual_inputs = visual_inputs.to(device)
            targets = targets.to(device)
            
            # Get predictions
            outputs = model(visual_inputs)  # Already has sigmoid applied
            predictions = outputs
            
            # Store for detailed analysis
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            
            # Update metrics
            metrics_tracker.update(predictions, targets)
            
            if batch_idx % 10 == 0:
                print(f"Processed batch {batch_idx}/{len(data_loader)}")
    
    # Compute final metrics
    metrics = metrics_tracker.compute()
    
    # Add per-class analysis
    all_pred_tensor = torch.cat(all_predictions, dim=0)
    all_target_tensor = torch.cat(all_targets, dim=0)
    
    per_class_ap = calculate_per_class_ap(all_pred_tensor, all_target_tensor)
    metrics['per_class_ap'] = per_class_ap
    
    return metrics


def plot_training_curves(history_file: str = 'training_history.json'):
    """Plot training curves from history file"""
    import json
    
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Val Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # mAP curves
    ax2.plot(epochs, history['train_maps'], 'b-', label='Train mAP')
    ax2.plot(epochs, history['val_maps'], 'r-', label='Val mAP')
    ax2.set_title('Training and Validation mAP')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mAP')
    ax2.legend()
    ax2.grid(True)
    
    # Per-class AP (if available)
    if 'per_class_ap' in history:
        class_names = [f'Class {i}' for i in range(len(history['per_class_ap']))]
        ax3.bar(class_names, history['per_class_ap'])
        ax3.set_title('Per-Class Average Precision')
        ax3.set_xlabel('Class')
        ax3.set_ylabel('AP')
        ax3.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_predictions(model: SpatioTemporalModel, data_loader: DataLoader, 
                       device: str = 'cuda', num_samples: int = 5):
    """
    Analyze predictions on sample data
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to run on
        num_samples: Number of samples to analyze
    """
    model.eval()
    
    with torch.no_grad():
        for i, (visual_inputs, targets) in enumerate(data_loader):
            if i >= num_samples:
                break
                
            visual_inputs = visual_inputs.to(device)
            targets = targets.to(device)
            
            # Get predictions
            predictions = model(visual_inputs)
            
            # Convert to binary predictions
            pred_binary = (predictions > 0.5).float()
            
            print(f"\nSample {i+1}:")
            print(f"Input shape: {visual_inputs.shape}")
            print(f"Target shape: {targets.shape}")
            print(f"Prediction shape: {predictions.shape}")
            
            # Analyze each frame
            for t in range(predictions.shape[1]):  # For each time step
                frame_targets = targets[0, t].cpu().numpy()
                frame_preds = predictions[0, t].cpu().numpy()
                frame_binary = pred_binary[0, t].cpu().numpy()
                
                active_classes = np.where(frame_targets == 1)[0]
                predicted_classes = np.where(frame_binary == 1)[0]
                
                print(f"  Frame {t}:")
                print(f"    Ground truth classes: {active_classes}")
                print(f"    Predicted classes: {predicted_classes}")
                print(f"    Prediction confidences: {frame_preds[active_classes]}")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Action Detection Model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint (S3 or local)')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to data')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Threshold for binary classification')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Update config
    if args.data_path:
        Config.DATA_PATH = args.data_path
    
    # Load model from checkpoint
    model = load_model_from_checkpoint(args.checkpoint, Config)
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from {args.checkpoint}")
    
    # Create data loader
    dataset = ImprovedActionDetectionLoader(
        label_dir=Config.VAL_LABEL_DIR,
        work_memory_length=Config.WORK_MEMORY_LENGTH,
        long_memory_length=Config.LONG_MEMORY_LENGTH,
        cache_dir="/tmp/video_cache_eval",
        training=False
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    print(f"Evaluating on {len(dataset)} samples")
    
    # Evaluate model
    metrics = evaluate_model(model, data_loader, device, args.threshold)
    
    print("\nEvaluation Results:")
    print(f"mAP: {metrics['mAP']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"Frame Accuracy: {metrics['frame_accuracy']:.4f}")
    
    print("\nPer-Class Average Precision:")
    for i, ap in enumerate(metrics['per_class_ap']):
        print(f"  Class {i}: {ap:.4f}")
    
    # Analyze sample predictions
    print("\nAnalyzing sample predictions...")
    analyze_predictions(model, data_loader, device, num_samples=3)
    
    # Plot training curves if available
    try:
        plot_training_curves()
    except FileNotFoundError:
        print("No training history found")


if __name__ == "__main__":
    main()



