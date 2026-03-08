"""
Evaluation script for action classification
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

from models import create_model
from action_classification_loader import ActionClassificationLoader
from improved_classification_loader_with_split import ImprovedActionClassificationLoaderWithSplit
from config import ClassificationConfig
from checkpoint_utils import create_checkpoint_manager


def load_model_from_checkpoint(checkpoint_path: str, model_type: str, 
                              model_size: str = 'M', model_depth: int = 50,
                              num_classes: int = 9) -> nn.Module:
    """
    Load model from S3 or local checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint (S3 or local)
        model_type: Type of model ('x3d', 'i3d', 'resnext', 'vit')
        model_size: Model size for X3D
        model_depth: Model depth for ResNeXt
        num_classes: Number of classes
        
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
    model_config = {
        'num_classes': num_classes,
        'model_size': model_size,
        'model_depth': model_depth
    }
    
    if model_type == 'vit':
        model_config.update({
            'ssl_checkpoint_path': checkpoint.get('config', {}).get('VIT_SSL_CHECKPOINT'),
            'model_name': 'ViT-L-14-336',
            'pretrained': 'openai'
        })
    
    model = create_model(model_type, **model_config)
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model state from checkpoint")
    else:
        raise ValueError("No model state found in checkpoint")
    
    return model


def evaluate_model(model: nn.Module, data_loader: DataLoader, 
                  device: str = 'cuda') -> Dict:
    """
    Evaluate model on dataset
    
    Args:
        model: Trained model
        data_loader: Data loader for evaluation
        device: Device to run evaluation on
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch_idx, (frames, targets) in enumerate(data_loader):
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Get predictions
            outputs = model(frames)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            # Store results
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            
            if batch_idx % 10 == 0:
                print(f"Processed batch {batch_idx}/{len(data_loader)}")
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_predictions)
    
    # Classification report
    class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
    report = classification_report(all_targets, all_predictions, 
                                target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_training_curves(history_file: str = 'training_history.json'):
    """Plot training curves from history file"""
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
    
    # Accuracy curves
    ax2.plot(epochs, history['train_accuracies'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, history['val_accuracies'], 'r-', label='Val Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    # Per-class precision
    if 'per_class_precision' in history:
        class_names = list(history['per_class_precision'].keys())
        precisions = list(history['per_class_precision'].values())
        ax3.bar(class_names, precisions)
        ax3.set_title('Per-Class Precision')
        ax3.set_xlabel('Class')
        ax3.set_ylabel('Precision')
        ax3.tick_params(axis='x', rotation=45)
    
    # Per-class recall
    if 'per_class_recall' in history:
        class_names = list(history['per_class_recall'].keys())
        recalls = list(history['per_class_recall'].values())
        ax4.bar(class_names, recalls)
        ax4.set_title('Per-Class Recall')
        ax4.set_xlabel('Class')
        ax4.set_ylabel('Recall')
        ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_predictions(model: nn.Module, data_loader: DataLoader, 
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
        for i, (frames, targets) in enumerate(data_loader):
            if i >= num_samples:
                break
                
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Get predictions
            outputs = model(frames)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            print(f"\nSample {i+1}:")
            print(f"Input shape: {frames.shape}")
            print(f"Target shape: {targets.shape}")
            print(f"Prediction shape: {outputs.shape}")
            
            # Analyze each sample in the batch
            for j in range(min(3, frames.shape[0])):  # Show first 3 samples
                target_class = ClassificationConfig.ID_TO_ACTION[targets[j].item()]
                pred_class = ClassificationConfig.ID_TO_ACTION[predictions[j].item()]
                confidence = probabilities[j][predictions[j]].item()
                
                print(f"  Sample {j+1}:")
                print(f"    Ground truth: {target_class}")
                print(f"    Prediction: {pred_class}")
                print(f"    Confidence: {confidence:.3f}")
                
                # Show top 3 predictions
                top3_probs, top3_indices = torch.topk(probabilities[j], 3)
                print(f"    Top 3 predictions:")
                for k in range(3):
                    class_name = ClassificationConfig.ID_TO_ACTION[top3_indices[k].item()]
                    prob = top3_probs[k].item()
                    print(f"      {k+1}. {class_name}: {prob:.3f}")


def main():
    """Main evaluation function"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model_config = ClassificationConfig.get_model_config()
    model = create_model(ClassificationConfig.MODEL_TYPE, **model_config)
    model = model.to(device)
    
    # Load checkpoint if available
    checkpoint_path = 'best_model.pt'
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    except FileNotFoundError:
        print("No checkpoint found, using random weights")
    
    # Create data loader
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(ClassificationConfig.FRAME_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=ClassificationConfig.MEAN, std=ClassificationConfig.STD),
    ])
    
    # Use improved loader with split support if enabled
    if ClassificationConfig.USE_SPLIT_LOADER:
        dataset = ImprovedActionClassificationLoaderWithSplit(
            split='val',
            subset='full',  # Always use full validation set
            work_memory_length=ClassificationConfig.WORK_MEMORY_LENGTH,
            work_memory_sample_rate=ClassificationConfig.WORK_MEMORY_SAMPLE_RATE,
            transform=transform
        )
    else:
        # Fallback to original loader
        dataset = ActionClassificationLoader(
            label_dir=ClassificationConfig.VAL_LABEL_DIR,
            work_memory_length=ClassificationConfig.WORK_MEMORY_LENGTH,
            work_memory_sample_rate=ClassificationConfig.WORK_MEMORY_SAMPLE_RATE,
            transform=transform
        )
    
    data_loader = DataLoader(
        dataset,
        batch_size=ClassificationConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=ClassificationConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    print(f"Evaluating on {len(dataset)} samples")
    
    # Evaluate model
    metrics = evaluate_model(model, data_loader, device)
    
    print("\nEvaluation Results:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    
    print("\nPer-Class Metrics:")
    class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
    for class_name in class_names:
        if class_name in metrics['classification_report']:
            report = metrics['classification_report'][class_name]
            print(f"  {class_name}:")
            print(f"    Precision: {report['precision']:.4f}")
            print(f"    Recall: {report['recall']:.4f}")
            print(f"    F1-Score: {report['f1-score']:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'], class_names)
    
    # Analyze sample predictions
    print("\nAnalyzing sample predictions...")
    analyze_predictions(model, data_loader, device, num_samples=3)
    
    # Plot training curves if available
    try:
        plot_training_curves()
    except FileNotFoundError:
        print("No training history found")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Action Classification Model')
    parser.add_argument('--model', type=str, required=True,
                       choices=['x3d', 'i3d', 'resnext', 'vit'],
                       help='Model type')
    parser.add_argument('--model_size', type=str, default='M',
                       choices=['S', 'M', 'XL'],
                       help='Model size for X3D')
    parser.add_argument('--model_depth', type=int, default=50,
                       choices=[50, 101],
                       help='Model depth for ResNeXt')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint (S3 or local)')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to data')
    parser.add_argument('--num_classes', type=int, default=9,
                       help='Number of classes')
    
    args = parser.parse_args()
    
    # Update config
    if args.data_path:
        ClassificationConfig.DATA_PATH = args.data_path
    
    # Load model from checkpoint
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_type=args.model,
        model_size=args.model_size,
        model_depth=args.model_depth,
        num_classes=args.num_classes
    )
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"Loaded {args.model} model from {args.checkpoint}")
    print(f"Using device: {device}")
    
    # Run evaluation
    run_evaluation(model, device)


if __name__ == "__main__":
    main()

