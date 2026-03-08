"""
Metrics for multi-label action detection
"""
import torch
import numpy as np
from typing import List, Tuple
from sklearn.metrics import average_precision_score


def calculate_map(predictions: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Calculate mean Average Precision (mAP) for multi-label classification
    
    Args:
        predictions: Predicted probabilities (B, T, C) with sigmoid applied
        targets: Ground truth binary labels (B, T, C)
        threshold: Threshold for converting probabilities to binary predictions
        
    Returns:
        mAP score
    """
    # Convert to numpy for sklearn
    pred_np = predictions.detach().cpu().numpy()
    target_np = targets.detach().cpu().numpy()
    
    # Flatten batch and time dimensions
    pred_flat = pred_np.reshape(-1, pred_np.shape[-1])  # (B*T, C)
    target_flat = target_np.reshape(-1, target_np.shape[-1])  # (B*T, C)
    
    # Calculate AP for each class
    aps = []
    for class_idx in range(pred_flat.shape[1]):
        y_true = target_flat[:, class_idx]
        y_scores = pred_flat[:, class_idx]
        
        # Skip if no positive samples for this class
        if np.sum(y_true) == 0:
            continue
            
        # Calculate average precision for this class
        ap = average_precision_score(y_true, y_scores)
        aps.append(ap)
    
    # Return mean AP across all classes
    return np.mean(aps) if aps else 0.0


def calculate_per_class_ap(predictions: torch.Tensor, targets: torch.Tensor) -> List[float]:
    """
    Calculate Average Precision for each class separately
    
    Args:
        predictions: Predicted probabilities (B, T, C) with sigmoid applied
        targets: Ground truth binary labels (B, T, C)
        
    Returns:
        List of AP scores for each class
    """
    pred_np = predictions.detach().cpu().numpy()
    target_np = targets.detach().cpu().numpy()
    
    # Flatten batch and time dimensions
    pred_flat = pred_np.reshape(-1, pred_np.shape[-1])
    target_flat = target_np.reshape(-1, target_np.shape[-1])
    
    aps = []
    for class_idx in range(pred_flat.shape[1]):
        y_true = target_flat[:, class_idx]
        y_scores = pred_flat[:, class_idx]
        
        if np.sum(y_true) == 0:
            aps.append(0.0)  # No positive samples
        else:
            ap = average_precision_score(y_true, y_scores)
            aps.append(ap)
    
    return aps


def calculate_precision_recall_f1(predictions: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Tuple[float, float, float]:
    """
    Calculate precision, recall, and F1 score for multi-label classification
    
    Args:
        predictions: Predicted probabilities (B, T, C) with sigmoid applied
        targets: Ground truth binary labels (B, T, C)
        threshold: Threshold for converting probabilities to binary predictions
        
    Returns:
        Tuple of (precision, recall, f1)
    """
    # Convert probabilities to binary predictions
    pred_binary = (predictions > threshold).float()
    
    # Flatten batch and time dimensions
    pred_flat = pred_binary.view(-1, pred_binary.shape[-1])
    target_flat = targets.view(-1, targets.shape[-1])
    
    # Calculate true positives, false positives, false negatives
    tp = (pred_flat * target_flat).sum().item()
    fp = (pred_flat * (1 - target_flat)).sum().item()
    fn = ((1 - pred_flat) * target_flat).sum().item()
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def calculate_frame_accuracy(predictions: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Calculate frame-level accuracy (exact match)
    
    Args:
        predictions: Predicted probabilities (B, T, C) with sigmoid applied
        targets: Ground truth binary labels (B, T, C)
        threshold: Threshold for converting probabilities to binary predictions
        
    Returns:
        Frame-level accuracy
    """
    # Convert probabilities to binary predictions
    pred_binary = (predictions > threshold).float()
    
    # Check if predictions exactly match targets for each frame
    exact_matches = torch.all(pred_binary == targets, dim=-1).float()
    
    # Calculate accuracy across all frames
    accuracy = exact_matches.mean().item()
    
    return accuracy


class MultiLabelMetrics:
    """
    Class to track multiple metrics during training
    """
    
    def __init__(self, num_classes: int, threshold: float = 0.5):
        self.num_classes = num_classes
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """Update with new batch of predictions and targets"""
        self.predictions.append(predictions.detach().cpu())
        self.targets.append(targets.detach().cpu())
    
    def compute(self) -> dict:
        """Compute all metrics"""
        if not self.predictions:
            return {}
        
        # Concatenate all predictions and targets
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        
        # Calculate metrics
        mAP = calculate_map(all_predictions, all_targets, self.threshold)
        per_class_ap = calculate_per_class_ap(all_predictions, all_targets)
        precision, recall, f1 = calculate_precision_recall_f1(all_predictions, all_targets, self.threshold)
        frame_acc = calculate_frame_accuracy(all_predictions, all_targets, self.threshold)
        
        metrics = {
            'mAP': mAP,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'frame_accuracy': frame_acc,
            'per_class_ap': per_class_ap
        }
        
        return metrics
