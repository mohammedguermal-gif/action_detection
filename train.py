"""
Training script for Action Detection Model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from typing import Dict, Any
import argparse
import os
import json
from datetime import datetime

from SpatioTemporal_model import SpatioTemporalModel
from improved_data_loader import ImprovedActionDetectionLoader
from config import Config
from metrics import MultiLabelMetrics, calculate_map
from checkpoint_utils import create_checkpoint_manager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ActionDetectionTrainer:
    """Trainer class for action detection model"""
    
    def __init__(self, config: Config, resume_from: str = None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize checkpoint manager
        self.checkpoint_manager = create_checkpoint_manager()
        self.model_name = 'action_detection'
        
        # Initialize model
        self.model = self._create_model()
        self.optimizer = self._create_optimizer()
        self.criterion = self._create_criterion()
        
        # Initialize data loaders
        self.train_loader = self._create_data_loader(train=True)
        self.val_loader = self._create_data_loader(train=False)
        
        # Resume from checkpoint if specified
        self.start_epoch = 0
        self.best_val_map = 0.0
        if resume_from:
            self._resume_from_checkpoint(resume_from)
        
        # Initialize metrics tracker
        self.train_metrics = MultiLabelMetrics(self.config.NUM_CLASSES)
        self.val_metrics = MultiLabelMetrics(self.config.NUM_CLASSES)
        
    def _create_model(self) -> SpatioTemporalModel:
        """Create the spatio-temporal action detection model"""
        model_config = self.config.get_model_config()
        model = SpatioTemporalModel(**model_config)
        model = model.to(self.device)
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer"""
        return optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
    
    def _create_criterion(self) -> nn.Module:
        """Create loss function for multi-label classification"""
        return nn.BCEWithLogitsLoss()
    
    def _create_data_loader(self, train: bool = True) -> DataLoader:
        """Create data loader"""
        # Use different label directories for train and val
        label_dir = self.config.TRAIN_LABEL_DIR if train else self.config.VAL_LABEL_DIR
        
        dataset = ImprovedActionDetectionLoader(
            label_dir=label_dir,
            work_memory_length=self.config.WORK_MEMORY_LENGTH,
            long_memory_length=self.config.LONG_MEMORY_LENGTH,
            cache_dir=f"/tmp/video_cache_{'train' if train else 'val'}",
            training=train
        )
        
        return DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=train,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True,
            drop_last=True
        )
    
    def _resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint"""
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        
        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        if checkpoint is None:
            logger.error("Failed to load checkpoint, starting from scratch")
            return
        
        # Load model state
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Loaded model state")
        
        # Load optimizer state
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("Loaded optimizer state")
        
        # Load training state
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        self.best_val_map = checkpoint.get('best_val_map', 0.0)
        
        logger.info(f"Resuming from epoch {self.start_epoch}, best val mAP: {self.best_val_map:.4f}")
    
    def _save_checkpoint(self, epoch: int, val_map: float, is_best: bool = False):
        """Save checkpoint to S3 and locally"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_map': self.best_val_map,
            'config': self.config.__dict__
        }
        
        s3_path = self.checkpoint_manager.save_checkpoint(
            checkpoint, self.model_name, epoch, is_best
        )
        
        if is_best:
            self.best_val_map = val_map
            logger.info(f"New best model saved: {s3_path}")
        else:
            logger.info(f"Checkpoint saved: {s3_path}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (visual_inputs, targets) in enumerate(self.train_loader):
            visual_inputs = visual_inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            try:
                # Get raw logits from model (before sigmoid)
                outputs = self.model(visual_inputs)
                
                # Calculate loss using BCEWithLogitsLoss (applies sigmoid internally)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                
                # Apply sigmoid for metrics calculation
                outputs_sigmoid = torch.sigmoid(outputs)
                
                # Update metrics
                self.train_metrics.update(outputs_sigmoid, targets)
                
                total_loss += loss.item()
                num_batches += 1
                
                if batch_idx % 10 == 0:
                    # Calculate current batch metrics
                    batch_outputs_sigmoid = torch.sigmoid(outputs)
                    batch_metrics = MultiLabelMetrics(self.config.NUM_CLASSES)
                    batch_metrics.update(batch_outputs_sigmoid, targets)
                    batch_metrics_dict = batch_metrics.compute()
                    
                    logger.info(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}, '
                              f'Batch mAP: {batch_metrics_dict.get("mAP", 0):.4f}, '
                              f'Batch Acc: {batch_metrics_dict.get("frame_accuracy", 0):.4f}')
                    
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.train_metrics.compute()
        metrics['train_loss'] = avg_loss
        
        return metrics
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        
        # Aggregate BN stats for X3D before validation
        if hasattr(self.model, 'spatial_model') and hasattr(self.model.spatial_model, 'aggregate_sub_bn_stats'):
            _ = self.model.spatial_model.aggregate_sub_bn_stats()
        
        self.val_metrics.reset()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_idx, (visual_inputs, targets) in enumerate(self.val_loader):
                visual_inputs = visual_inputs.to(self.device)
                targets = targets.to(self.device)
                
                try:
                    # Get raw logits from model (before sigmoid)
                    outputs = self.model(visual_inputs)
                    
                    # Calculate loss using BCEWithLogitsLoss
                    loss = self.criterion(outputs, targets)
                    
                    # Apply sigmoid for metrics calculation
                    outputs_sigmoid = torch.sigmoid(outputs)
                    
                    # Update metrics
                    self.val_metrics.update(outputs_sigmoid, targets)
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                except Exception as e:
                    logger.error(f"Error in validation batch {batch_idx}: {e}")
                    continue
        
        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.val_metrics.compute()
        metrics['val_loss'] = avg_loss
        
        return metrics
    
    def train(self, num_epochs: int) -> None:
        """Train the model"""
        logger.info(f"Starting training for {num_epochs} epochs from epoch {self.start_epoch}")
        
        train_losses = []
        val_losses = []
        train_maps = []
        val_maps = []
        
        for epoch in range(self.start_epoch, num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            train_losses.append(train_metrics['train_loss'])
            
            # Validate
            val_metrics = self.validate_epoch(epoch)
            val_losses.append(val_metrics['val_loss'])
            train_maps.append(train_metrics.get('mAP', 0))
            val_maps.append(val_metrics.get('mAP', 0))
            
            logger.info(f"Epoch {epoch+1} - Train Loss: {train_metrics['train_loss']:.4f}, "
                       f"Val Loss: {val_metrics['val_loss']:.4f}, "
                       f"Train mAP: {train_metrics.get('mAP', 0):.4f}, "
                       f"Val mAP: {val_metrics.get('mAP', 0):.4f}, "
                       f"Val Accuracy: {val_metrics.get('frame_accuracy', 0):.4f}")
            
            # Save checkpoint
            val_map = val_metrics.get('mAP', 0)
            is_best = val_map > self.best_val_map
            self._save_checkpoint(epoch, val_map, is_best)
        
        logger.info("Training completed!")
        
        # Save training history
        self.save_training_history(train_losses, val_losses, train_maps, val_maps)
    
    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False) -> None:
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config.__dict__
        }
        
        filename = f"checkpoint_epoch_{epoch}.pt"
        if is_best:
            filename = "best_model.pt"
        
        torch.save(checkpoint, filename)
        logger.info(f"Checkpoint saved: {filename}")
    
    def save_training_history(self, train_losses: list, val_losses: list, 
                            train_maps: list, val_maps: list) -> None:
        """Save training history"""
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_maps': train_maps,
            'val_maps': val_maps,
            'config': self.config.__dict__
        }
        
        with open('training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info("Training history saved to training_history.json")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Action Detection Model')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--resume_from', type=str, default=None, help='Resume from S3 checkpoint')
    parser.add_argument('--data_path', type=str, default=None, help='Path to data')
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    Config.BATCH_SIZE = args.batch_size
    Config.LEARNING_RATE = args.lr
    Config.EPOCHS = args.epochs
    if args.data_path:
        Config.DATA_PATH = args.data_path
    
    # Create trainer with resume functionality
    trainer = ActionDetectionTrainer(Config, resume_from=args.resume_from)
    
    # Start training
    trainer.train(args.epochs)

if __name__ == "__main__":
    main()
