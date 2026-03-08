#!/usr/bin/env python3
"""
Cleanup script for Action Detection folder
Removes non-essential files and keeps only what's needed for training and evaluation
"""

import os
import shutil
from pathlib import Path

def cleanup_action_detection():
    """Clean up the action_detection folder"""
    
    # Files to remove (non-essential)
    files_to_remove = [
        'online_action_detection.py',
        'online_detection_example.py',
        'cleanup_analysis_detection.md',  # This analysis file
        'cleanup_detection_files.py'      # This cleanup script
    ]
    
    base_path = Path('/home/ec2-user/action_detection')
    
    print("🧹 Cleaning up Action Detection folder...")
    print("=" * 50)
    
    # Remove files
    removed_files = []
    for file_name in files_to_remove:
        file_path = base_path / file_name
        if file_path.exists():
            file_path.unlink()
            removed_files.append(file_name)
            print(f"✅ Removed: {file_name}")
        else:
            print(f"⚠️  Not found: {file_name}")
    
    print("\n" + "=" * 50)
    print("📊 CLEANUP SUMMARY")
    print("=" * 50)
    print(f"Files removed: {len(removed_files)}")
    
    # List remaining files
    remaining_files = []
    remaining_dirs = []
    
    for item in base_path.iterdir():
        if item.is_file():
            remaining_files.append(item.name)
        elif item.is_dir():
            remaining_dirs.append(item.name)
    
    print(f"\n📁 Remaining files ({len(remaining_files)}):")
    for file_name in sorted(remaining_files):
        print(f"  ✅ {file_name}")
    
    print(f"\n📁 Remaining directories ({len(remaining_dirs)}):")
    for dir_name in sorted(remaining_dirs):
        print(f"  ✅ {dir_name}/")
    
    print("\n🎯 Essential files kept:")
    essential_files = [
        'README.md',
        'config.py', 
        'train.py',
        'evaluate.py',
        'SpatioTemporal_model.py',
        'checkpoint_utils.py',
        'improved_data_loader.py',
        'action_detection_loader.py',
        'metrics.py',
        'transforms.py',
        'x3d_model.py',
        'normalized_linear.py'
    ]
    
    for file_name in essential_files:
        if file_name in remaining_files:
            print(f"  ✅ {file_name}")
        else:
            print(f"  ❌ {file_name} (MISSING!)")
    
    essential_dirs = [
        'transformer',
        'pretrained_models',
        'action_classification'
    ]
    
    for dir_name in essential_dirs:
        if dir_name in remaining_dirs:
            print(f"  ✅ {dir_name}/")
        else:
            print(f"  ❌ {dir_name}/ (MISSING!)")
    
    print("\n✨ Cleanup completed! The folder now contains only essential files for training and evaluation.")

if __name__ == "__main__":
    cleanup_action_detection()
