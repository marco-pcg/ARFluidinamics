"""
Model Download Script

Downloads required model files for AR Fluid Simulation.
Run this script after cloning the repository or when setting up Docker.

Usage:
    python scripts/download_models.py
"""

import os
import sys
import urllib.request
from pathlib import Path

# Model URLs and destinations
MODELS = {
    "hand_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "size_mb": 7.5,
        "description": "MediaPipe Hand Landmarker model for hand detection and tracking"
    }
}

def get_project_root() -> Path:
    """Get the project root directory."""
    # Script is in scripts/, so parent is project root
    return Path(__file__).parent.parent


def download_file(url: str, destination: Path, description: str = "") -> bool:
    """
    Download a file from URL to destination with progress indicator.
    
    Args:
        url: URL to download from
        destination: Path to save the file
        description: Human-readable description of the file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Downloading: {description or destination.name}")
        print(f"   URL: {url}")
        print(f"   Destination: {destination}")
        
        # Create parent directory if needed
        destination.parent.mkdir(parents=True, exist_ok=True)
        
        # Download with progress
        def reporthook(block_num, block_size, total_size):
            if total_size > 0:
                downloaded = block_num * block_size
                percent = min(100, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                sys.stdout.write(f"\r   Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)")
                sys.stdout.flush()
        
        urllib.request.urlretrieve(url, destination, reporthook)
        print("\n   Download complete!")
        return True
        
    except Exception as e:
        print(f"\n   Download failed: {e}")
        return False


def verify_model(path: Path, expected_size_mb: float) -> bool:
    """
    Verify that a model file exists and has reasonable size.
    
    Args:
        path: Path to the model file
        expected_size_mb: Expected file size in megabytes
        
    Returns:
        True if file exists and size is within 20% of expected
    """
    if not path.exists():
        return False
    
    actual_size_mb = path.stat().st_size / (1024 * 1024)
    tolerance = expected_size_mb * 0.2  # 20% tolerance
    
    return abs(actual_size_mb - expected_size_mb) < tolerance


def main():
    """Main entry point for model download."""
    print("=" * 60)
    print("AR Fluid Simulation - Model Downloader")
    print("=" * 60)
    print()
    
    project_root = get_project_root()
    models_dir = project_root / "models"
    
    print(f"Models directory: {models_dir}")
    print()
    
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for filename, info in MODELS.items():
        destination = models_dir / filename
        
        # Check if already downloaded
        if verify_model(destination, info["size_mb"]):
            print(f"Skipping {filename} (already exists)")
            skip_count += 1
            continue
        
        # Download the model
        if download_file(info["url"], destination, info["description"]):
            if verify_model(destination, info["size_mb"]):
                success_count += 1
            else:
                print(f"   File size verification failed for {filename}")
                fail_count += 1
        else:
            fail_count += 1
        
        print()
    
    # Summary
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"   Downloaded: {success_count}")
    print(f"   Skipped:    {skip_count}")
    print(f"   Failed:     {fail_count}")
    print()
    
    if fail_count > 0:
        print("Some downloads failed. Please check your internet connection.")
        sys.exit(1)
    else:
        print("All models ready!")
        sys.exit(0)


if __name__ == "__main__":
    main()
