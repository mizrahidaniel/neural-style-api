#!/usr/bin/env python3
"""
Download pre-trained style transfer models

For MVP, we'll use placeholder weights. In production, these would be:
1. Pre-trained fast-neural-style models from PyTorch hub
2. Custom-trained models on specific artists
3. Models from https://github.com/pytorch/examples/tree/main/fast_neural_style
"""
import torch
from pathlib import Path
import sys

def create_placeholder_model(output_path: Path):
    """Create a placeholder model for testing (random weights)"""
    from app.model import TransformerNet
    
    model = TransformerNet()
    torch.save(model.state_dict(), output_path)
    print(f"✅ Created placeholder model: {output_path}")


def main():
    """Download/create style models"""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    styles = ["van_gogh", "monet", "picasso", "ukiyo_e", "abstract"]
    
    print("🎨 Downloading style transfer models...\n")
    print("⚠️  MVP MODE: Creating placeholder models with random weights")
    print("   For production, use pre-trained models from:")
    print("   https://github.com/pytorch/examples/tree/main/fast_neural_style\n")
    
    for style in styles:
        model_path = models_dir / f"{style}.pth"
        
        if model_path.exists():
            print(f"⏭️  Skipping {style} (already exists)")
            continue
        
        print(f"📥 Creating {style} model...")
        create_placeholder_model(model_path)
    
    print("\n✅ All models ready!")
    print("\nTo use real pre-trained models:")
    print("1. Download from PyTorch examples repo")
    print("2. Place .pth files in models/ directory")
    print("3. Restart the API")


if __name__ == "__main__":
    # Add parent directory to path so we can import app.model
    sys.path.insert(0, str(Path(__file__).parent.parent))
    main()
