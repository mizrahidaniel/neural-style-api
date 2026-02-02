"""
Fast Neural Style Transfer Model
Based on "Perceptual Losses for Real-Time Style Transfer and Super-Resolution" (Johnson et al.)
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class TransformerNet(nn.Module):
    """Style transfer transformer network"""
    
    def __init__(self):
        super(TransformerNet, self).__init__()
        
        # Initial convolution layers
        self.conv1 = ConvLayer(3, 32, kernel_size=9, stride=1)
        self.in1 = nn.InstanceNorm2d(32, affine=True)
        self.conv2 = ConvLayer(32, 64, kernel_size=3, stride=2)
        self.in2 = nn.InstanceNorm2d(64, affine=True)
        self.conv3 = ConvLayer(64, 128, kernel_size=3, stride=2)
        self.in3 = nn.InstanceNorm2d(128, affine=True)
        
        # Residual layers
        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)
        self.res3 = ResidualBlock(128)
        self.res4 = ResidualBlock(128)
        self.res5 = ResidualBlock(128)
        
        # Upsampling layers
        self.deconv1 = UpsampleConvLayer(128, 64, kernel_size=3, stride=1, upsample=2)
        self.in4 = nn.InstanceNorm2d(64, affine=True)
        self.deconv2 = UpsampleConvLayer(64, 32, kernel_size=3, stride=1, upsample=2)
        self.in5 = nn.InstanceNorm2d(32, affine=True)
        self.deconv3 = ConvLayer(32, 3, kernel_size=9, stride=1)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        y = self.relu(self.in1(self.conv1(x)))
        y = self.relu(self.in2(self.conv2(y)))
        y = self.relu(self.in3(self.conv3(y)))
        y = self.res1(y)
        y = self.res2(y)
        y = self.res3(y)
        y = self.res4(y)
        y = self.res5(y)
        y = self.relu(self.in4(self.deconv1(y)))
        y = self.relu(self.in5(self.deconv2(y)))
        y = self.deconv3(y)
        return y


class ConvLayer(nn.Module):
    """Reflection padded convolution layer"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(ConvLayer, self).__init__()
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


class ResidualBlock(nn.Module):
    """Residual block with two convolution layers"""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in2 = nn.InstanceNorm2d(channels, affine=True)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = out + residual
        return out


class UpsampleConvLayer(nn.Module):
    """Upsamples input and applies a convolution layer"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super(UpsampleConvLayer, self).__init__()
        self.upsample = upsample
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        x_in = x
        if self.upsample:
            x_in = torch.nn.functional.interpolate(x_in, mode='nearest', scale_factor=self.upsample)
        out = self.reflection_pad(x_in)
        out = self.conv2d(out)
        return out


class StyleTransfer:
    """High-level style transfer interface"""
    
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.models = {}
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.mul(255))
        ])
        
    def load_model(self, style_name: str, model_path: str):
        """Load a pre-trained style model"""
        model = TransformerNet()
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=self.device)
        
        # Remove 'module.' prefix if present (from DataParallel training)
        for k in list(state_dict.keys()):
            if k.startswith('module.'):
                state_dict[k[7:]] = state_dict[k]
                del state_dict[k]
        
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        
        self.models[style_name] = model
        return model
    
    def stylize(self, image: Image.Image, style: str, max_size: int = 1024) -> Image.Image:
        """Apply style transfer to an image"""
        if style not in self.models:
            raise ValueError(f"Style '{style}' not loaded. Available: {list(self.models.keys())}")
        
        # Resize if too large (preserve aspect ratio)
        orig_size = image.size
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.LANCZOS)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Preprocess
        img_tensor = self.transform(image)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        # Apply style transfer
        with torch.no_grad():
            output = self.models[style](img_tensor)
        
        # Postprocess
        output = output.squeeze(0).cpu().clamp(0, 255).numpy()
        output = output.transpose(1, 2, 0).astype('uint8')
        result = Image.fromarray(output)
        
        # Restore original size if resized
        if image.size != orig_size:
            result = result.resize(orig_size, Image.LANCZOS)
        
        return result
