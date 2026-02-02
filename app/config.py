"""Configuration management"""
from pydantic_settings import BaseSettings
from typing import Dict


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    app_name: str = "Neural Style Transfer API"
    version: str = "0.1.0"
    debug: bool = False
    
    # Model Settings
    device: str = "cpu"  # "cuda" for GPU
    max_image_size: int = 2048  # Max dimension in pixels
    supported_formats: list = ["image/jpeg", "image/png", "image/webp"]
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    
    # Storage Settings (Cloudflare R2 / S3 compatible)
    r2_endpoint: str = ""
    r2_access_key: str = ""
    r2_secret_key: str = ""
    r2_bucket: str = "style-results"
    cdn_base_url: str = ""
    
    # Rate Limiting
    rate_limit_per_minute: int = 10
    
    # Available Styles
    styles: Dict[str, str] = {
        "van_gogh": "models/van_gogh.pth",
        "monet": "models/monet.pth",
        "picasso": "models/picasso.pth",
        "ukiyo_e": "models/ukiyo_e.pth",
        "abstract": "models/abstract.pth",
    }
    
    class Config:
        env_file = ".env"


settings = Settings()
