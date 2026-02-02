"""FastAPI application for neural style transfer"""
import io
import time
import uuid
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from .config import settings
from .model import StyleTransfer

# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="Transform photos into art with neural style transfer"
)

# Initialize style transfer model
style_transfer = StyleTransfer(device=settings.device)

# Create directories
Path("uploads").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


@app.on_event("startup")
async def startup_event():
    """Load pre-trained models on startup"""
    print(f"🎨 Starting {settings.app_name} v{settings.version}")
    print(f"📱 Device: {settings.device}")
    
    # Load available style models
    loaded = []
    for style_name, model_path in settings.styles.items():
        model_file = Path(model_path)
        if model_file.exists():
            try:
                style_transfer.load_model(style_name, str(model_file))
                loaded.append(style_name)
                print(f"✅ Loaded style: {style_name}")
            except Exception as e:
                print(f"❌ Failed to load {style_name}: {e}")
        else:
            print(f"⚠️  Model file not found: {model_path}")
    
    if not loaded:
        print("⚠️  No style models loaded! Download models first.")
        print("   Run: python scripts/download_models.py")
    else:
        print(f"🚀 Ready! Loaded {len(loaded)} styles: {', '.join(loaded)}")


@app.get("/")
async def root():
    """API info endpoint"""
    return {
        "name": settings.app_name,
        "version": settings.version,
        "styles": list(style_transfer.models.keys()),
        "docs": "/docs",
    }


@app.get("/v1/styles")
async def list_styles() -> Dict[str, list]:
    """List available style models"""
    return {
        "styles": [
            {
                "id": name,
                "name": name.replace("_", " ").title(),
                "available": name in style_transfer.models
            }
            for name in settings.styles.keys()
        ]
    }


@app.post("/v1/style-transfer")
async def transform_image(
    image: UploadFile = File(..., description="Image file to transform"),
    style: str = Form(..., description="Style to apply (van_gogh, monet, etc.)"),
    max_size: int = Form(1024, description="Maximum dimension in pixels"),
):
    """
    Apply neural style transfer to an uploaded image
    
    **Parameters:**
    - **image**: Image file (JPEG, PNG, WebP)
    - **style**: Style name (van_gogh, monet, picasso, ukiyo_e, abstract)
    - **max_size**: Max dimension in pixels (default: 1024, max: 2048)
    
    **Returns:**
    - Styled image as JPEG
    """
    start_time = time.time()
    
    # Validate file type
    if image.content_type not in settings.supported_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Allowed: {settings.supported_formats}"
        )
    
    # Validate style
    if style not in style_transfer.models:
        raise HTTPException(
            status_code=400,
            detail=f"Style '{style}' not available. Choose from: {list(style_transfer.models.keys())}"
        )
    
    # Validate max_size
    if max_size > settings.max_image_size:
        raise HTTPException(
            status_code=400,
            detail=f"max_size cannot exceed {settings.max_image_size}"
        )
    
    try:
        # Read and validate image
        image_data = await image.read()
        if len(image_data) > settings.max_file_size:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {settings.max_file_size / 1024 / 1024}MB"
            )
        
        # Open image
        input_image = Image.open(io.BytesIO(image_data))
        
        # Apply style transfer
        output_image = style_transfer.stylize(input_image, style, max_size=max_size)
        
        # Convert to bytes
        output_buffer = io.BytesIO()
        output_image.save(output_buffer, format='JPEG', quality=90)
        output_buffer.seek(0)
        
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        # Return image with headers
        return StreamingResponse(
            output_buffer,
            media_type="image/jpeg",
            headers={
                "X-Processing-Time-Ms": str(processing_time_ms),
                "X-Style": style,
                "Content-Disposition": f'inline; filename="styled_{style}_{uuid.uuid4().hex[:8]}.jpg"'
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(style_transfer.models),
        "device": settings.device,
    }
