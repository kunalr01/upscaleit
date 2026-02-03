from __future__ import annotations

import os
from typing import Optional

import torch


class Settings:
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10 MB
    MAX_RESOLUTION: int = 4096  # 4096x4096 px
    DEFAULT_SCALE: int = 2
    ALLOWED_SCALES: list = [2, 4]
    ALLOWED_FORMATS: set = {"image/png", "image/jpeg", "image/webp"}
    ALLOWED_EXTENSIONS: set = {".png", ".jpg", ".jpeg", ".webp"}

    # Model settings
    MODEL_NAME: str = os.getenv("UPSCALE_MODEL", "RealESRGAN_x4plus")
    MODEL_PATH: Optional[str] = os.getenv("UPSCALE_MODEL_PATH", None)
    DEVICE: str = os.getenv("UPSCALE_DEVICE", "auto")

    # OCR settings
    TESSERACT_CMD: Optional[str] = os.getenv("TESSERACT_CMD", None)
    OCR_CONFIDENCE_THRESHOLD: int = 20  # Include anything above 20%

    # Mask settings
    DILATION_PIXELS: int = 18  # 15-20px aggressive dilation
    BLUR_KERNEL_SIZE: int = 11  # Gaussian blur for mask edge smoothing

    # Compositor settings
    FEATHER_PIXELS: int = 4  # 3-5px feathered boundary blend

    # Validator settings
    VALIDATION_SIMILARITY_THRESHOLD: float = 0.90  # 90% character-level similarity

    @staticmethod
    def get_device() -> str:
        device = os.getenv("UPSCALE_DEVICE", "auto")
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device


settings = Settings()
