import logging
from abc import ABC, abstractmethod

import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class SREngine(ABC):
    """Abstract base class for super-resolution engines."""

    @abstractmethod
    def upscale(self, image: np.ndarray, scale: int) -> np.ndarray:
        """Upscale an image by the given scale factor.

        Args:
            image: Input image as numpy array (H, W, C) in RGB format
            scale: Scale factor (2 or 4)

        Returns:
            Upscaled image as numpy array
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        ...

    @abstractmethod
    def is_loaded(self) -> bool:
        ...


class RealESRGANEngine(SREngine):
    """Real-ESRGAN super-resolution engine."""

    def __init__(self):
        self._model = None
        self._device = settings.get_device()
        self._loaded = False

    def _load_model(self, scale: int):
        """Lazy-load the Real-ESRGAN model."""
        if self._model is not None and self._loaded:
            return

        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer

            # Choose model based on scale
            if scale == 2:
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                model_name = "RealESRGAN_x4plus"
                netscale = 4
            else:
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                model_name = "RealESRGAN_x4plus"
                netscale = 4

            model_path = settings.MODEL_PATH
            if model_path is None:
                # Let realesrgan download the model automatically
                from realesrgan.utils import RealESRGANer as _  # noqa: F401

            half = self._device != "cpu"

            self._upsampler = RealESRGANer(
                scale=netscale,
                model_path=model_path,
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=half,
                device=self._device,
            )
            self._loaded = True
            logger.info(f"Real-ESRGAN model loaded: {model_name} on {self._device}")

        except Exception as e:
            logger.error(f"Failed to load Real-ESRGAN: {e}")
            self._loaded = False
            raise

    def upscale(self, image: np.ndarray, scale: int) -> np.ndarray:
        """Upscale using Real-ESRGAN.

        The model always upscales 4x, so for 2x we downscale the result.
        """
        import cv2

        self._load_model(scale)

        # Real-ESRGAN expects BGR input
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        output, _ = self._upsampler.enhance(bgr, outscale=scale)

        # Convert back to RGB
        result = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        logger.info(
            f"Real-ESRGAN upscaled from {image.shape[:2]} to {result.shape[:2]} ({scale}x)"
        )
        return result

    def get_name(self) -> str:
        return "RealESRGAN_x4plus"

    def is_loaded(self) -> bool:
        return self._loaded


# Global engine instance (lazy-loaded)
engine_instance = RealESRGANEngine()
