import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Interpolator:
    """Lanczos upscaling for deterministic, clean text/UI interpolation."""

    def upscale(self, image: np.ndarray, scale: int) -> np.ndarray:
        """Upscale entire image using Lanczos interpolation.

        Args:
            image: Input image as numpy array (H, W, C)
            scale: Scale factor (2 or 4)

        Returns:
            Upscaled image as numpy array
        """
        h, w = image.shape[:2]
        new_w, new_h = w * scale, h * scale

        result = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        logger.info(f"Lanczos upscaled from {w}x{h} to {new_w}x{new_h}")
        return result
