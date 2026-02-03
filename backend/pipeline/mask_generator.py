from __future__ import annotations

import logging

import cv2
import numpy as np

from config import settings
from pipeline.ocr_detector import DetectedRegion

logger = logging.getLogger(__name__)


class MaskGenerator:
    """Creates binary mask from detected regions with aggressive dilation."""

    def generate(self, image_shape: tuple[int, int], regions: list[DetectedRegion]) -> np.ndarray:
        """Generate a binary mask from detected regions.

        Args:
            image_shape: (height, width) of the input image
            regions: list of detected protected regions

        Returns:
            Binary mask (0-255): white (255) = protected, black (0) = non-protected.
            Edges are Gaussian-blurred for smooth blending.
        """
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Fill all detected protected regions
        for region in regions:
            x1 = max(0, region.x)
            y1 = max(0, region.y)
            x2 = min(w, region.x + region.w)
            y2 = min(h, region.y + region.h)
            mask[y1:y2, x1:x2] = 255

        if np.count_nonzero(mask) == 0:
            logger.info("No protected regions detected, returning empty mask")
            return mask

        # Aggressive dilation to over-protect
        dilation_px = settings.DILATION_PIXELS
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilation_px * 2 + 1, dilation_px * 2 + 1)
        )
        mask = cv2.dilate(mask, kernel, iterations=1)

        # Gaussian blur at edges for smooth blending
        blur_size = settings.BLUR_KERNEL_SIZE
        if blur_size % 2 == 0:
            blur_size += 1
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

        logger.info(
            f"Generated mask: {np.count_nonzero(mask > 0)} protected pixels "
            f"({np.count_nonzero(mask > 0) / (h * w) * 100:.1f}% of image)"
        )

        return mask

    def upscale_mask(self, mask: np.ndarray, scale: int) -> np.ndarray:
        """Upscale mask to match output dimensions using nearest-neighbor."""
        h, w = mask.shape[:2]
        return cv2.resize(
            mask, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST
        )
