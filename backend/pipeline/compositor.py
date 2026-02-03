import logging

import cv2
import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class Compositor:
    """Composites AI-upscaled and Lanczos-upscaled images using the protection mask.

    Hard overwrite in protected regions, soft blend only at boundaries.
    """

    def composite(
        self,
        ai_upscaled: np.ndarray,
        interp_upscaled: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Composite AI and interpolated results using the protection mask.

        Args:
            ai_upscaled: AI super-resolution result (H, W, C)
            interp_upscaled: Lanczos interpolation result (H, W, C)
            mask: Upscaled protection mask (H, W), values 0-255

        Returns:
            Composited result image
        """
        assert ai_upscaled.shape == interp_upscaled.shape, (
            f"Shape mismatch: AI={ai_upscaled.shape}, Interp={interp_upscaled.shape}"
        )
        assert mask.shape[:2] == ai_upscaled.shape[:2], (
            f"Mask shape {mask.shape[:2]} != image shape {ai_upscaled.shape[:2]}"
        )

        # Create hard mask: fully protected (255) vs fully unprotected (0)
        # with a narrow feathered boundary
        hard_mask = self._create_hard_mask_with_feather(mask)

        # Normalize mask to 0.0-1.0 for blending
        blend_mask = hard_mask.astype(np.float32) / 255.0

        # Expand mask to 3 channels
        if len(blend_mask.shape) == 2:
            blend_mask = blend_mask[:, :, np.newaxis]

        # Composite: protected regions get Lanczos, non-protected get AI
        result = (
            blend_mask * interp_upscaled.astype(np.float32)
            + (1.0 - blend_mask) * ai_upscaled.astype(np.float32)
        )

        result = np.clip(result, 0, 255).astype(np.uint8)

        protected_pct = np.mean(blend_mask) * 100
        logger.info(f"Composited image: {protected_pct:.1f}% protected (Lanczos)")
        return result

    def _create_hard_mask_with_feather(self, mask: np.ndarray) -> np.ndarray:
        """Create a mask with hard interior and feathered boundary.

        Inside protected regions: fully 255 (hard overwrite with Lanczos)
        Outside protected regions: fully 0 (AI result)
        Boundary: narrow feathered transition (3-5px)
        """
        feather_px = settings.FEATHER_PIXELS

        # Threshold to get binary protected regions
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # Erode to get the hard interior
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (feather_px * 2 + 1, feather_px * 2 + 1)
        )
        interior = cv2.erode(binary, erode_kernel, iterations=1)

        # Create feathered boundary by blurring the binary mask
        blur_size = feather_px * 2 + 1
        feathered = cv2.GaussianBlur(binary, (blur_size, blur_size), 0)

        # Combine: hard interior + feathered boundary
        result = np.maximum(interior, feathered)

        return result
