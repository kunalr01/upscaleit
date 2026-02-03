from __future__ import annotations

import logging

import cv2
import numpy as np
import pytesseract
from Levenshtein import ratio as levenshtein_ratio
from PIL import Image

from config import settings

logger = logging.getLogger(__name__)


class Validator:
    """Post-upscale OCR comparison to verify text integrity.

    Re-runs Tesseract on upscaled protected regions and compares against
    original OCR output using Levenshtein distance.
    """

    def validate_and_fix(
        self,
        result: np.ndarray,
        interp_upscaled: np.ndarray,
        mask: np.ndarray,
        original_text_map: dict[tuple[int, int, int, int], str],
        scale: int,
    ) -> np.ndarray:
        """Validate text integrity in the upscaled result.

        If text similarity drops below threshold in any protected region,
        replace that region with pure Lanczos interpolation.

        Args:
            result: The composited upscaled result
            interp_upscaled: The Lanczos-only upscaled image (fallback)
            mask: The upscaled protection mask
            original_text_map: bbox -> text mapping from original OCR
            scale: The scale factor used

        Returns:
            The validated (and possibly patched) result image
        """
        if not original_text_map:
            logger.info("No text regions to validate")
            return result

        # Quick check: verify Tesseract is available before iterating regions
        try:
            pytesseract.get_tesseract_version()
        except Exception as e:
            logger.warning(
                f"Tesseract OCR unavailable, skipping validation: {e}"
            )
            return result

        fixes_applied = 0
        total_regions = len(original_text_map)

        for bbox, original_text in original_text_map.items():
            x, y, w, h = bbox
            # Scale bbox to match upscaled coordinates
            sx, sy, sw, sh = x * scale, y * scale, w * scale, h * scale

            # Clamp to image bounds
            img_h, img_w = result.shape[:2]
            sx = max(0, min(sx, img_w - 1))
            sy = max(0, min(sy, img_h - 1))
            sw = min(sw, img_w - sx)
            sh = min(sh, img_h - sy)

            if sw <= 0 or sh <= 0:
                continue

            # Extract the region from the result
            region = result[sy : sy + sh, sx : sx + sw]
            if region.size == 0:
                continue

            # Run OCR on the upscaled region
            pil_region = Image.fromarray(region)
            try:
                upscaled_text = pytesseract.image_to_string(pil_region).strip()
            except Exception as e:
                logger.warning(f"OCR failed on region {bbox}: {e}")
                # On OCR failure, fall back to Lanczos for safety
                result[sy : sy + sh, sx : sx + sw] = interp_upscaled[
                    sy : sy + sh, sx : sx + sw
                ]
                fixes_applied += 1
                continue

            # Compare using Levenshtein similarity
            similarity = levenshtein_ratio(original_text, upscaled_text)

            if similarity < settings.VALIDATION_SIMILARITY_THRESHOLD:
                logger.warning(
                    f"Text degradation in region {bbox}: "
                    f"'{original_text}' -> '{upscaled_text}' "
                    f"(similarity: {similarity:.2%})"
                )
                # Replace with pure Lanczos interpolation
                result[sy : sy + sh, sx : sx + sw] = interp_upscaled[
                    sy : sy + sh, sx : sx + sw
                ]
                fixes_applied += 1
            else:
                logger.debug(
                    f"Region {bbox} OK: similarity={similarity:.2%}"
                )

        logger.info(
            f"Validation complete: {fixes_applied}/{total_regions} regions "
            f"fell back to Lanczos"
        )
        return result
