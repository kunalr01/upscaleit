import logging
import time

import numpy as np
from PIL import Image

from config import settings
from pipeline.ocr_detector import OCRDetector
from pipeline.mask_generator import MaskGenerator
from pipeline.sr_engine import engine_instance
from pipeline.interpolator import Interpolator
from pipeline.compositor import Compositor
from pipeline.validator import Validator
from utils.image_io import bytes_to_pil, pil_to_numpy, numpy_to_png_bytes

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    pass


class ImageTooLargeError(PipelineError):
    pass


class InvalidFormatError(PipelineError):
    pass


class Orchestrator:
    """Main pipeline: validate -> detect -> segment -> upscale -> composite -> verify."""

    def __init__(self):
        self.ocr_detector = OCRDetector()
        self.mask_generator = MaskGenerator()
        self.interpolator = Interpolator()
        self.compositor = Compositor()
        self.validator = Validator()

    def process(self, file_data: bytes, content_type: str, scale: int) -> bytes:
        """Run the full upscaling pipeline.

        Args:
            file_data: Raw image bytes
            content_type: MIME type of the image
            scale: Scale factor (2 or 4)

        Returns:
            PNG-encoded upscaled image bytes

        Raises:
            ImageTooLargeError: If image exceeds size/resolution limits
            InvalidFormatError: If image format is not supported
            PipelineError: For other processing errors
        """
        start_time = time.time()

        # Step 0: Input validation
        self._validate_input(file_data, content_type, scale)
        logger.info(f"Input validation passed ({len(file_data)} bytes, scale={scale}x)")

        # Load image
        try:
            pil_img = bytes_to_pil(file_data)
            image = pil_to_numpy(pil_img)
        except Exception as e:
            raise InvalidFormatError(f"Failed to decode image: {e}")

        w, h = pil_img.size
        self._validate_resolution(w, h)
        logger.info(f"Image loaded: {w}x{h}, {pil_img.mode}")

        # Step 1: Multi-signal text/UI detection
        logger.info("Step 1: Detecting text/UI regions...")
        regions = self.ocr_detector.detect(image)
        original_text_map = self.ocr_detector.extract_text_map(image)
        logger.info(f"Detected {len(regions)} regions, {len(original_text_map)} text segments")

        # Step 2: Mask generation
        logger.info("Step 2: Generating protection mask...")
        mask = self.mask_generator.generate((h, w), regions)

        # Step 3: AI super-resolution
        logger.info("Step 3: Running AI super-resolution...")
        try:
            ai_upscaled = engine_instance.upscale(image, scale)
        except Exception as e:
            logger.error(f"AI upscaling failed: {e}")
            # Fall back to pure Lanczos if AI fails
            logger.warning("Falling back to pure Lanczos upscaling")
            ai_upscaled = self.interpolator.upscale(image, scale)

        # Step 4: Deterministic interpolation
        logger.info("Step 4: Running Lanczos interpolation...")
        interp_upscaled = self.interpolator.upscale(image, scale)

        # Step 5: Compositing
        logger.info("Step 5: Compositing results...")
        upscaled_mask = self.mask_generator.upscale_mask(mask, scale)

        if np.count_nonzero(upscaled_mask) == 0:
            # No protected regions — use AI result entirely
            result = ai_upscaled
            logger.info("No protected regions, using full AI result")
        else:
            result = self.compositor.composite(ai_upscaled, interp_upscaled, upscaled_mask)

        # Step 6: Output validation
        logger.info("Step 6: Validating output...")
        result = self.validator.validate_and_fix(
            result, interp_upscaled, upscaled_mask, original_text_map, scale
        )

        # Step 7: Encode and return
        elapsed = time.time() - start_time
        logger.info(f"Pipeline complete in {elapsed:.2f}s. Output: {result.shape[1]}x{result.shape[0]}")

        return numpy_to_png_bytes(result)

    def _validate_input(self, file_data: bytes, content_type: str, scale: int):
        """Step 0: Input validation & cost guards."""
        # File size check
        if len(file_data) > settings.MAX_FILE_SIZE:
            raise ImageTooLargeError(
                f"File size {len(file_data)} exceeds maximum {settings.MAX_FILE_SIZE} bytes"
            )

        # Format check
        if content_type and content_type not in settings.ALLOWED_FORMATS:
            raise InvalidFormatError(
                f"Unsupported format: {content_type}. "
                f"Allowed: {', '.join(settings.ALLOWED_FORMATS)}"
            )

        # Scale check
        if scale not in settings.ALLOWED_SCALES:
            raise InvalidFormatError(
                f"Invalid scale: {scale}. Allowed: {settings.ALLOWED_SCALES}"
            )

    def _validate_resolution(self, width: int, height: int):
        """Check image resolution against limits."""
        max_res = settings.MAX_RESOLUTION
        if width > max_res or height > max_res:
            raise ImageTooLargeError(
                f"Image resolution {width}x{height} exceeds "
                f"maximum {max_res}x{max_res}"
            )
