from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from PIL import Image

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class DetectedRegion:
    x: int
    y: int
    w: int
    h: int
    source: str  # "ocr", "edge_density", "uniform_region"
    confidence: float = 0.0
    text: str = ""


class OCRDetector:
    """Multi-signal text/UI region detection.

    Uses layered detection biased toward over-protection:
    - Tesseract OCR for text bounding boxes
    - Edge density analysis for high-contrast UI elements
    - Uniform region detection for buttons/panels/bars
    """

    def __init__(self):
        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    def detect(self, image: np.ndarray) -> list[DetectedRegion]:
        """Detect all text/UI regions in the image.

        Returns the union of all detected regions (over-protection bias).
        """
        regions: list[DetectedRegion] = []

        try:
            ocr_regions = self._detect_ocr(image)
            regions.extend(ocr_regions)
            logger.info(f"OCR detected {len(ocr_regions)} text regions")
        except Exception as e:
            logger.warning(
                f"Tesseract OCR unavailable, skipping OCR detection: {e}"
            )

        edge_regions = self._detect_edge_density(image)
        regions.extend(edge_regions)
        logger.info(f"Edge density detected {len(edge_regions)} regions")

        uniform_regions = self._detect_uniform_regions(image)
        regions.extend(uniform_regions)
        logger.info(f"Uniform region detection found {len(uniform_regions)} regions")

        logger.info(f"Total protected regions (union): {len(regions)}")
        return regions

    def extract_text_map(self, image: np.ndarray) -> dict[tuple[int, int, int, int], str]:
        """Extract text with bounding box positions for validation later."""
        try:
            pil_img = Image.fromarray(image)
            data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
        except Exception as e:
            logger.warning(
                f"Tesseract OCR unavailable, skipping text extraction: {e}"
            )
            return {}

        text_map: dict[tuple[int, int, int, int], str] = {}
        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf = int(data["conf"][i]) if data["conf"][i] != "-1" else -1
            if text and conf >= settings.OCR_CONFIDENCE_THRESHOLD:
                bbox = (
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                text_map[bbox] = text

        return text_map

    def _detect_ocr(self, image: np.ndarray) -> list[DetectedRegion]:
        """Tesseract OCR: extract text bounding boxes (confidence > 20%)."""
        pil_img = Image.fromarray(image)
        data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)

        regions = []
        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf = int(data["conf"][i]) if data["conf"][i] != "-1" else -1
            if text and conf >= settings.OCR_CONFIDENCE_THRESHOLD:
                regions.append(
                    DetectedRegion(
                        x=int(data["left"][i]),
                        y=int(data["top"][i]),
                        w=int(data["width"][i]),
                        h=int(data["height"][i]),
                        source="ocr",
                        confidence=conf / 100.0,
                        text=text,
                    )
                )
        return regions

    def _detect_edge_density(self, image: np.ndarray) -> list[DetectedRegion]:
        """Detect high-contrast, high-frequency regions via Canny edges + local density."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        h, w = edges.shape
        block_size = max(32, min(h, w) // 20)
        regions = []

        for y in range(0, h - block_size + 1, block_size // 2):
            for x in range(0, w - block_size + 1, block_size // 2):
                block = edges[y : y + block_size, x : x + block_size]
                density = np.count_nonzero(block) / (block_size * block_size)

                # High edge density suggests text or UI elements
                if density > 0.15:
                    regions.append(
                        DetectedRegion(
                            x=x,
                            y=y,
                            w=block_size,
                            h=block_size,
                            source="edge_density",
                            confidence=min(density, 1.0),
                        )
                    )

        return self._merge_overlapping(regions)

    def _detect_uniform_regions(self, image: np.ndarray) -> list[DetectedRegion]:
        """Detect large flat-color rectangles (buttons, panels, bars) via contour analysis."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Adaptive threshold to find uniform regions
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        # Invert so uniform regions are white
        inverted = cv2.bitwise_not(thresh)

        contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h_img, w_img = gray.shape
        min_area = (h_img * w_img) * 0.001  # At least 0.1% of image area
        max_area = (h_img * w_img) * 0.5  # At most 50% of image area

        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / max(h, 1)
                # UI elements tend to be rectangular
                if 0.5 < aspect_ratio < 20:
                    # Check if the region is relatively uniform in color
                    roi = gray[y : y + h, x : x + w]
                    if roi.size > 0 and np.std(roi) < 40:
                        regions.append(
                            DetectedRegion(
                                x=x,
                                y=y,
                                w=w,
                                h=h,
                                source="uniform_region",
                                confidence=1.0 - (np.std(roi) / 128.0),
                            )
                        )

        return regions

    def _merge_overlapping(self, regions: list[DetectedRegion]) -> list[DetectedRegion]:
        """Merge overlapping regions to reduce redundancy."""
        if not regions:
            return regions

        # Convert to bounding boxes
        boxes = [(r.x, r.y, r.x + r.w, r.y + r.h) for r in regions]

        merged = []
        used = set()

        for i, (x1, y1, x2, y2) in enumerate(boxes):
            if i in used:
                continue
            # Find all overlapping boxes
            group_x1, group_y1, group_x2, group_y2 = x1, y1, x2, y2
            for j, (bx1, by1, bx2, by2) in enumerate(boxes):
                if j in used or j == i:
                    continue
                # Check overlap
                if bx1 < group_x2 and bx2 > group_x1 and by1 < group_y2 and by2 > group_y1:
                    group_x1 = min(group_x1, bx1)
                    group_y1 = min(group_y1, by1)
                    group_x2 = max(group_x2, bx2)
                    group_y2 = max(group_y2, by2)
                    used.add(j)

            used.add(i)
            merged.append(
                DetectedRegion(
                    x=group_x1,
                    y=group_y1,
                    w=group_x2 - group_x1,
                    h=group_y2 - group_y1,
                    source="merged",
                    confidence=regions[i].confidence,
                )
            )

        return merged
