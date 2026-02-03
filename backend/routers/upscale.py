import logging

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import Response

from config import settings
from pipeline.orchestrator import (
    Orchestrator,
    ImageTooLargeError,
    InvalidFormatError,
    PipelineError,
)

logger = logging.getLogger(__name__)

router = APIRouter()
orchestrator = Orchestrator()


@router.post("/upscale")
async def upscale_image(
    file: UploadFile = File(...),
    scale: int = Form(default=2),
):
    """Upscale an image using the hybrid AI + Lanczos pipeline.

    Synchronous — blocks until the result is ready.
    Returns the upscaled image as PNG.
    """
    # Validate scale
    if scale not in settings.ALLOWED_SCALES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid scale: {scale}. Allowed: {settings.ALLOWED_SCALES}",
        )

    # Read file data
    file_data = await file.read()

    # Validate file size
    if len(file_data) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE // (1024 * 1024)}MB",
        )

    # Get content type
    content_type = file.content_type or ""

    try:
        result_bytes = orchestrator.process(file_data, content_type, scale)
    except ImageTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))
    except InvalidFormatError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PipelineError as e:
        logger.error(f"Pipeline error: {e}")
        raise HTTPException(status_code=500, detail="Image processing failed")
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

    return Response(
        content=result_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="upscaled.png"'},
    )
