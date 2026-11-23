"""Image Captioning Service Module
Handles image captioning operations.

This module provides:
- Caption generation interface for extracted images
"""
import logging
from typing import Optional
from pathlib import Path
import base64
from dotenv import load_dotenv
from app.config.llm import initialize_azure_openai_client
from app.config.settings import llm_deployment, primary_llm_provider
from app.observability.tracing import observation

client = initialize_azure_openai_client()

logger = logging.getLogger(__name__)

_TRACE_CAPTION_CHARACTERS = 700


def generate_caption(image_path: str, prompt: Optional[str] = None) -> str:
    """
    Generate a caption for an image.
    
    Args:
        image_path: Path to the image file
        prompt: Optional custom prompt for caption generation
        
    Returns:
        str: Generated caption text
    """
    logger.debug("Generating caption for image: %s", image_path)
    load_dotenv()

    if prompt is None:
        prompt = (
            "Describe only the visible content of this image in a concise "
            "caption. For charts and tables, preserve legible labels, figures, "
            "units, dates, and segment definitions exactly. Do not estimate "
            "unreadable values, infer trends or causation, or add claims that "
            "are not visible. State when key text is unreadable."
        )

    logger.debug(f"Reading and encoding image: {image_path}")
    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()
        image_data = base64.b64encode(image_bytes).decode("utf-8")
    
    image_size_mb = len(image_bytes) / (1024 * 1024)
    logger.debug(f"Image size: {image_size_mb:.2f} MB, base64 encoded length: {len(image_data)} characters")
    
    # Determine image MIME type from file extension
    ext = Path(image_path).suffix.lower()
    mime_type_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_type_map.get(ext, "image/png")
    logger.debug(f"Detected MIME type: {mime_type} for extension: {ext}")
    
    
    # Make the vision API call using chat completions format
    logger.debug(
        "Calling LLM vision API provider=%s model=%s for caption generation.",
        primary_llm_provider,
        llm_deployment,
    )
    with observation(
        "llm.image_caption",
        input={
            "image_bytes": len(image_bytes),
            "mime_type": mime_type,
            "caption_instructions": prompt[:500],
        },
        metadata={"deployment": llm_deployment},
        as_type="generation",
        model=llm_deployment,
    ) as span:
        response = client.chat.completions.create(
            model=llm_deployment,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_data}"
                            }
                        }
                    ]
                }
            ],
        )
        caption_text = response.choices[0].message.content
        if span is not None:
            span.update(
                output={
                    "caption_characters": len(caption_text or ""),
                    "caption": (caption_text or "")[:_TRACE_CAPTION_CHARACTERS],
                }
            )
    
    if not caption_text:
        raise RuntimeError("The vision model returned an empty image caption.")
    caption = caption_text.strip()
    logger.debug("Generated image caption (%d characters).", len(caption))
    
    return caption
