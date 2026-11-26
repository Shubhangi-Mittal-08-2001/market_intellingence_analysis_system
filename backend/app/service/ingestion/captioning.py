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
from langfuse import get_client
from app.config.llm import chat_completion
from app.observability.tracing import observation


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
        prompt_name = "DOCUMENT_IMAGE_CAPTION"
        failure_stage = "prompt_fetch"
        try:
            managed_prompt = get_client().get_prompt(
                name=prompt_name,
                type="chat",
                label="production",
            )
            logger.info(
                "Fetched Langfuse image caption prompt name=%s label=production.",
                prompt_name,
            )
            failure_stage = "prompt_compile"
            messages = managed_prompt.compile()
            if (
                not messages
                or messages[-1].get("role") != "user"
                or not isinstance(messages[-1].get("content"), str)
                or not messages[-1]["content"].strip()
            ):
                raise ValueError("Image caption prompt must end with a user text message.")
        except Exception as error:
            logger.warning(
                "Langfuse image caption prompt failed name=%s stage=%s error_type=%s.",
                prompt_name,
                failure_stage,
                type(error).__name__,
            )
            raise RuntimeError("The image caption prompt is unavailable.") from error
    else:
        messages = [{"role": "user", "content": prompt}]

    caption_instructions = messages[-1]["content"]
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
    
    
    messages = [
        *messages[:-1],
        {
            **messages[-1],
            "content": [
                {"type": "text", "text": caption_instructions},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_data}"}},
            ],
        },
    ]

    with observation(
        "llm.image_caption",
        input={
            "image_bytes": len(image_bytes),
            "mime_type": mime_type,
            "caption_instructions": caption_instructions[:500],
        },
        as_type="generation",
    ) as span:
        response = chat_completion(
            "llm.image_caption",
            prefer_ollama=True,
            vision=True,
            messages=messages,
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
