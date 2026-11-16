"""Image Extraction Service Module
Handles image extraction operations from PDF documents.

This module provides:
- Image extraction interface for PDF files
"""
import logging
from typing import List, Dict, Any
import pymupdf # PyMuPDF
from pathlib import Path
from zipfile import ZipFile
logger = logging.getLogger(__name__)

def extract_images_from_document(file_path: str, output_dir: str) -> List[Dict[str, Any]]:
    """Extract embedded images from PDFs and Office Open XML documents."""
    extension = Path(file_path).suffix.lower()
    if extension == ".pdf":
        return extract_images_from_pdf(file_path, output_dir)

    media_directories = {
        ".docx": "word/media/",
        ".xlsx": "xl/media/",
    }
    media_directory = media_directories.get(extension)
    if not media_directory:
        return []

    results = []
    with ZipFile(file_path) as document:
        media_files = [
            member for member in document.namelist()
            if member.startswith(media_directory) and not member.endswith("/")
        ]
        for image_index, member in enumerate(media_files):
            image_extension = Path(member).suffix.lower() or ".png"
            output_path = Path(output_dir) / f"extracted_image_{image_index}{image_extension}"
            with output_path.open("wb") as image_file:
                image_file.write(document.read(member))
            results.append({
                "path": str(output_path),
                "page": None,
                "image_index": image_index,
            })

    logger.debug("Extracted %d embedded image(s) from %s.", len(results), file_path)
    return results


def extract_images_from_pdf(pdf_path: str, output_dir: str) -> List[Dict[str, Any]]:
    """
    Extract images from a PDF document.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save extracted images
        
    Returns:
        List of dictionaries containing image information:
        - path: Path to the extracted image file
        - page: Page number (0-indexed)
        - image_index: Index of the image on the page
        
    Returns an empty list if no images are found.
    """
    logger.debug("Extracting images from PDF: %s", pdf_path)
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    
    results = []
    try:
        for page_index in range(total_pages):
            logger.debug(f"Processing page {page_index + 1}/{total_pages}")
            page = doc.load_page(page_index)
            images = page.get_images(full=True)
            
            if not images:
                logger.debug(f"No images found on page {page_index + 1}")
                continue
            
            logger.debug(
                "Found %d image(s) on page %d.",
                len(images),
                page_index + 1,
            )
            
            for img_index, img in enumerate(images):
                xref = img[0]
                logger.debug(f"Extracting image {img_index + 1} from page {page_index + 1} (xref: {xref})")
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image.get("ext", "png")
                out_path = Path(output_dir) / f"extracted_image_page{page_index}_img{img_index}.{ext}"
                
                with open(out_path, "wb") as f:
                    f.write(image_bytes)
                
                image_size = len(image_bytes)
                logger.debug(f"Saved image to {out_path} (size: {image_size} bytes)")
                
                results.append({
                    "path": str(out_path),
                    "page": page_index,
                    "image_index": img_index,
                })
        
        if not results:
            logger.info("No images found in the PDF")
            return []
         
        logger.info(f"Image extraction completed: {len(results)} images extracted from {total_pages} pages")
        return results
    
    finally:
        doc.close()
        logger.debug("PDF document closed")
