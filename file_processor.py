import os
from typing import List, Dict, Any, Optional

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


def extract_file_content(filename: str, content_bytes: bytes) -> str:
    """
    Extracts text content from uploaded files.
    Supports code files (.py, .js, .json, .csv, .md, .txt, etc.) and PDFs (.pdf).
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        if fitz is None:
            raise RuntimeError("PyMuPDF (fitz) is not installed. PDF text extraction is unavailable.")
        try:
            doc = fitz.open(stream=content_bytes, filetype="pdf")
            pages_text = []
            for idx, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    pages_text.append(f"--- Page {idx + 1} ---\n{text.strip()}")
            return "\n\n".join(pages_text) if pages_text else "[Empty PDF document]"
        except Exception as err:
            raise ValueError(f"Failed to parse PDF file '{filename}': {err}")

    # Plain text and code files
    try:
        return content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return content_bytes.decode("latin-1")
        except Exception as err:
            raise ValueError(f"Could not decode text encoding for file '{filename}': {err}")


def format_prompt_with_attachments(prompt: str, attachments: List[Dict[str, str]]) -> str:
    """
    Combines user prompt with attached file contents into a clean context block.
    attachments = [{'filename': str, 'content': str}]
    """
    if not attachments:
        return prompt

    doc_blocks = []
    for att in attachments:
        filename = att.get("filename", "attached_file")
        content = att.get("content", "").strip()
        doc_blocks.append(f"--- ATTACHED FILE: {filename} ---\n```{content}\n```")

    combined_docs = "\n\n".join(doc_blocks)
    
    if not prompt.strip():
        return f"{combined_docs}\n\nPlease analyze the attached file(s) above and summarize key points or bugs."

    return f"{combined_docs}\n\n--- USER INSTRUCTION ---\n{prompt}"
