"""Document text extraction for uploaded files (PDF | DOCX | TXT) with OCR fallback.

Supported types:
    .txt   -> raw text (robust UTF-8 / fallback decoding)
    .docx  -> python-docx (paragraphs + tables)
    .pdf   -> pdftotext (poppler) for text-based pages, with a per-page OCR
              fallback (pytesseract + pdf2image) when a page yields little or
              no extractable text (i.e. scanned content).

No originals are persisted; only extracted text is returned.
"""

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

# Per-file upload cap (MB) — configurable via UPLOAD_MAX_MB in .env.
MAX_FILE_BYTES = max(1, int(get_settings().UPLOAD_MAX_MB)) * 1024 * 1024
_PDF_PAGE_MIN_CHARS = 40  # below this a page is assumed scanned and gets OCR'd

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_MAIN_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Heavy helpers (poppler, tesseract) run at lower CPU priority so bulk uploads
# never starve the API event loop / production site on small boxes. Outputs are
# byte-identical; only scheduling priority changes.
_NICE = ["nice", "-n", "10"] if shutil.which("nice") else []


def file_extension(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def is_supported(filename: str) -> bool:
    return file_extension(filename) in SUPPORTED_EXTENSIONS


def decode_text(data: bytes) -> str:
    """Decode raw bytes with robust encoding fallbacks."""
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def extract_text(
    filename: str,
    data: bytes,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Extract readable text from an uploaded file.

    ``progress_cb(done, total)`` reports extraction progress (e.g. per PDF page
    during OCR) so long-running uploads show smooth progress instead of stalling.
    """
    ext = file_extension(filename)
    if ext == ".txt":
        return decode_text(data)
    if ext == ".docx":
        return _extract_docx(data)
    if ext == ".pdf":
        return _extract_pdf(data, progress_cb)
    raise ValueError(f"Unsupported file type '{ext}'. Use PDF, DOCX, or TXT.")


# ---------------------------------------------------------------- DOCX ----
def _extract_docx(data: bytes) -> str:
    import docx

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        document = docx.Document(tmp_path)
        parts: List[str] = []

        # Walk body in document order so tables interleave with paragraphs.
        for child in document.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                runs = child.findall(f".//{_MAIN_NS}r")
                parts.append("".join(r.text or "" for r in runs))
            elif tag == "tbl":
                for row in child.findall(f".//{_MAIN_NS}tr"):
                    cells = []
                    for tc in row.findall(f".//{_MAIN_NS}tc"):
                        cell_text = "".join(
                            t.text or "" for t in tc.iter(_MAIN_NS + "t")
                        )
                        cells.append(" ".join(cell_text.split()))
                    if cells:
                        parts.append(" | ".join(cells))

        text = "\n".join(p.strip() for p in parts if p and p.strip())
        if not text.strip():
            # High-level fallback
            paras = "\n".join(p.text for p in document.paragraphs if p.text)
            tables = "\n".join(
                " | ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            )
            text = paras + ("\n" + tables if tables else "")
        return text
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ----------------------------------------------------------------- PDF ----
def _run(cmd: List[str], timeout: int = 120) -> bytes:
    try:
        return subprocess.run(
            [*_NICE, *cmd], capture_output=True, timeout=timeout, check=False
        ).stdout
    except FileNotFoundError:
        logger.warning("Missing system tool for: %s", cmd[0])
        return b""
    except subprocess.TimeoutExpired:
        logger.warning("Command timed out: %s", cmd[0])
        return b""


def _extract_pdf(data: bytes, progress_cb: Optional[Callable[[int, int], None]] = None) -> str:
    """Extract PDF text; OCR pages that yield little/no native text."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = os.path.join(tmp_dir, "doc.pdf")
        with open(pdf_path, "wb") as f:
            f.write(data)

        native = _run(["pdftotext", "-layout", "-enc", "UTF-8", pdf_path, "-"])
        native_text = native.decode("utf-8", errors="replace")

        # Split native output into per-page blocks.
        page_texts = _split_pdf_pages(native_text)

        if not page_texts:
            # No extractable native text at all -> treat every page as scanned.
            logger.info("No native text in %s; OCR-ing whole document", pdf_path)
            total_pages = _pdf_page_count(pdf_path)
            pages = list(range(1, total_pages + 1))
            if progress_cb is not None:
                progress_cb(0, len(pages))
            ocr = _ocr_pdf_pages(pdf_path, pages, progress_cb, offset=0)
            return "\n".join(ocr.get(p, "") for p in pages).strip()

        need_ocr = [i for i, t in enumerate(page_texts) if len(t.strip()) < _PDF_PAGE_MIN_CHARS]

        if not need_ocr:
            if progress_cb is not None:
                progress_cb(len(page_texts), len(page_texts))
            return native_text

        logger.info("OCR-ing %d/%d pages of %s", len(need_ocr), len(page_texts) or "?", pdf_path)
        ocr = _ocr_pdf_pages(pdf_path, [p + 1 for p in need_ocr], progress_cb)

        merged: List[str] = []
        for i in range(len(page_texts)):
            if i in need_ocr:
                merged.append(ocr.get(i + 1, ""))
            else:
                merged.append(page_texts[i])
        if progress_cb is not None:
            progress_cb(len(page_texts), len(page_texts))
        return "\n".join(merged)


def _split_pdf_pages(text: str) -> List[str]:
    """Split pdftotext output into per-page blocks using form-feed separators."""
    if "\x0c" in text:
        parts = text.split("\x0c")
    else:
        parts = [text]
    return [p.strip() for p in parts if p.strip()]


def _pdf_page_count(pdf_path: str) -> int:
    """Return total page count via poppler pdfinfo."""
    info = _run(["pdfinfo", pdf_path])
    if not info:
        return 1
    for line in info.decode("utf-8", errors="replace").splitlines():
        if line.lower().startswith("pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 1
    return 1


def _ocr_image(img) -> str:
    """OCR a single rendered page image with a low-priority tesseract process.

    Byte-identical parameters to the previous
    ``pytesseract.image_to_string(img, lang="eng", config="--psm 6")`` call —
    same binary, same flags — just spawned via ``nice`` so OCR can't monopolize
    the CPU while the API keeps serving.
    """
    png_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img.save(tmp, format="PNG")
            png_path = tmp.name
        proc = subprocess.run(
            [*_NICE, "tesseract", png_path, "stdout", "-l", "eng", "--psm", "6"],
            capture_output=True,
            timeout=180,
            check=False,
        )
        return proc.stdout.decode("utf-8", errors="replace")
    except FileNotFoundError:
        logger.warning("tesseract binary not found; skipping OCR")
        return ""
    except subprocess.TimeoutExpired:
        logger.warning("tesseract timed out on a page; skipping it")
        return ""
    except Exception as e:  # noqa: BLE001
        logger.warning("OCR failed: %s", e)
        return ""
    finally:
        if png_path and os.path.exists(png_path):
            try:
                os.unlink(png_path)
            except OSError:
                pass


def _ocr_pdf_pages(
    pdf_path: str,
    pages: List[int],
    progress_cb: Optional[Callable[[int, int], None]] = None,
    offset: int = 0,
) -> Dict[int, str]:
    """Render 1-based page numbers to images and OCR them."""
    from pdf2image import convert_from_path

    out: Dict[int, str] = {}
    total = len(pages)
    for pi, page in enumerate(pages):
        try:
            # thread_count=1 bounds poppler's own parallelism; pages are already
            # sequential and the ingestion semaphore caps overall concurrency.
            images = convert_from_path(
                pdf_path, first_page=page, last_page=page, dpi=200, thread_count=1
            )
            text = "".join(_ocr_image(img) for img in images)
        except Exception as e:  # noqa: BLE001
            logger.warning("OCR failed on page %s: %s", page, e)
            text = ""
        out[page] = text
        if progress_cb is not None:
            progress_cb(offset + pi + 1, offset + total)
    return out
