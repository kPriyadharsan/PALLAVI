"""Safe document decoding and text extraction for Milestone 02 ingestion."""

import base64
import binascii
import hashlib
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from sallavi_ai_worker.schemas.extraction import ExtractionDocumentPayload

SUPPORTED_MIME_TYPES = {
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "application/pdf",
}


class UnsupportedDocumentError(ValueError):
    """Raised when a document format, encoding, or scanned PDF is unsupported."""


@dataclass(frozen=True)
class ExtractedDocumentText:
    """Normalized UTF-8 text and SHA-256 digest extracted from a validated upload."""

    filename: str
    mime_type: str
    text: str
    sha256_hex: str


def _validate_safe_filename(filename: str) -> str:
    cleaned = filename.strip()
    if not cleaned:
        raise UnsupportedDocumentError("document filename cannot be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or ":" in cleaned:
        raise UnsupportedDocumentError("document filename must not contain path components")
    return cleaned


class DocumentTextExtractor:
    """Extracts UTF-8 text from plain text, markdown, and text-based PDF payloads."""

    def __init__(self, max_bytes: int = 2 * 1024 * 1024) -> None:
        self.max_bytes = max_bytes

    def extract_text(self, payload: ExtractionDocumentPayload) -> ExtractedDocumentText:
        """Decodes base64 document payload and returns extracted text + SHA-256 digest."""
        filename = _validate_safe_filename(payload.filename)
        mime_type = payload.mime_type.split(";")[0].strip().lower()
        if mime_type not in SUPPORTED_MIME_TYPES:
            raise UnsupportedDocumentError(
                f"unsupported document mime_type '{mime_type}'; "
                "supported: text/plain, text/markdown, application/pdf"
            )

        max_b64_chars = ((self.max_bytes + 2) // 3) * 4
        b64_text = payload.content_base64.strip()
        if len(b64_text) > max_b64_chars:
            raise UnsupportedDocumentError(
                f"document exceeds maximum size of {self.max_bytes} bytes"
            )

        try:
            raw_bytes = base64.b64decode(b64_text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise UnsupportedDocumentError("invalid base64 document payload") from exc

        if not raw_bytes:
            raise UnsupportedDocumentError("document content cannot be empty")
        if len(raw_bytes) > self.max_bytes:
            raise UnsupportedDocumentError(
                f"document exceeds maximum size of {self.max_bytes} bytes"
            )

        digest = hashlib.sha256(raw_bytes).hexdigest()

        if mime_type in {"text/plain", "text/markdown", "text/x-markdown"}:
            try:
                text = raw_bytes.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise UnsupportedDocumentError("text document must be valid UTF-8") from exc
            if not text:
                raise UnsupportedDocumentError("document text cannot be blank")
            return ExtractedDocumentText(
                filename=filename,
                mime_type=mime_type,
                text=text,
                sha256_hex=digest,
            )

        text = self._extract_pdf_text(raw_bytes)
        return ExtractedDocumentText(
            filename=filename,
            mime_type=mime_type,
            text=text,
            sha256_hex=digest,
        )

    @staticmethod
    def _extract_pdf_text(raw_bytes: bytes) -> str:
        if not raw_bytes.startswith(b"%PDF-"):
            raise UnsupportedDocumentError("invalid PDF header")

        try:
            reader = PdfReader(BytesIO(raw_bytes))
        except PdfReadError as exc:
            raise UnsupportedDocumentError(f"corrupted or unreadable PDF: {exc}") from exc
        except Exception as exc:
            raise UnsupportedDocumentError(f"failed reading PDF document: {exc}") from exc

        if reader.is_encrypted:
            raise UnsupportedDocumentError("encrypted PDFs are not supported")

        if len(reader.pages) == 0:
            raise UnsupportedDocumentError("PDF contains no pages")

        pages_text: list[str] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages_text.append(extracted)

        joined = "\n\n".join(pages_text).strip()
        if not joined:
            raise UnsupportedDocumentError(
                "scanned or image-only PDFs are unsupported; OCR is not enabled in Milestone 02"
            )

        return joined
