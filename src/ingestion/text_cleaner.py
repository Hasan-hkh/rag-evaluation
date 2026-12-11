"""Text cleaning utilities for extracted document content."""

import re
import unicodedata


class TextCleaner:
    """Cleans and normalizes raw extracted text while preserving paragraph structure."""

    # Control characters except newline and tab
    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _MULTI_SPACE_RE = re.compile(r"[ \t]+")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    _HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")

    def clean(self, text: str) -> str:
        """Normalize Unicode, fix PDF hyphenation, and collapse excessive whitespace."""
        if not text or not text.strip():
            return ""

        # Normalize Unicode (NFKC) and line endings
        cleaned = unicodedata.normalize("NFKC", text)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

        # Remove non-printable control characters
        cleaned = self._CONTROL_CHARS_RE.sub("", cleaned)

        # Rejoin words broken across PDF line breaks (e.g. "inter-\naction" -> "interaction")
        cleaned = self._HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

        # Normalize horizontal whitespace per line
        lines = [self._MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)

        # Collapse 3+ consecutive newlines into double newline
        cleaned = self._MULTI_NEWLINE_RE.sub("\n\n", cleaned)

        return cleaned.strip()
