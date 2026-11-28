"""Plain-text presentation helpers for model-generated user-facing content."""

import re
from typing import Any


def to_plain_text(value: Any, *, preserve_bullets: bool = False) -> str:
    """Remove Markdown presentation syntax while preserving headings and prose."""
    # Some source text uses U+0002 in place of an apostrophe inside a word.
    text = re.sub(r"(?<=[^\W\d_])\x02(?=[^\W\d_])", "'", str(value or ""))
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or re.match(r"^```", line):
            if not line and cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,}|={3,})", line):
            continue
        if re.fullmatch(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^>\s?", "", line)
        line = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "• " if preserve_bullets else "", line)
        line = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
        line = re.sub(
            r"\*\*(.+?)\*\*|(?<!\w)__(.+?)__(?!\w)|~~(.+?)~~",
            lambda match: next(group for group in match.groups() if group is not None),
            line,
        )
        line = re.sub(
            r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!\w)_([^_\n]+)_(?!\w)",
            lambda match: match.group(1) or match.group(2),
            line,
        )
        line = re.sub(r"`([^`]+)`", r"\1", line)
        if line.startswith("|") and line.endswith("|"):
            line = "; ".join(cell.strip() for cell in line[1:-1].split("|"))
        cleaned_lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
