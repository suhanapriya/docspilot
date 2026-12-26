"""STEP 2 - Cut each page into small pieces called chunks.

Why not search whole pages? A page covers many topics, so its meaning is a blur,
and sending whole pages to an AI model is slow and expensive.

Why cut at headings? The author already grouped one idea under each heading.
Cutting every N characters would slice sentences and code in half.
"""
from dataclasses import dataclass
from typing import Callable

MAX_TOKENS = 220  # the embedding model reads at most 256 tokens, so leave some room


@dataclass
class Chunk:
    id: int
    page: str      # "tutorial/cors.md"
    title: str     # "CORS (Cross-Origin Resource Sharing)"
    heading: str   # "Wildcards"
    text: str

    @property
    def search_text(self) -> str:
        """What we search on. The title and heading tell the model what the text is about."""
        return f"{self.title} - {self.heading}\n{self.text}"


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs. A '#' inside a code block is a comment, not a heading."""
    sections, heading, lines, in_code = [], "", [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("#"):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(h, body) for h, body in sections if body]


def split_blocks(body: str) -> list[str]:
    """Split a section into paragraphs and code blocks, keeping each code block whole."""
    blocks, current, in_code = [], [], False
    for line in body.splitlines():
        fence = line.lstrip().startswith("```")
        if (not line.strip() and not in_code) or (fence and not in_code and current):
            blocks.append("\n".join(current))
            current = []
        if line.strip() or in_code:
            current.append(line)
        if fence:
            in_code = not in_code
    blocks.append("\n".join(current))
    return [b for b in blocks if b.strip()]


def split_long_block(block: str, count: Callable[[str], int], limit: int) -> list[str]:
    """A block that is too long on its own (usually code) is cut between lines."""
    pieces, current = [], []
    for line in block.splitlines():
        if current and count("\n".join(current + [line])) > limit:
            pieces.append("\n".join(current))
            current = []
        current.append(line)
    return pieces + ["\n".join(current)]


def chunk_page(page: str, markdown: str, count: Callable[[str], int],
               limit: int = MAX_TOKENS) -> list[Chunk]:
    title = markdown.splitlines()[0].lstrip("# ").strip()
    chunks: list[Chunk] = []

    def save(heading: str, blocks: list[str]) -> None:
        chunks.append(Chunk(len(chunks), page, title, heading, "\n\n".join(blocks)))

    for heading, body in split_sections(markdown):
        current: list[str] = []
        pieces = [p for b in split_blocks(body)
                  for p in (split_long_block(b, count, limit) if count(b) > limit else [b])]
        for piece in pieces:
            if current and count("\n\n".join(current + [piece])) > limit:
                save(heading, current)
                # Overlap: repeat a short last paragraph so the next chunk keeps its context.
                last = current[-1]
                keep = count(last) <= 60 and count(last + "\n\n" + piece) <= limit
                current = [last] if keep else []
            current.append(piece)
        if current:
            save(heading, current)
    return chunks
