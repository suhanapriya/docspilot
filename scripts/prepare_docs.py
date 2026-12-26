"""STEP 1 - Get the documents and clean them.

The FastAPI docs are Markdown files, but the code examples are not inside them.
A page only holds a pointer such as {* ../../docs_src/cors/tutorial001.py *}.
If we skipped this step, our assistant would never see any code.

Usage:
    git clone --depth 1 https://github.com/fastapi/fastapi
    python scripts/prepare_docs.py path/to/fastapi
"""
import re
import shutil
import sys
from pathlib import Path

OUT = Path("data/docs")
FOLDERS = ["tutorial", "advanced", "deployment", "how-to"]
SINGLE_PAGES = ["async.md", "environment-variables.md", "virtual-environments.md",
                "fastapi-cli.md", "python-types.md", "features.md"]

INCLUDE = re.compile(r"^\{\*\s*(\S+)(.*?)\*\}\s*$", re.M)


def expand_includes(text: str, docs_root: Path) -> str:
    """Replace every {* file.py *} pointer with the real code."""

    def load(match: re.Match) -> str:
        path = (docs_root / match.group(1)).resolve()
        if not path.is_file():
            return ""
        lines = path.read_text(encoding="utf-8").splitlines()
        wanted = re.search(r"ln\[([\d:,]+)\]", match.group(2))
        if wanted:  # the page asks for some lines only
            picked = []
            for part in wanted.group(1).split(","):
                start, _, end = part.partition(":")
                picked += lines[int(start) - 1 : int(end or start)]
            lines = picked
        return "```python\n" + "\n".join(lines) + "\n```"

    return INCLUDE.sub(load, text)


def clean(text: str) -> str:
    text = re.sub(r"^(#+ .*?)\s*\{\s*#[^}]*\}\s*$", r"\1", text, flags=re.M)  # heading ids
    text = re.sub(r"^////?/?/?.*$", "", text, flags=re.M)                     # /// note ... ///
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                          # images
    text = re.sub(r"<img[^>]*>", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)(\{[^}]*\})?", r"\1", text)          # keep link words
    text = re.sub(r"</?(dfn|abbr|a|span|div|font|b|u|p|small)\b[^>]*>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def main() -> None:
    repo = Path(sys.argv[1])
    root = repo / "docs/en/docs"
    pages = [p for f in FOLDERS for p in sorted((root / f).rglob("*.md"))]
    pages += [root / name for name in SINGLE_PAGES]
    shutil.rmtree(OUT, ignore_errors=True)
    for page in pages:
        target = OUT / page.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Pointers are written relative to docs/en/, which is one level above `root`.
        text = expand_includes(page.read_text(encoding="utf-8"), root.parent)
        target.write_text(clean(text), encoding="utf-8")
    shutil.copy(repo / "LICENSE", OUT / "LICENSE")
    print(f"Wrote {len(pages)} pages to {OUT}")


if __name__ == "__main__":
    main()
