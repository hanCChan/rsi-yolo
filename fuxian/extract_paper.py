"""Extract the supplied PDF as a page-numbered research artifact (no network)."""
from pathlib import Path
import argparse
from pypdf import PdfReader

BASE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(BASE):
        raise ValueError("Output must stay in fuxian")
    reader = PdfReader(args.pdf)
    text = "\n\n".join(
        f"===== PDF PAGE {i + 1} =====\n{page.extract_text()}"
        for i, page in enumerate(reader.pages)
    )
    args.output.write_text(text, encoding="utf-8")
    print(f"{len(reader.pages)} pages -> {args.output}")
