from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output" / "pdf" / "specdecode-full-paper-en.pdf"
OUT = ROOT / "evidence" / "verification" / "full-paper-pdf-qa"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(PDF))
    reader = PdfReader(PDF)
    thumbnails: list[Image.Image] = []
    pages: list[dict[str, object]] = []

    for index, page in enumerate(document):
        image = page.render(scale=1.5).to_pil().convert("RGB")
        png_path = OUT / f"page-{index + 1:02d}.png"
        image.save(png_path)

        extracted = reader.pages[index].extract_text() or ""
        text_path = OUT / f"page-{index + 1:02d}.txt"
        text_path.write_text(extracted, encoding="utf-8")
        pages.append(
            {
                "page": index + 1,
                "characters": len(extracted),
                "replacement_characters": extracted.count("\ufffd"),
                "png": str(png_path.relative_to(ROOT)),
                "text": str(text_path.relative_to(ROOT)),
            }
        )

        thumb = image.copy()
        thumb.thumbnail((510, 720))
        thumbnails.append(thumb)

    rows = (len(thumbnails) + 1) // 2
    sheet = Image.new("RGB", (1080, rows * 770), "#eef1f4")
    draw = ImageDraw.Draw(sheet)
    for index, thumb in enumerate(thumbnails):
        x = 20 + (index % 2) * 540
        y = 20 + (index // 2) * 770
        sheet.paste(thumb, (x, y))
        draw.text((x, y + 725), f"Page {index + 1}", fill="#111111")
    contact_path = OUT / "contact-sheet.png"
    sheet.save(contact_path)

    report = {
        "pdf": str(PDF.relative_to(ROOT)),
        "sha256": hashlib.sha256(PDF.read_bytes()).hexdigest(),
        "page_count": len(document),
        "pages": pages,
        "contact_sheet": str(contact_path.relative_to(ROOT)),
        "visual_review": "pending manual image inspection",
    }
    (OUT / "qa.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
