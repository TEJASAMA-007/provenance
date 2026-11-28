from pathlib import Path

import pytest

# A tiny fake "annual report": 3 pages, each about a clearly different topic,
# so we know exactly which page should answer each question.
PAGES = [
    "Chairman's letter. This year we focused on employee wellbeing and expanded "
    "our hybrid work policy to all offices in Hyderabad, Chennai and Pune.",
    "Financial highlights. Total revenue for the fiscal year grew 12 percent to "
    "Rs 4,250 crore. Operating margin stood at 21.3 percent and net profit was "
    "Rs 610 crore.",
    "Sustainability. The company cut carbon emissions by 18 percent and now "
    "sources 64 percent of its electricity from solar and wind power.",
]

GOLDEN = [
    ("q1", "What was total revenue this fiscal year?", 2),
    ("q2", "How much did carbon emissions fall?", 3),
    ("q3", "Which cities got the hybrid work policy?", 1),
    ("q4", "What percentage of electricity comes from renewable solar and wind?", 3),
]


@pytest.fixture
def pdf_dir(tmp_path: Path) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    d = tmp_path / "pdfs"
    d.mkdir()
    c = canvas.Canvas(str(d / "acme-ar-2025.pdf"), pagesize=A4)
    for text in PAGES:
        y = 800
        # crude word wrap so the text stays on the page
        line = ""
        for word in text.split():
            if len(line) + len(word) > 80:
                c.drawString(40, y, line)
                y -= 16
                line = ""
            line += word + " "
        c.drawString(40, y, line)
        c.showPage()
    c.save()
    return d


@pytest.fixture
def golden_path(tmp_path: Path) -> Path:
    import json

    p = tmp_path / "golden.jsonl"
    p.write_text(
        "\n".join(
            json.dumps({"id": i, "question": q, "doc_id": "acme-ar-2025", "pages": [pg]})
            for i, q, pg in GOLDEN
        )
    )
    return p
