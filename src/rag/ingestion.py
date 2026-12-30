# /// script
# requires-python = ">=3.10"
# dependencies = ["pymupdf>=1.24"]
# ///
"""Run with uv run prepare_crop_sources.py. Outputs are relative to the current folder.

The three original PDFs go into crop_sources/. If a download fails, save the PDF
manually there under the filename printed by the script and rerun. Each line of
crop_pages.jsonl is one crop-specific page or part of a page. Check table layout
against the cited PDF before using a table as a reference answer.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SOURCES = {
    "agri": {
        "source": "TNAU Crop Production Guide – Agriculture",
        "year": 2020,
        "region": "Tamil Nadu, India",
        "filename": "AGRICULTURE.pdf",
        "url": "https://agritech.tnau.ac.in/pdf/AGRICULTURE.pdf",
        "sha256": "adbb66a8efc7bc24cb6b4afc99782519cf41d8b1ca0414c486db6627d7bc5c7f",
    },
    "hort": {
        "source": "TNAU Crop Production Guide – Horticulture Crops",
        "year": 2020,
        "region": "Tamil Nadu, India",
        "filename": "HORTICULTURE.pdf",
        "url": "https://agritech.tnau.ac.in/ta/pdf/HORTICULTURE.pdf",
        "sha256": "39c5b8a2ef5579c7de426f89a8232ac9c4be48919a2afbe47fcaf8e53217f693",
    },
    "pulses": {
        "source": "Directorate of Pulses Development – Pulses in India: Retrospect and Prospects",
        "year": 2016,
        "region": "India, with regional guidance",
        "filename": "Pulses2016.pdf",
        "url": "https://www.nfsm.gov.in/StatusPaper/Pulses2016.pdf",
        "sha256": "3ea9a5bb794fdb6f9cd6fde9d31393e514febd832f029f173886fb63381a23d0",
    },
}

# (source, model label, section, first PDF page, last PDF page, start marker,
#  stop marker). Pages are one-based and inclusive. Stop markers are excluded.
SECTIONS = [
    ("agri", "rice", "Rice", 13, 76, "", ""),
    ("agri", "maize", "Maize", 115, 128, "", ""),
    ("agri", "chickpea", "Bengalgram", 173, 176, "", ""),
    ("pulses", "kidneybeans", "Rajmash", 164, 166, "", ""),
    ("agri", "pigeonpeas", "Redgram", 137, 145, "", ""),
    ("pulses", "mothbeans", "Mothbean", 141, 144, "", ""),
    ("agri", "mungbean", "Greengram", 156, 164, "", ""),
    ("agri", "blackgram", "Blackgram", 146, 155, "", ""),
    ("pulses", "lentil", "Lentil (Masur)", 116, 122, "", ""),
    ("hort", "pomegranate", "Pomegranate", 50, 52, "", ""),
    ("hort", "banana", "Banana", 21, 27, "", ""),
    ("hort", "mango", "Mango", 15, 20, "", ""),
    ("hort", "grapes", "Grapes", 34, 41, "", ""),
    ("hort", "watermelon", "Watermelon", 115, 117, "", "16. Muskmelon"),
    ("hort", "muskmelon", "Muskmelon", 117, 119, "16. Muskmelon", "17. Tinda"),
    ("hort", "apple", "Apple", 57, 58, "", ""),
    ("hort", "orange", "Sweet orange", 31, 32, "", "5. Mandarin Orange"),
    ("hort", "orange", "Mandarin orange", 32, 33, "5. Mandarin Orange", ""),
    ("hort", "papaya", "Papaya", 47, 49, "", ""),
    ("agri", "coconut", "Coconut", 238, 249, "", ""),
    ("agri", "cotton", "Cotton", 264, 295, "", ""),
    ("agri", "jute", "Jute", 296, 296, "", ""),
    ("hort", "coffee", "Coffee", 210, 215, "2. Coffee (", "3. Cashew ("),
]


def get_pdf(source):
    path = RAW_DIR / source["filename"]
    if path.exists():
        data = path.read_bytes()
    else:
        print(f"Downloading {source['url']} to {path}")
        request = Request(source["url"], headers={"User-Agent": "CropGuideReader/1.0"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    data = response.read()
                break
            except OSError as error:
                if attempt == 2:
                    raise SystemExit(f"{error}. Download {source['url']} manually to {path}.")
                time.sleep(2 ** attempt)
    if not data.startswith(b"%PDF-"):
        raise SystemExit(f"Expected a PDF at {path}. Check the download from {source['url']}.")
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise SystemExit(f"{path} differs from the verified edition. Check page ranges and "
                         "section headings before updating the expected SHA-256.")
    if not path.exists():
        temp = path.with_suffix(".part")
        temp.write_bytes(data)
        os.replace(temp, path)
    return path


def crop_pages(key, source, document):
    for source_key, crop, section, first, last, start, stop in SECTIONS:
        if source_key != key:
            continue
        for page in range(first, last + 1):
            raw = document[page - 1].get_text()
            # Preserve paragraph boundaries for downstream chunking.
            text = "\n".join(" ".join(line.split()) for line in raw.splitlines()).strip()
            if start and page == first:
                text = text[text.index(start):]
            if stop and page == last:
                text = text[:text.index(stop)]
            if not text.strip():
                raise ValueError(f"Empty page for {crop} on PDF page {page}")
            yield {
                "page_content": text.strip(),
                "metadata": {
                    "crop": crop,
                    "section": section,
                    "source": source["source"],
                    "region": source["region"],
                    "year": source["year"],
                    "pdf_page": page,
                    "url": f"{source['url']}#page={page}",
                },
            }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for key, source in SOURCES.items():
        with pymupdf.open(get_pdf(source)) as document:
            records.extend(crop_pages(key, source, document))
    labels = {record["metadata"]["crop"] for record in records}
    if labels != {section[1] for section in SECTIONS} or len(labels) != 22:
        raise ValueError("Expected all 22 crop labels")
    output = PROCESSED_DIR/ "crop_pages.jsonl"
    temp = output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp, output)
    print(f"Saved {len(records)} page records for {len(labels)} crop labels in {output}")


if __name__ == "__main__":
    main()
