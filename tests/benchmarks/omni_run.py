"""Text recognition on labeled regions. This does not score layout detection."""
import argparse
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import fitz
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ingestion.oxr import recognize


def selected(root):
    counts = Counter()
    for record in json.loads((root/"OmniDocBench.json").read_text(encoding="utf8")):
        page = record["page_info"]
        attrs = page["page_attribute"]
        source = attrs["data_source"]
        if attrs["language"] != "english" or counts[source] >= 2:
            continue
        blocks = [z for z in record["layout_dets"] if z["category_type"] == "text_block"
                  and not z["ignore"] and len(z.get("text") or "") >= 80 and "$" not in z["text"]]
        if blocks:
            counts[source] += 1
            yield page, blocks[0]


def crop(root, page, block):
    with fitz.open(root/Path(page["image_path"]).name) as image:
        p = image[0]
        x, y = block["poly"][::2], block["poly"][1::2]
        sx, sy = p.rect.width/page["width"], p.rect.height/page["height"]
        box = fitz.Rect((min(x)-3)*sx,(min(y)-3)*sy,(max(x)+3)*sx,(max(y)+3)*sy)
        return p.get_pixmap(clip=box, matrix=fitz.Matrix(1/sx, 1/sy)).tobytes("png")


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--engine", choices=["oxr","tesseract","list"],default="oxr")
    args = parser.parse_args()
    rows = []
    for page, block in selected(args.root):
        if args.engine == "list":
            print(page["image_path"])
            continue
        data = crop(args.root, page, block)
        if args.engine == "tesseract":
            pred = subprocess.run(["tesseract","stdin","stdout","-l","eng","--psm","6"],
                                  input=data, capture_output=True, check=True).stdout.decode()
        else:
            pred = recognize(data, len(rows)+1)
        print(f"Completed {args.engine} region {len(rows)+1}", file=sys.stderr, flush=True)
        ref, pred = normalize(block["text"]), normalize(pred)
        rows.append({"page":page["image_path"], "block":block["anno_id"],
                     "source":page["page_attribute"]["data_source"], "characters":len(ref),
                     "edits":Levenshtein.distance(ref,pred)})
    if rows:
        print(json.dumps({"engine":args.engine, "regions":len(rows),
                          "cer":sum(r["edits"] for r in rows)/sum(r["characters"] for r in rows),
                          "rows":rows}, indent=2))


if __name__ == "__main__":
    main()
