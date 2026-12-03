import csv
import io
import time
from pathlib import Path
import requests
from PIL import Image

BASE_DIR = Path.cwd()
IMG_DIR = BASE_DIR / "data" / "raw_images"
MANIFEST_PATH = BASE_DIR / "data" / "image_manifest.csv"

HEADERS = {
    "User-Agent": "MSBA503-Student-Project/1.1 (https://www.sandiego.edu; academic-use)"
}
WIKI_API = "https://commons.wikimedia.org/w/api.php"

QUERIES = [
    "F-16 Fighting Falcon runway Air Force",
    "F-35 Lightning II flight line",
    "F-15 Eagle tarmac Air Force",
]

def fetch_wikimedia(query: str, limit: int = 20) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1280,
    }
    resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    candidates = []
    for page in pages.values():
        info_list = page.get("imageinfo", [])
        if not info_list:
            continue
        info = info_list[0]
        if info.get("mime") != "image/jpeg":
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        meta = info.get("extmetadata", {})
        candidates.append({
            "source": "wikimedia",
            "title": page.get("title", ""),
            "url": url,
            "desc_url": info.get("descriptionurl", ""),
            "license": meta.get("LicenseShortName", {}).get("value", "Public Domain / Wikimedia"),
        })
    return candidates

def topup():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    seen_urls = {r["direct_url"] for r in rows}
    next_num = len(rows) + 1
    needed = 12 - len(rows)

    if needed <= 0:
        print("Manifest already has 12+ images.")
        return

    print(f"Currently have {len(rows)} images. Downloading {needed} more flight_line images...")
    added = 0

    for q in QUERIES:
        if added >= needed:
            break
        candidates = fetch_wikimedia(q)
        for cand in candidates:
            if added >= needed:
                break
            if cand["url"] in seen_urls:
                continue
            try:
                time.sleep(2.5)
                img_resp = requests.get(cand["url"], headers=HEADERS, timeout=25)
                img_resp.raise_for_status()
                raw_bytes = img_resp.content

                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    has_exif = bool(im.getexif())
                    w, h = im.size

                if w < 800 or h < 500:
                    continue

                filename = f"img_{next_num:02d}_flight_line.jpg"
                (IMG_DIR / filename).write_bytes(raw_bytes)

                rows.append({
                    "image_id": f"img_{next_num:02d}",
                    "filename": filename,
                    "category": "flight_line",
                    "source": cand["source"],
                    "width": w,
                    "height": h,
                    "size_kb": round(len(raw_bytes) / 1024, 1),
                    "has_exif": has_exif,
                    "license": cand["license"],
                    "source_page": cand["desc_url"],
                    "direct_url": cand["url"],
                })

                print(f"  [OK] {filename} ({w}x{h}, {round(len(raw_bytes)/1024, 1)} KB, EXIF={has_exif})")
                seen_urls.add(cand["url"])
                next_num += 1
                added += 1

            except Exception as e:
                print(f"  [SKIP] {cand['title'][:50]}: {e}")

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone! Total images in manifest: {len(rows)}")

if __name__ == "__main__":
    topup()
