import csv
import io
import time
from pathlib import Path
import requests
from PIL import Image

# --- Configuration ---
BASE_DIR = Path.cwd()
IMG_DIR = BASE_DIR / "data" / "raw_images"
MANIFEST_PATH = BASE_DIR / "data" / "image_manifest.csv"
IMG_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "MSBA503-CV-Assignment/1.0 (University of San Diego; academic research)"
}

# 4 images per category = 12 total
SEARCH_PLAN = [
    ("carrier_deck", 'F/A-18 "flight deck" "US Navy" filetype:bitmap', 4),
    ("flight_line", 'F-35 OR F-16 "flight line" OR "tarmac" "US Air Force" OR "US Navy" filetype:bitmap', 4),
    ("in_flight", '"Blue Angels" OR "Thunderbirds" OR "F/A-18" formation flight filetype:bitmap', 4),
]

def fetch_candidates(query: str, limit: int = 30) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,  # File namespace
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    return list(pages.values())

def download_dataset():
    manifest_rows = []
    seen_titles = set()
    img_counter = 1

    for category, query, target_count in SEARCH_PLAN:
        print(f"\nSearching category: {category} ...")
        candidates = fetch_candidates(query)
        saved_in_cat = 0

        for page in candidates:
            if saved_in_cat >= target_count:
                break

            title = page.get("title", "")
            if title in seen_titles:
                continue

            info_list = page.get("imageinfo", [])
            if not info_list:
                continue

            info = info_list[0]
            mime = info.get("mime", "")
            width = info.get("width", 0)
            height = info.get("height", 0)
            size_bytes = info.get("size", 0)
            url = info.get("url", "")
            desc_url = info.get("descriptionurl", "")
            meta = info.get("extmetadata", {})
            license_name = meta.get("LicenseShortName", {}).get("value", "Public Domain / Wikimedia")

            # Filter for original JPEGs with reasonable dimensions & file size
            if mime != "image/jpeg":
                continue
            if not (1000 <= width <= 4500 and height >= 600):
                continue
            if size_bytes > 6_000_000:
                continue

            try:
                img_resp = requests.get(url, headers=HEADERS, timeout=25)
                img_resp.raise_for_status()
                raw_bytes = img_resp.content

                # Verify valid image & check EXIF presence
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    has_exif = bool(im.getexif())
                    w, h = im.size

                filename = f"img_{img_counter:02d}_{category}.jpg"
                out_path = IMG_DIR / filename
                out_path.write_bytes(raw_bytes)

                manifest_rows.append({
                    "image_id": f"img_{img_counter:02d}",
                    "filename": filename,
                    "category": category,
                    "width": w,
                    "height": h,
                    "size_kb": round(len(raw_bytes) / 1024, 1),
                    "has_exif": has_exif,
                    "license": license_name,
                    "source_page": desc_url,
                    "direct_url": url,
                })

                print(f"  [OK] {filename} ({w}x{h}, {round(len(raw_bytes)/1024, 1)} KB, EXIF={has_exif})")
                seen_titles.add(title)
                saved_in_cat += 1
                img_counter += 1
                time.sleep(0.5)

            except Exception as e:
                print(f"  [SKIP] {title}: {e}")

    # Save manifest CSV
    if manifest_rows:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"\nDone! Saved {len(manifest_rows)} images to {IMG_DIR}")
        print(f"Manifest written to {MANIFEST_PATH}")
    else:
        print("\nNo images downloaded. Check network access or search queries.")

if __name__ == "__main__":
    download_dataset()