import csv
import io
import time
from pathlib import Path
import requests
from PIL import Image

BASE_DIR = Path.cwd()
IMG_DIR = BASE_DIR / "data" / "raw_images"
MANIFEST_PATH = BASE_DIR / "data" / "image_manifest.csv"
IMG_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "MSBA503-Student-Project/1.1 (https://www.sandiego.edu; academic-use)"
}

WIKI_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"

SEARCH_PLAN = [
    ("carrier_deck", 'F/A-18 "flight deck" "US Navy"', "F-18 aircraft carrier flight deck", 4),
    ("flight_line", '"F-16" OR "F-35" runway OR tarmac "Air Force"', "F-35 fighter jet tarmac flight line", 4),
    ("in_flight", '"Blue Angels" formation flight', "Blue Angels fighter jets formation flight", 4),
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

def fetch_openverse_flickr(query: str, limit: int = 20) -> list[dict]:
    params = {
        "q": query,
        "source": "flickr",
        "extension": "jpg",
        "page_size": limit,
    }
    resp = requests.get(OPENVERSE_API, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    candidates = []
    for item in results:
        w = item.get("width") or 0
        h = item.get("height") or 0
        if w < 800 or h < 500:
            continue
        candidates.append({
            "source": "flickr_openverse",
            "title": item.get("title") or item.get("id", ""),
            "url": item.get("url", ""),
            "desc_url": item.get("foreign_landing_url", ""),
            "license": item.get("license", "cc/pd"),
        })
    return candidates

def download_dataset():
    manifest_rows = []
    seen_urls = set()
    img_counter = 1
    wiki_blocked = False

    for category, wiki_q, ov_q, target_count in SEARCH_PLAN:
        print(f"\nFetching category: {category} ...")
        saved_in_cat = 0
        candidates = []

        if not wiki_blocked:
            try:
                candidates.extend(fetch_wikimedia(wiki_q))
            except Exception as e:
                print(f"  [WARN] Wikimedia search failed ({e}); switching to Openverse/Flickr.")
                wiki_blocked = True

        try:
            candidates.extend(fetch_openverse_flickr(ov_q))
        except Exception as e:
            print(f"  [WARN] Openverse search failed: {e}")

        for cand in candidates:
            if saved_in_cat >= target_count:
                break
            if cand["source"] == "wikimedia" and wiki_blocked:
                continue
            if cand["url"] in seen_urls:
                continue

            try:
                time.sleep(2.5 if cand["source"] == "wikimedia" else 0.5)
                img_resp = requests.get(cand["url"], headers=HEADERS, timeout=25)

                if img_resp.status_code == 429 and cand["source"] == "wikimedia":
                    print("  [429] Wikimedia rate-limited; switching remaining downloads to Flickr/Openverse.")
                    wiki_blocked = True
                    continue

                img_resp.raise_for_status()
                raw_bytes = img_resp.content

                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    has_exif = bool(im.getexif())
                    w, h = im.size

                if w < 800 or h < 500:
                    continue

                filename = f"img_{img_counter:02d}_{category}.jpg"
                (IMG_DIR / filename).write_bytes(raw_bytes)

                manifest_rows.append({
                    "image_id": f"img_{img_counter:02d}",
                    "filename": filename,
                    "category": category,
                    "source": cand["source"],
                    "width": w,
                    "height": h,
                    "size_kb": round(len(raw_bytes) / 1024, 1),
                    "has_exif": has_exif,
                    "license": cand["license"],
                    "source_page": cand["desc_url"],
                    "direct_url": cand["url"],
                })

                print(f"  [OK] {filename} via {cand['source']} ({w}x{h}, {round(len(raw_bytes)/1024, 1)} KB, EXIF={has_exif})")
                seen_urls.add(cand["url"])
                saved_in_cat += 1
                img_counter += 1

            except Exception as e:
                print(f"  [SKIP] {cand['title'][:50]}: {e}")

    if manifest_rows:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"\nDone! Saved {len(manifest_rows)} images to {IMG_DIR}")
        print(f"Manifest written to {MANIFEST_PATH}")
    else:
        print("\nNo images downloaded.")

if __name__ == "__main__":
    download_dataset()
