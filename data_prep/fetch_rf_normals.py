"""Fetch CC-licensed RF/microwave PCB board photos from Wikimedia Commons.
Saves valid images to rf_pcb_dataset/_sources/web/ and records provenance+license.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, time, json, csv, re, io, urllib.request, urllib.parse
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rf_pcb_dataset", "_sources", "web")
os.makedirs(OUT, exist_ok=True)
UA = "rf-research-dataset/1.0 (educational; contact: student)"

TERMS = [
    "microstrip filter", "microstrip antenna", "patch antenna PCB", "RF power divider",
    "Wilkinson power divider", "branchline coupler", "rat race coupler", "RF amplifier board",
    "low noise amplifier PCB", "microwave circuit board", "RF mixer board", "RF PCB prototype",
    "stripline circuit", "RF evaluation board", "microwave amplifier circuit board",
    "antenna feed network", "RF filter board", "coplanar waveguide circuit",
    "RF transceiver board", "WiFi module PCB", "bluetooth module board", "RF front end module",
    "GaN power amplifier board", "RF switch board", "software defined radio board",
    "microwave integrated circuit board", "microstrip coupler board", "RF oscillator board",
    "antenna array PCB", "radar transceiver board", "RF demo board printed circuit",
    "duplexer filter board", "bandpass filter PCB", "ceramic resonator board",
]

def api(term):
    q = urllib.parse.urlencode({
        "action": "query", "generator": "search",
        "gsrsearch": term, "gsrnamespace": "6", "gsrlimit": "10",
        "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1280", "format": "json"})
    url = "https://commons.wikimedia.org/w/api.php?" + q
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

def san(t):
    t = re.sub(r"^File:", "", t); t = os.path.splitext(t)[0]
    return re.sub(r"[^a-zA-Z0-9]+", "_", t).strip("_").lower()[:50]

def download(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def main():
    seen = set(); prov = []
    # keep already-downloaded files
    existing = {f for f in os.listdir(OUT) if f.lower().endswith((".jpg", ".png"))}
    kept = len(existing)
    for term in TERMS:
        try:
            d = api(term)
        except Exception as e:
            print("api fail", term, e); time.sleep(2); continue
        pages = d.get("query", {}).get("pages", {})
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            mime = ii.get("mime", ""); title = p.get("title", "")
            if "image" not in mime or title in seen:
                continue
            seen.add(title)
            thumb = ii.get("thumburl") or ii.get("url")
            if not thumb:
                continue
            lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "?")
            # skip non-permissive
            if not re.search(r"(CC|Public|BY|SA|GFDL)", lic, re.I):
                continue
            name = san(title) + ".jpg"
            if name in existing:
                continue
            ok = False
            for attempt in range(3):
                try:
                    data = download(thumb)
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                    w, h = im.size
                    if w < 300 or h < 200:      # too small to be a useful board photo
                        break
                    im.save(os.path.join(OUT, name), quality=92)
                    prov.append([name, thumb, lic]); existing.add(name); kept += 1
                    print(f"OK  [{kept}] {name}  ({w}x{h}, {lic[:14]})")
                    ok = True; break
                except Exception:
                    time.sleep(1.5)
            if not ok:
                pass
            time.sleep(0.8)   # be polite / avoid rate-limit
    # merge provenance
    pf = os.path.join(OUT, "..", "provenance.csv")
    rows = []
    if os.path.exists(pf):
        rows = list(csv.reader(open(pf)))[1:]
    have = {r[0] for r in rows}
    rows += [r for r in prov if r[0] not in have]
    with open(pf, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["filename", "source_url", "license"]); w.writerows(rows)
    print(f"\nTotal web normal images: {kept}  | provenance rows: {len(rows)}")

if __name__ == "__main__":
    main()
