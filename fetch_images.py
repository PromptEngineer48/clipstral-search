"""Fetch one openly licensed still photo per subject (a different file from the video set)."""
import json, re, time, pathlib, urllib.parse
from fetch_common import API, SUBJECTS, get
out = pathlib.Path("candidates_img"); out.mkdir(exist_ok=True)
meta = {}
for n, s in enumerate(SUBJECTS):
    key = f"c{n:02d}"
    q = dict(action="query", format="json", generator="search", gsrsearch=f"filetype:bitmap {s}", gsrnamespace=6,
             gsrlimit=8, prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=960)
    try:
        pages = json.loads(get(API + "?" + urllib.parse.urlencode(q))).get("query", {}).get("pages", {})
        for p in sorted(pages.values(), key=lambda p: p["index"]):
            v = p["imageinfo"][0]; em = v.get("extmetadata", {})
            lic = em.get("LicenseShortName", {}).get("value", "")
            if v["mime"] != "image/jpeg" or not re.match(r"(CC0|Public domain|CC BY( |-SA))", lic):
                continue
            (out / f"{key}.jpg").write_bytes(get(v["thumburl"]))
            meta[key] = dict(file=f"{key}.jpg", subject=s, title=p["title"], page=v["descriptionurl"], license=lic,
                author=re.sub("<[^>]+>", "", em.get("Artist", {}).get("value", "unknown")).strip())
            break
    except Exception as e:
        print(key, "ERR", e)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(key, meta.get(key, {}).get("title", "-").encode("ascii", "replace").decode(), flush=True)
    time.sleep(3)
