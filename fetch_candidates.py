"""Find openly licensed video candidates on Wikimedia Commons and download a small transcode."""
import json, re, time, pathlib, urllib.parse, urllib.request
from fetch_common import API, SUBJECTS, get
out = pathlib.Path("candidates"); out.mkdir(exist_ok=True)

meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
for n, s in enumerate(SUBJECTS):
    key = f"c{n:02d}"
    if key in meta:
        continue
    q = dict(action="query", format="json", generator="search", gsrsearch=f"filetype:video {s}", gsrnamespace=6,
             gsrlimit=12, prop="videoinfo", viprop="url|size|extmetadata|derivatives")
    try:
        pages = json.loads(get(API + "?" + urllib.parse.urlencode(q))).get("query", {}).get("pages", {})
        for p in sorted(pages.values(), key=lambda p: p["index"]):
            v = p["videoinfo"][0]; em = v.get("extmetadata", {})
            lic = em.get("LicenseShortName", {}).get("value", "")
            if not re.match(r"(CC0|Public domain|CC BY( |-SA))", lic):
                continue
            if not 6 <= v.get("duration", 0) <= 150:
                continue
            ders = [d for d in v.get("derivatives", []) if d.get("height") and 240 <= d["height"] <= 480]
            if not ders:
                continue
            d = min(ders, key=lambda d: abs(d["height"] - 360))
            data = get(d["src"])
            if len(data) > 25e6:
                continue
            ext = ".webm" if "webm" in d["type"] else ".mp4" if "mp4" in d["type"] else ".ogv"
            (out / (key + ext)).write_bytes(data)
            meta[key] = dict(file=key + ext, subject=s, title=p["title"], page=v["descriptionurl"], license=lic,
                author=re.sub("<[^>]+>", "", em.get("Artist", {}).get("value", "unknown")).strip(),
                duration=v["duration"], height=d["height"], bytes=len(data))
            print(key, s, "|", p["title"], lic, round(v["duration"]), len(data) // 1000, "KB", flush=True)
            break
        else:
            print(key, s, "NO MATCH")
    except Exception as e:
        print(key, s, "ERR", e)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    time.sleep(3)
