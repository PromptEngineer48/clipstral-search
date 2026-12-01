"""Web UI: python app.py --index index/  then open http://127.0.0.1:7861"""
import argparse
import hashlib
import html
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

import gradio as gr

from engine import Clipstral, load_index, rank, sync

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="index")
ap.add_argument("--port", type=int, default=7861)
args = ap.parse_args()

vectors, items, meta = load_index(args.index)
backend = Clipstral(meta["size"], meta["frames"])
backend.encode_text("warm up")
CUTS = Path(tempfile.gettempdir()) / "clip_search_cuts"
CUTS.mkdir(exist_ok=True)
TOP = 4


def cut(hit):
    """Cut the matching moment into a browser-playable mp4."""
    key = hashlib.md5(f"{hit['path']}|{hit['start']}|{hit['end']}".encode()).hexdigest()
    out = CUTS / f"{key}.mp4"
    if not out.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(hit["start"]), "-i", hit["path"],
                        "-t", str(hit["end"] - hit["start"]), "-an", "-vf", "scale=-2:360",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return str(out)


def file_url(path):
    return "/gradio_api/file=" + urllib.parse.quote(Path(path).resolve().as_posix(), safe="/:")


def card(n, h):
    name = html.escape(Path(h["path"]).name)
    if h["start"] is None:
        media, when = f'<img src="{file_url(h["path"])}" alt="{name}">', ""
    else:
        media = f'<video src="{file_url(cut(h))}" autoplay loop muted playsinline controls></video>'
        when = f' &nbsp;{h["start"]:.1f}-{h["end"]:.1f} s'
    return f'<figure>{media}<figcaption><b>#{n}</b> {name}{when}<br>score {h["score"]:.3f}</figcaption></figure>'


def search(query):
    if not query.strip():
        raise gr.Error("Type a query first.")
    sync()
    t = time.perf_counter()
    hits = rank(backend.encode_text(query), vectors, items, TOP)
    ms = (time.perf_counter() - t) * 1000
    status = (f"Searched {len(items)} items in **{ms:.0f} ms** (this machine, model already loaded; "
              "clip cutting not included). Scores rank results; they are not probabilities.")
    return status, '<div class="hits">' + "".join(card(n, h) for n, h in enumerate(hits, 1)) + "</div>"


CSS = """.hits{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.hits figure{margin:0}.hits video,.hits img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#000;border-radius:8px}
.hits figcaption{font-size:15px;padding:4px 2px}"""

with gr.Blocks(title="Moment search") as demo:
    gr.Markdown(f"## Moment search: {backend.name}\nIndex: {len(items)} items. Everything runs on this computer.")
    box = gr.Textbox(label="Describe the moment you want", placeholder="a dog running along the beach")
    status = gr.Markdown()
    results = gr.HTML()
    box.submit(search, box, [status, results])

demo.launch(server_name="127.0.0.1", server_port=args.port, css=CSS,
            allowed_paths=[str(CUTS)] + sorted({str(Path(i["path"]).resolve().parent) for i in items}))
