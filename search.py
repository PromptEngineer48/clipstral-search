"""Command line demo.

  python search.py index  media/ --out index/
  python search.py query  "a dog jumping into water" --index index/
"""
import argparse
import json
import time

from engine import Clipstral, build_index, load_index, media_files, rank, save_index, sync


def stamp(hit):
    if hit["start"] is None:
        return "image"
    return f"{int(hit['start'] // 60):02d}:{hit['start'] % 60:04.1f} - {int(hit['end'] // 60):02d}:{hit['end'] % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser(description="Image and video moment search with Mistral Multimodal Embed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("folder")
    i.add_argument("--out", default="index")
    i.add_argument("--size", type=int, default=448, help="longer side in pixels")
    i.add_argument("--frames", type=int, default=16, help="frames per window")
    i.add_argument("--window", type=float, default=4.0, help="window length in seconds")
    i.add_argument("--stride", type=float, default=2.0, help="seconds between window starts")
    q = sub.add_parser("query")
    q.add_argument("text", nargs="+")
    q.add_argument("--index", default="index")
    q.add_argument("--top", type=int, default=5)
    q.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "index":
        files = media_files(a.folder)
        if not files:
            raise SystemExit(f"no images or videos found in {a.folder}")
        backend = Clipstral(a.size, a.frames)
        vectors, items, timing = build_index(backend, files, a.window, a.stride)
        meta = dict(backend=backend.name, size=a.size, frames=a.frames, window=a.window,
                    stride=a.stride, timing=timing)
        save_index(a.out, vectors, items, meta)
        print(json.dumps(timing, indent=2))
    else:
        vectors, items, meta = load_index(a.index)
        backend = Clipstral(meta["size"], meta["frames"])
        backend.encode_text("warm up")
        for text in a.text:
            sync()
            t = time.perf_counter()
            hits = rank(backend.encode_text(text), vectors, items, a.top)
            ms = (time.perf_counter() - t) * 1000
            if a.json:
                print(json.dumps(dict(query=text, ms=ms, hits=hits)))
                continue
            print(f'\n"{text}"  ({ms:.0f} ms over {len(items)} items, model already loaded)')
            for n, h in enumerate(hits, 1):
                print(f"  {n}. {h['score']:.3f}  {stamp(h):<19} {h['path']}")


if __name__ == "__main__":
    main()
