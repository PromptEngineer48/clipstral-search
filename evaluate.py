"""Benchmark retrieval quality, indexing time and query latency on this computer.

Usage: python evaluate.py            writes results/results.json and results/RESULTS.md
"""
import json
import platform
import random
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from engine import (DEVICE, Clipstral, Siglip2, build_index, media_files, rank, sync)

Q = json.loads(Path("queries.json").read_text(encoding="utf-8"))
TRUTH = json.loads(Path("reel_truth.json").read_text())
MOMENT_EXCLUDE = {"c28"}  # reel excerpt does not show what its queries describe (checked by eye before any run)
RES = Path("results")
RES.mkdir(exist_ok=True)

videos = media_files("media/videos")
images = media_files("media/images")
reel = media_files("media/reel")
VIDEO_Q = [(cid, kind, text) for cid, pair in Q["queries"].items() for kind, text in zip(("direct", "hard"), pair)]


def metrics(ranks):
    n = len(ranks)
    return dict(n=n, hit1=sum(r == 1 for r in ranks), hit5=sum(r <= 5 for r in ranks),
                r1=100 * sum(r == 1 for r in ranks) / n, r5=100 * sum(r <= 5 for r in ranks) / n,
                mrr=sum(1 / r for r in ranks) / n)


def full_ranking(backend, text, vectors, keys):
    order = np.argsort(-(vectors @ backend.encode_text(text)))
    return [keys[i] for i in order]


def eval_set(backend, vectors, keys, queries):
    detail = []
    for cid, kind, text in queries:
        order = full_ranking(backend, text, vectors, keys)
        detail.append(dict(target=cid, kind=kind, query=text, rank=order.index(cid) + 1, top1=order[0]))
    return detail


def summarize(detail):
    out = dict(all=metrics([d["rank"] for d in detail]))
    for kind in sorted({d["kind"] for d in detail}):
        out[kind] = metrics([d["rank"] for d in detail if d["kind"] == kind])
    return out


def moment_eval(backend, vectors, items):
    """A hit is correct when at least half of the returned window lies inside the true segment."""
    seg = {t["id"]: (t["start"], t["end"]) for t in TRUTH}
    detail = []
    for cid, kind, text in VIDEO_Q:
        if cid in MOMENT_EXCLUDE:
            continue
        hits = rank(backend.encode_text(text), vectors, items, top=len(items))
        a, b = seg[cid]
        ok = [max(0, min(h["end"], b) - max(h["start"], a)) / (h["end"] - h["start"]) >= 0.5 for h in hits]
        detail.append(dict(target=cid, kind=kind, query=text, rank=ok.index(True) + 1,
                           top1=[hits[0]["start"], hits[0]["end"]], truth=[a, b]))
    return detail


def latency(backend, vectors, repeats=3):
    """Per query: text encoding (tokenize + forward) and the cosine search, model already loaded."""
    for _ in range(3):
        backend.encode_text("warm up query")
    enc, srch = [], []
    for _ in range(repeats):
        for _, _, text in VIDEO_Q:
            sync()
            t = time.perf_counter()
            q = backend.encode_text(text)
            sync()
            m = time.perf_counter()
            np.argsort(-(vectors @ q))
            enc.append((m - t) * 1000)
            srch.append((time.perf_counter() - m) * 1000)
    total = [a + b for a, b in zip(enc, srch)]
    return dict(samples=len(total), items=len(vectors), encode_p50=st.median(enc),
                search_p50=st.median(srch), total_p50=st.median(total),
                total_p95=float(np.percentile(total, 95)))


def encode_only(backend, runs=20):
    """Closer to the report's timing: synthetic 480x640 input squashed to 448, encode call only,
    batch 1. Differences that remain: no torch.compile, Windows, RTX 4060 Laptop instead of H200."""
    rng = np.random.default_rng(0)
    frame = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)).resize((448, 448))
    backend.set(448, 16)
    image, clip = backend.prep_image(frame), backend.prep_video([frame] * 16)
    out = {}
    for name, fn, data in (("image", backend.encode_image, image), ("video16", backend.encode_video, clip)):
        times = []
        for i in range(runs + 3):
            sync()
            t = time.perf_counter()
            fn(data)
            sync()
            if i >= 3:
                times.append((time.perf_counter() - t) * 1000)
        out[name + "_ms_p50"] = st.median(times)
    return out


def run_config(backend, results):
    print(f"\n=== {backend.name}", flush=True)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    quiet = lambda *_: None
    row = dict(name=backend.name)

    vec, items, timing = build_index(backend, videos, whole_clip=True, log=quiet)
    keys = [Path(i["path"]).stem for i in items]
    row["clip"] = dict(timing=timing, detail=eval_set(backend, vec, keys, VIDEO_Q))
    row["clip"]["summary"] = summarize(row["clip"]["detail"])
    multi = [(m["target"], m["lang"], m["text"]) for m in Q["multilingual"]]
    row["multilingual"] = dict(detail=eval_set(backend, vec, keys, multi))
    row["multilingual"]["summary"] = metrics([d["rank"] for d in row["multilingual"]["detail"]])
    print("clip     ", row["clip"]["summary"]["all"], flush=True)

    vec, items, timing = build_index(backend, reel, window=4.0, stride=2.0, log=quiet)
    row["moment"] = dict(timing=timing, detail=moment_eval(backend, vec, items))
    row["moment"]["summary"] = summarize(row["moment"]["detail"])
    row["latency"] = latency(backend, vec)
    print("moment   ", row["moment"]["summary"]["all"], "index s", round(timing["total"], 1), flush=True)

    vec, items, timing = build_index(backend, images, log=quiet)
    keys = [Path(i["path"]).stem for i in items]
    queries = [(k, "photo", text) for k, text in Q["images"].items()]
    row["image"] = dict(timing=timing, detail=eval_set(backend, vec, keys, queries))
    row["image"]["summary"] = metrics([d["rank"] for d in row["image"]["detail"]])
    print("image    ", row["image"]["summary"], flush=True)

    if DEVICE == "cuda":
        row["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    results["configs"].append(row)
    (RES / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


def sign_test(a, b):
    """Exact two-sided sign test on queries where only one of two systems is right at rank 1."""
    from math import comb
    only_a = sum(x["rank"] == 1 and y["rank"] != 1 for x, y in zip(a, b))
    only_b = sum(y["rank"] == 1 and x["rank"] != 1 for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return dict(only_first=only_a, only_second=only_b, p=p)


def main():
    random.seed(0)
    # Decode every file once so the first configuration is not penalised by a cold disk cache.
    for f in videos + reel + images:
        f.read_bytes()
    results = dict(
        env=dict(gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
                 torch=torch.__version__, python=platform.python_version(), os=platform.platform(),
                 torch_compile=False, dtype="bfloat16" if DEVICE == "cuda" else "float32"),
        data=dict(clips=len(videos), reel_seconds=TRUTH[-1]["end"], photos=len(images),
                  video_queries=len(VIDEO_Q)),
        configs=[])

    t = time.perf_counter()
    clip = Clipstral(448, 16)
    results["load_s_clipstral"] = time.perf_counter() - t
    clip.encode_text("warm up")
    build_index(clip, videos[:2], whole_clip=True, log=lambda *_: None)  # GPU warm-up, not recorded
    for size, frames in [(448, 16), (336, 16), (224, 16), (448, 8), (448, 4), (448, 1)]:
        run_config(clip.set(size, frames), results)
    results["encode_only_local"] = encode_only(clip)
    del clip
    torch.cuda.empty_cache()

    t = time.perf_counter()
    sig = Siglip2(16)
    results["load_s_siglip2"] = time.perf_counter() - t
    sig.encode_text("warm up")
    build_index(sig, videos[:2], whole_clip=True, log=lambda *_: None)
    for frames in (16, 8):
        run_config(sig.set(frames), results)

    by = {c["name"]: c for c in results["configs"]}
    a, b = by["clipstral-448px-16f"], by["siglip2-so400m-384px-16f-mean"]
    results["sign_tests_448x16_vs_siglip2x16"] = {k: sign_test(a[k]["detail"], b[k]["detail"])
                                                  for k in ("clip", "moment", "image")}
    (RES / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["# Local results", "", f"Machine: {results['env']['gpu']}, torch {results['env']['torch']}, "
             f"{results['env']['dtype']}, no torch.compile. Not comparable with the H200 figures in Mistral's report.", "",
             "| Config | Clip R@1 (66) | Clip R@5 | Moment hit@1 (64) | Moment hit@5 | Photo R@1 (36) | Multiling. R@1 (10) "
             "| Reel index s | of which decode / preprocess / GPU encode | Query p50 / p95 ms | Peak VRAM GB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in results["configs"]:
        k, m, p, x = c["clip"]["summary"]["all"], c["moment"]["summary"]["all"], c["image"]["summary"], c["moment"]["timing"]
        lines.append(f"| {c['name']} | {k['hit1']} ({k['r1']:.1f}%) | {k['r5']:.1f}% | {m['hit1']} ({m['r1']:.1f}%) "
                     f"| {m['r5']:.1f}% | {p['hit1']} ({p['r1']:.1f}%) | {c['multilingual']['summary']['hit1']} "
                     f"| {x['total']:.1f} | {x['decode']:.1f} / {x['preprocess']:.1f} / {x['encode']:.1f} "
                     f"| {c['latency']['total_p50']:.1f} / {c['latency']['total_p95']:.1f} | {c.get('peak_vram_gb', 0):.2f} |")
    lines += ["", f"Reel: {results['data']['reel_seconds']:.1f} s, {results['configs'][0]['moment']['timing']['items']} "
              "windows of 4 s, one every 2 s.",
              "", "Sign test, Clipstral 448/16 vs SigLIP2 16-frame mean (queries only one system got right at rank 1):", ""]
    for k, v in results["sign_tests_448x16_vs_siglip2x16"].items():
        lines.append(f"- {k}: Clipstral only {v['only_first']}, SigLIP2 only {v['only_second']}, p = {v['p']:.3f}")
    lines += ["", f"Encode-only, synthetic input, batch 1: {results['encode_only_local']}"]
    (RES / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
