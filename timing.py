"""Timing-only rerun: index the reel three times per config and measure query latency; report medians.

Usage: python timing.py clipstral   then   python timing.py siglip2   (separate processes keep memory low)
"""
import json, os, statistics as st, subprocess, sys, time
from pathlib import Path
import torch
from engine import Clipstral, Siglip2, build_index, media_files
from evaluate import latency, encode_only

reel, videos = media_files("media/reel"), media_files("media/videos")
quiet = lambda *_: None
group = sys.argv[1]
target = Path(f"results/timing_{group}.json")
out = {"configs": []}

def other_gpu_pids():
    """PIDs on the GPU other than this process (desktop processes show up here too)."""
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    return sorted(line for line in q.splitlines() if "python" in line.lower() and not line.startswith(f"{os.getpid()},"))

def measure(backend):
    build_index(backend, reel, log=quiet)  # warm-up pass, discarded
    torch.cuda.reset_peak_memory_stats()
    runs, vec, seen = [], None, []
    for _ in range(3):
        seen += other_gpu_pids()
        vec, _, t = build_index(backend, reel, log=quiet)
        runs.append(t)
    row = {k: st.median(r[k] for r in runs) for k in ("total", "decode", "preprocess", "encode")}
    row.update(name=backend.name, items=runs[0]["items"], totals=[r["total"] for r in runs],
               peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9, latency=latency(backend, vec))
    row["other_python_on_gpu"] = sorted(set(seen + other_gpu_pids()))
    out["configs"].append(row)
    target.write_text(json.dumps(out, indent=1))
    print(row["name"], {k: round(v, 1) for k, v in row.items() if k in ("total", "decode", "preprocess", "encode", "peak_vram_gb")},
          "p50", round(row["latency"]["total_p50"], 1), "runs", [round(x, 1) for x in row["totals"]], flush=True)

if group == "clipstral":
    model = Clipstral(448, 16); model.encode_text("warm up")
    for size, frames in [(448, 16), (336, 16), (224, 16), (448, 8), (448, 4), (448, 1)]:
        measure(model.set(size, frames))
    out["encode_only_local"] = encode_only(model)
    print("encode_only", out["encode_only_local"])
else:
    model = Siglip2(16); model.encode_text("warm up")
    for frames in (16, 8):
        measure(model.set(frames))
target.write_text(json.dumps(out, indent=1))
