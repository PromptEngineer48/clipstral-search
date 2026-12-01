"""Write results/timing_final.json and results/RESULTS.md from the saved run outputs."""
import ast
import json
import re
from pathlib import Path

rows = {}
for line in Path("results/round2_run.log").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(clipstral-\S+) (\{'total'.*?\}) p50 ([\d.]+) runs (\[.*\])", line)
    if m:
        rows[m[1]] = dict(ast.literal_eval(m[2]), p50=float(m[3]), runs=ast.literal_eval(m[4]))
for c in json.loads(Path("results/timing_siglip2.json").read_text())["configs"]:
    rows[c["name"]] = dict({k: c[k] for k in ("total", "decode", "preprocess", "encode", "peak_vram_gb")},
                           p50=c["latency"]["total_p50"], runs=c["totals"])
assert len(rows) == 8, list(rows)
Path("results/timing_final.json").write_text(json.dumps(dict(
    note="Clipstral rows are parsed from results/round2_run.log: that process was stopped later, during SigLIP2, "
         "before it wrote JSON. SigLIP2 rows come from results/timing_siglip2.json.", rows=rows), indent=1))

q = json.loads(Path("results/round1_quality.json").read_text(encoding="utf-8"))
motion = {r["name"]: r["summary"] for r in json.loads(Path("results/motion.json").read_text())}
L = ["# Results (all LOCAL: RTX 4060 Laptop 8 GB, Windows 11, torch 2.11.0+cu128, transformers 5.24.0, bf16, no torch.compile)",
     "", "None of these numbers are comparable with Mistral's H200 charts or its 37-benchmark scores.", "",
     "## 1. Retrieval quality (round 1)", "",
     "| Config | Clip first / 66 | Moment first / 64 | Photo first / 36 | Other languages / 10 |", "|---|---|---|---|---|"]
for c in q["configs"]:
    L.append(f"| {c['name']} | {c['clip']['summary']['all']['hit1']} | {c['moment']['summary']['all']['hit1']} "
             f"| {c['image']['summary']['hit1']} | {c['multilingual']['summary']['hit1']} |")
L += ["", "**The test saturated.** It cannot rank the full-quality settings. Sign test, Clipstral 448/16 vs SigLIP2 16f: one query differs, p = 1.0.",
      "A 1-frame setting also scores high, so most of these queries can be answered from a single picture.", "",
      "## 2. Indexing time and query latency", "",
      "Reel: 327.7 s, 163 windows (4 s, every 2 s). Median of 3 timed passes after a warm-up pass. Files already cached by the OS.", "",
      "| Config | Index s | Read video s | Prepare frames s | Model encode s | x faster than playback | Query p50 ms | Peak tensor memory GB |",
      "|---|---|---|---|---|---|---|---|"]
for n, r in rows.items():
    L.append(f"| {n} | {r['total']:.1f} | {r['decode']:.1f} | {r['preprocess']:.1f} | {r['encode']:.1f} "
             f"| {327.7 / r['total']:.1f} | {r['p50']:.1f} | {r['peak_vram_gb']:.1f} |")
L += ["",
      "- Stage columns are separate medians, so they need not add up exactly to the total.",
      "- Query latency = tokenize + text encode + NumPy ranking over 163 items, model already loaded. No model load, clip cutting or UI time. "
      "In the round 1 pass the same measurement was about 3-5 ms higher for Clipstral, so do not read small latency gaps as real.",
      "- Memory is PyTorch's peak allocated tensors, not total GPU memory in use.",
      "- Model load in round 1: Clipstral 15.7 s, SigLIP2 14.2 s (single measurement each).",
      "- Clipstral and SigLIP2 run at different resolutions (448 vs 384), each as configured here.",
      "- Synthetic-input, encode-only, batch 1, 448 px (round 1, GPU contention not ruled out): image 46 ms, 16-frame video 844 ms. "
      "This copies part of the report's protocol but without torch.compile, on a different GPU and OS.", "",
      "## 3. Motion direction (round 2, designed AFTER round 1 saturated)", "",
      "Two captions that differ only in direction; the same frames played forward and reversed. Ignoring order gives exactly 50%. A tie counts as half.", "",
      "| Config | Real footage / 10 | Synthetic zoom / 72 | Synthetic pan / 72 | All / 154 | Pairs right both ways / 77 |",
      "|---|---|---|---|---|---|"]
for n, s in motion.items():
    L.append(f"| {n} | {s['real']['correct']:g} | {s['zoom']['correct']:g} | {s['pan']['correct']:g} "
             f"| {s['all']['correct']:g} | {s['all']['pairs_both_right']} |")
L += ["",
      "- Frame order does change the Clipstral vector: forward vs reversed cosine was 0.988-0.998 on three clips checked "
      "(a different clip: 0.19-0.37; same input twice: 1.000000). All weights loaded. transformers 5.23.0 gave the same values as 5.24.0.",
      "- Paired check (did the preference move toward the correct caption when order flipped?): over all 77 pairs at 16 frames it moved the right way "
      "26 times, the wrong way 44, unchanged 7 (nominal two-sided p = 0.04, one of many comparisons, with very small shifts). "
      "No evidence of useful direction sense in this test.",
      "- Limits: 5 real clips; zoom and pan are made by cropping photos; the text encoder may itself barely separate the two captions, "
      "and this test cannot tell the two causes apart. It says nothing about other motion tasks such as action recognition.", "",
      "## Test conditions", "",
      "- Other sessions were using this computer. One early run crashed and another failed with Windows error 'paging file is too small'; "
      "timing passes polluted by other CPU load were discarded.",
      "- Round 1 timing columns (round1_table.md) are superseded by section 2. Retrieval scores do not depend on speed.",
      "- Queries were written from contact sheets before any model ran. The moment test excludes c28 (its reel excerpt does not show "
      "what its queries describe), decided before scoring."]
Path("results/RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[14:30]))
