# Results (all LOCAL: RTX 4060 Laptop 8 GB, Windows 11, torch 2.11.0+cu128, transformers 5.24.0, bf16, no torch.compile)

None of these numbers are comparable with Mistral's H200 charts or its 37-benchmark scores.

## 1. Retrieval quality (round 1)

| Config | Clip first / 66 | Moment first / 64 | Photo first / 36 | Other languages / 10 |
|---|---|---|---|---|
| clipstral-448px-16f | 66 | 64 | 36 | 10 |
| clipstral-336px-16f | 66 | 64 | 36 | 10 |
| clipstral-224px-16f | 66 | 64 | 36 | 10 |
| clipstral-448px-8f | 65 | 64 | 36 | 10 |
| clipstral-448px-4f | 65 | 64 | 36 | 10 |
| clipstral-448px-1f | 64 | 63 | 36 | 10 |
| siglip2-so400m-384px-16f-mean | 65 | 64 | 36 | 10 |
| siglip2-so400m-384px-8f-mean | 65 | 64 | 36 | 10 |

**The test saturated.** It cannot rank the full-quality settings. Sign test, Clipstral 448/16 vs SigLIP2 16f: one query differs, p = 1.0.
A 1-frame setting also scores high, so most of these queries can be answered from a single picture.

## 2. Indexing time and query latency

Reel: 327.7 s, 163 windows (4 s, every 2 s). Median of 3 timed passes after a warm-up pass. Files already cached by the OS.

| Config | Index s | Read video s | Prepare frames s | Model encode s | x faster than playback | Query p50 ms | Peak tensor memory GB |
|---|---|---|---|---|---|---|---|
| clipstral-448px-16f | 95.6 | 11.2 | 11.5 | 72.9 | 3.4 | 15.4 | 2.8 |
| clipstral-336px-16f | 59.3 | 11.0 | 9.7 | 38.6 | 5.5 | 15.5 | 2.7 |
| clipstral-224px-16f | 37.2 | 11.2 | 8.1 | 17.9 | 8.8 | 15.9 | 2.6 |
| clipstral-448px-8f | 44.0 | 6.0 | 4.4 | 33.5 | 7.4 | 15.7 | 2.6 |
| clipstral-448px-4f | 22.9 | 3.9 | 2.2 | 16.9 | 14.3 | 15.8 | 2.6 |
| clipstral-448px-1f | 8.4 | 2.8 | 0.6 | 5.0 | 39.0 | 14.8 | 2.5 |
| siglip2-so400m-384px-16f-mean | 113.0 | 12.2 | 9.1 | 91.6 | 2.9 | 18.9 | 2.6 |
| siglip2-so400m-384px-8f-mean | 56.8 | 6.6 | 4.3 | 46.0 | 5.8 | 19.5 | 2.5 |

- Stage columns are separate medians, so they need not add up exactly to the total.
- Query latency = tokenize + text encode + NumPy ranking over 163 items, model already loaded. No model load, clip cutting or UI time. In the round 1 pass the same measurement was about 3-5 ms higher for Clipstral, so do not read small latency gaps as real.
- Memory is PyTorch's peak allocated tensors, not total GPU memory in use.
- Model load in round 1: Clipstral 15.7 s, SigLIP2 14.2 s (single measurement each).
- Clipstral and SigLIP2 run at different resolutions (448 vs 384), each as configured here.
- Synthetic-input, encode-only, batch 1, 448 px (round 1, GPU contention not ruled out): image 46 ms, 16-frame video 844 ms. This copies part of the report's protocol but without torch.compile, on a different GPU and OS.

## 3. Motion direction (round 2, designed AFTER round 1 saturated)

Two captions that differ only in direction; the same frames played forward and reversed. Ignoring order gives exactly 50%. A tie counts as half.

| Config | Real footage / 10 | Synthetic zoom / 72 | Synthetic pan / 72 | All / 154 | Pairs right both ways / 77 |
|---|---|---|---|---|---|
| clipstral-448px-16f | 5 | 34.5 | 36 | 75.5 | 0 |
| clipstral-448px-8f | 5 | 36 | 36 | 77 | 1 |
| clipstral-448px-4f | 5 | 36 | 36 | 77 | 0 |
| siglip2-so400m-384px-16f-mean | 5 | 36 | 36 | 77 | 0 |

- Frame order does change the Clipstral vector: forward vs reversed cosine was 0.988-0.998 on three clips checked (a different clip: 0.19-0.37; same input twice: 1.000000). All weights loaded. transformers 5.23.0 gave the same values as 5.24.0.
- Paired check (did the preference move toward the correct caption when order flipped?): over all 77 pairs at 16 frames it moved the right way 26 times, the wrong way 44, unchanged 7 (nominal two-sided p = 0.04, one of many comparisons, with very small shifts). No evidence of useful direction sense in this test.
- Limits: 5 real clips; zoom and pan are made by cropping photos; the text encoder may itself barely separate the two captions, and this test cannot tell the two causes apart. It says nothing about other motion tasks such as action recognition.

## Test conditions

- Other sessions were using this computer. One early run crashed and another failed with Windows error 'paging file is too small'; timing passes polluted by other CPU load were discarded.
- Round 1 timing columns (round1_table.md) are superseded by section 2. Retrieval scores do not depend on speed.
- Queries were written from contact sheets before any model ran. The moment test excludes c28 (its reel excerpt does not show what its queries describe), decided before scoring.
