# Local results

Machine: NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.11.0+cu128, bfloat16, no torch.compile. Not comparable with the H200 figures in Mistral's report.

| Config | Clip R@1 (66) | Clip R@5 | Moment hit@1 (64) | Moment hit@5 | Photo R@1 (36) | Multiling. R@1 (10) | Reel index s | of which decode / preprocess / GPU encode | Query p50 / p95 ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| clipstral-448px-16f | 66 (100.0%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 99.8 | 15.3 / 12.0 / 72.5 | 19.4 / 28.0 | 3.02 |
| clipstral-336px-16f | 66 (100.0%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 66.3 | 15.9 / 11.8 / 38.6 | 19.6 / 28.3 | 2.79 |
| clipstral-224px-16f | 66 (100.0%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 41.3 | 13.4 / 9.9 / 17.9 | 19.5 / 26.0 | 2.62 |
| clipstral-448px-8f | 65 (98.5%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 48.3 | 8.9 / 5.7 / 33.6 | 20.5 / 29.0 | 2.76 |
| clipstral-448px-4f | 65 (98.5%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 26.1 | 5.4 / 3.5 / 17.2 | 18.9 / 30.7 | 2.62 |
| clipstral-448px-1f | 64 (97.0%) | 100.0% | 63 (98.4%) | 100.0% | 36 (100.0%) | 10 | 10.4 | 3.5 / 0.7 / 6.2 | 19.8 / 27.6 | 2.53 |
| siglip2-so400m-384px-16f-mean | 65 (98.5%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 118.3 | 16.5 / 10.1 / 91.6 | 23.4 / 35.0 | 2.63 |
| siglip2-so400m-384px-8f-mean | 65 (98.5%) | 100.0% | 64 (100.0%) | 100.0% | 36 (100.0%) | 10 | 61.0 | 9.1 / 5.7 / 46.2 | 19.1 / 26.8 | 2.47 |

Reel: 327.7 s, 163 windows of 4 s, one every 2 s.

Sign test, Clipstral 448/16 vs SigLIP2 16-frame mean (queries only one system got right at rank 1):

- clip: Clipstral only 1, SigLIP2 only 0, p = 1.000
- moment: Clipstral only 0, SigLIP2 only 0, p = 1.000
- image: Clipstral only 0, SigLIP2 only 0, p = 1.000

Encode-only, synthetic input, batch 1: {'image_ms_p50': 46.381549997022375, 'video16_ms_p50': 844.2564500001026}
