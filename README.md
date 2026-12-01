# Moment search with Mistral Multimodal Embed (Clipstral)

Index a folder of videos and photos, then find matching moments with a sentence. Runs on your own computer.

## What you need

| | Tested here | Notes |
|---|---|---|
| OS | Windows 11 | Not tested on Linux or macOS by us |
| Python | 3.13.14 | The model card lists 3.13 |
| GPU | RTX 4060 Laptop, 8 GB | The model card says CPU (float32) also works; we did not test CPU |
| Libraries | torch 2.11.0+cu128, transformers 5.24.0 | The model card lists transformers 4.57, 5.8, 5.18 and 5.23. 5.24.0 ran here but is not on that list |
| Disk | About 2.5 GB for Clipstral | The optional SigLIP2 baseline is a second download of several GB |
| ffmpeg | On PATH | Used by the web UI and the reel builder |

VRAM figures from our runs are in `results/RESULTS.md`. Mistral publishes no minimum VRAM figure.

## Install (PowerShell)

```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```
```powershell
pip install -r requirements.txt
```

We ran the tests in an existing Python 3.13 install with these torch, torchvision, transformers,
accelerate and av versions. We did not repeat the install in a fresh virtual environment.

The weights download on first use. The repository is not gated, so no token is needed.

## Use it

Put videos (`mp4 webm ogv mkv mov avi`) and photos (`jpg png webp`) in a folder.

```powershell
python search.py index media\reel --out index
```
```powershell
python search.py query "a blacksmith hammering hot steel" --index index
```
```powershell
python app.py --index index
```

Then open http://127.0.0.1:7861.

Index options: `--size` (longer side in pixels, default 448), `--frames` (per window, default 16),
`--window` (seconds, default 4) and `--stride` (seconds, default 2).

## How it works

1. Each video is cut into overlapping windows (4 s long, one every 2 s).
2. Evenly spaced frames from each window go through Clipstral's video encoder. Result: one 1024-number vector.
3. A photo becomes one vector in the same space.
4. Your sentence becomes a vector too. Windows are ranked by dot product (the vectors have length 1).
5. A hit hides lower-ranked windows of the same file that overlap it.

The index is two files: `vectors.npy` and `index.json`. Search is a plain NumPy matrix product,
which suits a small collection. We have not tested large collections or a vector database.

## Checked on this machine

- `search.py index media\reel` made 163 items. The query "a blacksmith hammering hot steel" returned 48-52 s first
  (true segment 48.1-58.1 s). "someone shaping clay by hand" returned 144-148 s first (true segment 138.0-147.9 s).
- "a giraffe eating leaves" is not in the reel. It still returned results, with a top score of 0.129.
- Web UI on the reel: the lava query put the lava clip in the top two results. On a photo index, two queries ranked the
  expected photo first.
- **The web UI was slower than the command line:** it reported 533 ms and 1119 ms for first searches and 127 ms for a
  following one, against 15-21 ms from the command line. We did not find the cause.

- **Fixed during video recording:** the first web UI used one Gradio video and image slot per result, and the page stopped
  responding after a search (seen in the Claude browser pane and in headless Chrome). `app.py` now returns one HTML block of
  `<video>` and `<img>` tags; it stayed responsive through repeated searches and reported 133-139 ms per query. The earlier
  533 and 1119 ms figures came from the old version. We did not trace why the old one froze.

Full numbers: `results/RESULTS.md`.

## Limits

- A hit is a 4-second window, not a frame-exact start and end.
- The search always returns something, even when nothing in your folder matches. There is no tested score cut-off.
- Scores are cosine similarities. They are not probabilities, and they are not comparable between models.
- No audio is used. Mistral says documents, OCR-heavy content and code are out of scope.
- Mistral says video training used clips up to about one minute. This demo handles longer files by windowing them.

## Two Windows traps we hit

1. **Spell the model ID one way.** The model card's snippet uses `mistralai/mistral-multimodal-embed-1B`;
   the Hugging Face API reports `mistralai/Mistral-Multimodal-Embed-1B`. After running the lowercase snippet,
   loading the capitalised ID from the same cache failed with
   `ModuleNotFoundError: No module named 'transformers_modules.mistralai.Mistral_hyphen_Multimodal_...'`.
   Likely cause: Windows folder names ignore case but Python imports do not. Deleting
   `<HF_HOME>\modules\transformers_modules\mistralai` and using one spelling is our fix.
2. **`paging file is too small`** at import time means Windows ran out of commit memory.
   On our machine another GPU job was holding about 14 GB at that moment.

## Remote code

The model needs `trust_remote_code=True`, which runs Python files from the model repository.
`engine.py` pins revision `4d0e936674cff0439f1727058fcf98fc15066090`. We searched that revision's
Python files for subprocess, eval/exec, sockets, URL requests and pickle and found no matches.
That is a text search, not a security audit.

## Reproduce the benchmark

`media/` is not meant to be redistributed from here. Rebuild it from the Wikimedia Commons pages listed in
`sources_videos.json` and `sources_images.json` (author and licence are recorded for every file).
`fetch_candidates.py` and `fetch_images.py` are the scripts we used. Commons search results change over time,
so a later run can return different files; use the page links for an exact copy.
We removed three downloaded clips by eye because they did not show their search subject
(c00, c04, c07). Queries in `queries.json` were written before any model saw the media.

```powershell
python make_reel.py
```
```powershell
python evaluate.py
```

## Licences

- Clipstral weights and inference code: Apache 2.0 (LICENSE file in both the Hugging Face and GitHub repositories).
- The technical report is listed on alphaXiv as CC BY 4.0.
- Test media: various CC0, public domain, CC BY and CC BY-SA licences. Credit the authors if you show the clips.
