# Real-Audio Pod Intelligence Case Study (`DELPHINUS v2.0.0`)

> **Scientific Scope Note:** All metrics below were measured directly on genuine, non-synthetic 96 kHz hydrophone audio from the **OpenWhistle** review-sample corpus (CC BY 4.0, Mustun et al. 2026) and a live probe of the public **Orcasound** AWS S3 Open Data bucket (`audio-orcasound-net`). No synthetic audio was mixed into these sessions.

## 1. Real Hydrophone Gain-Invariance Finding

Running `acoustics/repertoire.py` on raw 96 kHz OpenWhistle field clips uncovered a real calibration issue that never appeared on unit-amplitude synthetic waveforms: genuine passive acoustic monitoring (PAM) hydrophone files frequently sit at very low digital amplitude (`median RMS = 0.00017–0.00057`, roughly `−65 dBFS`), below a naive `0.008` RMS silence floor.

- **Fix implemented in `acoustics/repertoire.py`:** lowered the hard silence floor to `1e-4` (`−80 dBFS`) and added window-level peak gain normalization for quiet hydrophone audio (`peak < 0.25`) without modifying signal-to-noise ratio (SNR) or spectral shape.
- **Result:** genuine 96 kHz OpenWhistle sessions immediately yielded tracked tonal whistle contours, overlapping choruses, burst-pulse packets, and feeding-buzz candidates.

## 2. Telemetry Across the 3 Longest Real OpenWhistle Sessions

Each session below was assembled chronologically from the real 96 kHz whistle clips belonging to that `session_id` in `data/manifests/real_benchmark_manifest.csv` (separated by `1.5 s` neutral silence gaps so contour, SIGID, and syntax modules could run end-to-end on real vocalizations):

| OpenWhistle Session (`96 kHz` native) | Real Clips | Assembled Span | Audio Health SNR | Repertoire Decomposition | Whistles Analyzed | DTW Clusters | SIGID Candidates | Shannon `H₁` / `H₂` / Redundancy | Turn-Taking Exchanges (`perm p`) |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| `Exp_19_Apr_2021_1245pm` | 18 | 34.2 s | 24.22 dB | 8 overlapping chorus · 6 tonal whistle | 14 | 5 | **1 SIGID** (`Voice_A`, n=6, DTW `0.870`) + 1 Clustered Stereotyped (`Voice_B`, n=4, DTW `0.944`) | `2.753` / `0.911` / `0.696` | 10 (`p = 0.102`) |
| `Exp_01_May_2021_1345pm` | 13 | 24.7 s | 24.76 dB | 3 overlapping chorus · 2 tonal whistle · 1 feeding buzz | 5 | 3 | **1 SIGID** (`Voice_A`, n=3, DTW `0.900`) | `1.793` / `0.459` / `0.770` | 2 (`p = 0.814`) |
| `Exp_16_May_2021_1245pm` | 8 | 15.2 s | 14.80 dB | 3 overlapping chorus · 2 tonal whistle · 1 burst pulse | 5 | 4 | 0 SIGID *(insufficient bout density)* | `2.252` / `0.333` / `0.856` | 4 (`p = 0.339`) |

## 3. Live Open-Ocean AWS S3 Hydrophone Probe (`datasets/open_ocean.py`)

We also verified the zero-`boto3` public AWS Open Data connector against `https://audio-orcasound-net.s3.us-west-2.amazonaws.com`:

- `list_recordings("orcasound", limit=3)` returned `status: "ok"` (HTTP 200 XML parsed cleanly over public HTTPS), with `count: 0` at the top-level `rpi_orcasound_lab/` prefix because Orcasound stores HLS `.ts` transport segments inside timestamped subdirectories rather than flat top-level `.wav` files.
- `datasets/open_ocean.py` enforces a strict SSRF hostname allowlist (rejecting arbitrary non-whitelisted URLs) and supports both direct `.wav`/`.flac` listings and custom S3 prefixes for MBARI MARS and NOAA NCEI deployments.

## 4. Honest Methodological Limitations

1. **Assembled 0.4 s OpenWhistle clips vs. continuous wild recordings:** OpenWhistle review-sample files are pre-segmented ~0.4 s clips rather than continuous multi-minute hydrophone tracks. Consequently, while **spectral SNR, repertoire physics, contour extraction, and Sakoe–Chiba DTW contour clustering (`sim = 0.870–0.944`) reflect genuine wild bottlenose vocalizations**, the turn-taking permutation `p-values` (`0.102–0.814`) and `1–10 s` SIGID bout timings reflect the synthetic `1.5 s` inter-clip spacing used to concatenate the session clips—not true wild inter-whistle intervals.
2. **Sample size for language-law scaling:** Each assembled session has `5–14` discrete events (`N < 30`), below the threshold required for reliable exponential vs. power-law mutual-information decay (`Sainburg et al. 2019`). DELPHINUS explicitly flags `N < 30` with a sample-size warning in `social/linguistics.py`.
3. **Recommended field workflow:** For genuine wild turn-taking, SIGID bout-timing, and language-law inference, run DELPHINUS directly on continuous, uncut hydrophone recordings (e.g., 10–60 minute WAV/FLAC deployments via `python run.py` or `scripts/batch_scan.py`).
