# Dataset Card — Dolphin Acoustic Data in This Repository

## Bundled (simulated benchmark)
- **Source:** `datasets/synthetic.py` (project-generated).
- **Contents:** 240 clips (60/class), 2.0 s, 22,050 Hz; classes whistle,
  click, burst_pulse, ambient_noise; 6 simulated sessions.
- **Status:** synthetic signals for pipeline validation and controlled
  ablation ONLY. Not recordings; never mixed with real data.

## Real benchmark used (OpenWhistle, CC BY 4.0)
- **Source:** OpenWhistle review-sample via `scripts/fetch_openwhistle.py`;
  manifest at `data/manifests/real_benchmark_manifest.csv` (clips gitignored).
- **Contents:** 480 clips, 189 sessions, 96 kHz native, whistle vs noise;
  session-grouped 5-fold CV. Results in `research/RESULTS_TABLE.md`.
- **Status:** the real-data benchmark — reported separately from the
  simulated suite above, never mixed.

## Other real-data sources (ingestion supported, not bundled)
| Source | Citation / DOI | Access |
|---|---|---|
| Watkins Marine Mammal Sound Database | Sayigh et al. 2016, doi:10.1121/2.0000358 | Academic/personal; credit required; commercial prohibited; ~15k clips, >60 spp., 148+ tapes in Frey subset |
| OpenWhistle (bottlenose, longitudinal) | Mustun et al. 2026, arXiv:2609.34839 | HF `dolphinteam/neurips26-openwhistle` (check card licence); ~180k whistles, 114 h, 5 individuals, 8,354 expert-annotated |
| DCLDE 2022 Oahu (HICEAS towed array) | doi:10.25921/e12p-gj65 | Google Cloud Public Datasets; ~4 TB FLAC — adapter only |
| Bottlenose trawling corpus | Di Nardo et al. 2023, doi:10.1038/s41597-023-02547-8 | Scientific Data repository; 192 kHz WAV |

## Provenance & grouping
Manifest fields: path, species, session_id, tape_id, recording_date,
call_type, native_sr, nyquist_hz, nyquist_truncated, md5, provenance.
Watkins session = species + YYTTT tape prefix (Frey 2026 method).

## Reference keys
Canonical registry: `research/references.json` → `openwhistle2026`,
`sayigh2016`, `dclde2022`, `dinardo2023`, `frey2026`. Datasheet standard:
`gebru2021`.

## Limitations & ethics
Archive labels are folder-level species (not re-verified); call-type
labels require detectors/expert annotation. Historical recordings may
include contexts (e.g. vessel interaction) needing care in reuse.
Conservation note: passive listening only; no new field collection implied.
