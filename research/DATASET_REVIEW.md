# Dataset Review

| Dataset | Source | Format / SR | Labels | Licence / access | Quality & limitations | Suitability |
|---|---|---|---|---|---|---|
| Watkins Marine Mammal Sound Database | WHOI / New Bedford Whaling Museum (Sayigh et al. 2016, doi:10.1121/2.0000358) | WAV clips from master tapes, variable SR | Species (professionally identified), location/date metadata | Free personal/academic use; credit required; **commercial use prohibited** | 7 decades of equipment; heterogeneous quality/SR; species labels, not call-type labels | Primary real corpus. Call-type task needs annotations or whistle-contour subsets |
| Bottlenose trawling-interaction dataset (Di Nardo et al. 2023, doi:10.1038/s41597-023-02547-8) | Scientific Data / repository | WAV 192 kHz, 16-bit | Whistles, clicks, pulse sounds | Per repository (check before use) | Hydrophone −5 dB at 30–40 kHz; trawling context (vessel noise present) | Good call-type candidate at full SR |
| NOAA / DOSITS resources | NOAA Fisheries / Duke | Various | Various | Per item | Educational materials vary in annotation depth | Pipeline bring-up, external test candidates |
| **Bundled simulated benchmark** (`datasets/synthetic.py`) | This project | Generated WAV-equivalent arrays, 22.05 kHz | whistle/click/burst_pulse/ambient_noise | Project code | **Not recordings.** Physiologically inspired parameters only | Pipeline validation ONLY; never mixed with real data |
