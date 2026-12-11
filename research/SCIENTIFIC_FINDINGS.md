# Scientific Findings (established)

1. **Call-type taxonomy.** Odontocete sounds are conventionally whistles
   (tonal FM/CW), burst-pulse sounds (rapid pulse series), and clicks
   (µs-scale broadband pulses in trains); they form a graded continuum, not
   hard classes (P2, P3).
2. **Frequency ranges.** Whistle fundamentals ~0.3–39 kHz; clicks peak
   20–150 kHz (bottlenose on-axis bimodal 60–90 / 110–140 kHz); burst pulses
   a few kHz to >150 kHz (P3, P9).
3. **Sampling rate trade-off.** 48 kHz recovers ~95–98% of free-ranging
   bottlenose click detections; 24 kHz loses 12–30% (helped by off-axis
   low-frequency energy). NBHF species need much higher rates (P10).
4. **Single-call species ID is weak; event-level aggregation works.**
   BANTER: 43–49% per call type → 84% per event (5 species) (P4).
5. **Spectrogram config matters.** On Watkins, 512×256 Hann(1024) +
   time-roll + single channel was best; multi-channel did not help (P5).
6. **Representation drives cross-site robustness.** Mel+PCEN with a shallow
   CNN generalised best across sites and beat ResNet at small N (P6).
7. **DNN detectors generalise** across years/regions with far lower false
   positives than traditional detectors (P7) — when evaluated honestly
   (grouped splits).
8. **No pretrained general-audio model identifies dolphins.** YAMNet,
   PANNs, BEATs, AST, CLAP are AudioSet/web-trained; BirdNET is birds.
   Fine-tuning on real underwater data is mandatory.
