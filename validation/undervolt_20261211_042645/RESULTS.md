# Undervolt / fan-curve retest - 11 December 2026

Full HD 1920x1080, tolerances 0/8/16/24, batch 8. Software thermal policy unchanged: pause 82 C, resume 76 C, emergency 87 C. Hardware adjustments were made by the user; this test changed no voltage, clock, fan or device limits. Tests ran in isolated validation directories.

| Metric | Previous | Retest |
|---|---:|---:|
| Fixed-seed 1,000-frame search FPS | 155.42 | 148.53 |
| 1,000-frame engine total wall | 7.224 s | 7.557 s |
| Loaded clock in short run | 1860 MHz | 1695 MHz |
| Five-minute confirmed frames | 21004 | 24136 |
| Five-minute effective search FPS | 70.17 | 80.64 |
| Thermal cooldown time | 173.156 s | 149.767 s |
| Sustained maximum temperature | 82 C | 82 C |
| Sustained peak observed power | 101.31 W | 98.03 W |

Sustained throughput improved **14.9%**, while the short fixed-seed throughput fell **4.4%** with the lower loaded clock. The final sustained run still spent **49.9%** of wall time in cooldown. It completed successfully with valid SQLite integrity and balanced confirmed/skipped/inflight accounting.

The fixed-seed retest reproduced all **955 histogram bins and 81 record geometry / original RGB-hash results exactly**. No computation disagreement was detected. Both runs ended with **zero used and reserved CuPy pool bytes** after cleanup.

The observer-only retest measured **306.95 FPS**. This excludes SQLite/archive work and must not be compared directly to complete-engine rates.

Fan telemetry was sampled from approximately 58.1 to 300.1 seconds of the sustained run: driver-reported 96-101%, mean 99.2% (approximately full fan speed). Full engine temperature/power/clock ranges are retained in comparison.json; sampled telemetry is in telemetry.csv.

This is evidence for this five-minute ImgReborn workload, not an hours/day stability certification. Ambient conditions and initial temperatures were not controlled; the sustained runs used independent seeds. The fixed-seed short comparisons used the same seed 321321 and reproduced exact outputs.
