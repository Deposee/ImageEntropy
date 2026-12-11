# Phase 3 measured results — 11 December 2026

Destination: `Z:\EntropyProj`; NVIDIA GeForce RTX 2070 SUPER, 8,192 MiB, driver 617.24. Measurements are local observations, not hardware-independent guarantees. There was no competing benchmark workload on the GPU. Thermal monitoring remained enabled.

## Baseline preservation

The Phase 2 baseline was freshly measured on Z before implementation, rather than reusing the historical C-drive numbers. `baseline/phase2_before_geometry/` preserves its source. A final SHA-256 comparison of 20 preserved baseline files found **zero changes** to those existing files. Phase 3 adds its own entry point, observer, kernels and storage tables. Historical archives and the original 2021–2023 work were not migrated again or pruned.

## Before/after performance

Full HD 1920x1080, tolerances 0/8/16/24, seed 321321. Persistent comparisons use 1,000 frames and batch 8 on Z. Observer-only measurements exclude SQLite/archive I/O and have their own scope; they are not substituted for complete-engine performance.

| Workload | Phase 2 baseline | Final Phase 3 |
|---|---:|---:|
| Four-tolerance observer throughput | 205.58 FPS | 173.63 FPS |
| Complete 1,000-frame session, including initialization | 14.798 s | 9.303 s |
| Complete-session throughput | 67.58 FPS | 107.49 FPS |
| Phase 3 search/checkpoint interval, excluding initialization | — | 8.628 s / 115.90 FPS |
| Eligible components fully measured in those frames | Size winners only for detailed inspection | 10,657 |
| Observer summary/packet host transfers per frame | 4 | 2 |

The expanded observer is about 15.5% slower than the older limited observer, while the complete session is about 1.59x faster. This is a before/after system comparison: measurement coverage, aggregate work and storage policy changed. In particular, scientific records are now metadata-first instead of automatically writing specimen files. These figures do not imply that geometry itself is free or faster than doing less work.

Final observer-only profile, totals across 1,000 frames:

| GPU stage | Total milliseconds |
|---|---:|
| RGB generation | 109.807 |
| Connectivity/labeling | 849.353 |
| Eligible-root compaction | 415.737 |
| Fused geometry features | 181.294 |
| Packet packing | 15.577 |
| Axial line-distribution scan | 3,556.187 |

CPU shape descriptors took 0.292 s in that observer benchmark. Total wall time was 5.759 s; CUDA-event stages and wall/synchronization counters are different measurement views and must not be added indiscriminately. The complete persistent run spent 0.946 s in aggregation, 0.357 s in CPU geometry and 0.576 s in database commits. Its temperature range was 77–79 C, SM clock 1,845 MHz, and it had zero thermal pause time.

Profiling changed the implementation materially. On the same earlier 100-frame sample (1,071 eligible components), the first prototype reached 79.89 FPS with five transfers/frame. Replacing per-run global maximum updates with row/column-local maxima reached 165.74 FPS. Merging compact packets across tolerances then reached 172.58 FPS and two transfers/frame. Source controls and JSON measurements are saved under `validation/phase3_optimization/`. The line scan is still the dominant kernel and is the next optimization target.

Evidence: `benchmarks/components_1796949162.json`, `benchmarks/phase3_final.json`, `validation/phase3_verified_release.log`, and the read-only accounting audits. Earlier release runs were also measured at 175.92 observer FPS and 116.47 checkpointed-search FPS; the table uses the exact final implementation and keeps clock scopes explicit.

## Validation

`validate_phase3.py` passed:

- 120 geometric fixtures: all 19 fixed tetrominoes mapped to five free classes with orientation multiplicities 1,2,4,4,8; all 63 fixed pentomino orientations; representative sizes 6–8; disks, rings, crosses, squares/rectangles, staircase lines, symmetry/repetition controls and image boundaries.
- Exact GPU area, box, centroid, perimeter, boundary count, integer-derived covariance, colour extrema/variance and available holes agree with an independent CPU calculation.
- Photograph, independent noise and blank-image controls at tolerances 0/24/64: all eligible roots and 29 component descriptor sets agree with CPU references. Fixtures are isolated from discovery statistics and artwork.
- Forced capacity-two overflow: all 64 eligible 2x2 components evaluated exactly once; aggregate counts agree.
- Two distinct area-four components both measured, with distinct canonical identities. Disconnected diagonal/ring outlines are not falsely grouped by four-neighbor detection.
- Uniform 64x64 image: all 4,096 pixels measured, exact uniformity/zero variance, advanced analysis explicitly missing above configured point limits.
- Edge-tolerance-seven colour-drift controls: whole-component ranges seven and 49 despite identical maximum joining-edge difference seven.
- Corrected size-tail bound is monotone across sizes 4..64 for tolerances 0/8/16/24/64/255; fixed two-pixel colour-range probability agrees with the existing exact edge-probability calculation.
- Synthetic art admission rejected; ordinary aggregates and historical-file preservation checked.

`validate_phase3_runtime.py` passed on the final installed implementation:

- 64 actual random 32x32/tolerance-64 frames, permissive curation, exactly two retained clean originals and 34 metadata records. Raw hashes match; original/context/nearest-neighbor/scientific exports are correct. No automatic per-component crop/mask/debug files.
- 300-frame frozen calibration and 16-frame held-out evaluation. Cohort seed reuse is rejected; empirical frequency estimates are explicitly qualified. Calibration produces no art or discovery records.
- Protected originals repaired both from uncommitted intents and from committed rows with missing files. Committed RGB hash corruption rejected. Unknown orphan PNG preserved and reported. Protected content survives an undersized art budget.
- Tiny total storage budget pauses before generation with zero confirmed frames.
- Actual killed process and resume: four unconfirmed reserved indices explicitly skipped; subsequent seven frames continue without repeated indices. The separate intent test also verifies skip accounting.
- Stale telemetry, a terminated monitor thread and thermal preflight are rejected/blocked as appropriate before generation. Thermal preflight respects a deadline.
- Existing Phase 2 context pixels match deterministic reconstruction and clean original export. Historical data is not rewritten.

Results are in `validation/phase3_geometry.json`, `validation/phase3_runtime.json` and their final logs. The safety result object summarizes stale/thermal checks; the dead-thread assertion also runs in the test source.

## Storage and progressively longer operation

The earlier complete 1,000-frame Phase 3 run retained 44 scientific/geometric metadata records and 946 histogram rows for 10,657 eligible component observations. After SQLite checkpoint/truncation it occupied **660,154 bytes in six files**, with **zero PNGs** under default art criteria. The old baseline occupied 153,709 bytes in 42 files, including its leader sheet and specimen context PNGs. Phase 3 metadata is richer and larger; it substantially reduces specimen-file proliferation rather than guaranteeing a smaller database.

Transient session storage can be several MiB because SQLite WAL is present. For example that Phase 3 session reported about 4.87 MB before final WAL truncation. Storage comparisons must distinguish live WAL from closed-directory footprint.

The first progressive Full HD sequence completed on one resumable stream:

| Requested session duration | Confirmed frames | Measured search interval | Average FPS |
|---|---:|---:|---:|
| 30 s | 3,545 | 29.328 s | 120.87 |
| 120 s, automatic batch chose 32 | 10,656 | 118.564 s | 89.88 |
| 300 s, batch 8 | 20,488 | 299.383 s | 68.43 |

Durations include startup/deadline overhead, hence search intervals are slightly shorter. The run reached 82 C and cooled to 76 C during the longer sessions; those averages include thermal waiting. This is why sustained throughput is lower than a cool short benchmark. It is not appropriate to advertise the short-run FPS as a guaranteed continuous rate.

Across that sequence: 34,689 confirmed frames, 371,507 eligible components, 79 metadata records, 1,532 histogram rows, four populations, zero art PNGs and zero unresolved intents. Closed footprint: **991,930 bytes**. `PRAGMA integrity_check` returned `ok`; every run satisfied `next_frame = confirmed + skipped + inflight`, and no distribution had evaluated > eligible. Process RAM peaks were about 276–288 MiB, sampled GPU VRAM about 1,024 MiB for batch 8 and 1,166 MiB during batch-32 tuning/search. These VRAM readings include the desktop/driver, not just this process. Startup RAM minima are not steady-state baselines. This evidence does not establish a formal absence of slow leaks.

All completed test/session processes reported **zero CuPy pool bytes used and zero reserved after cleanup**. The first progressive sequence preceded the final display/report refinements and the extra committed-art reconciliation checks.

An additional five-minute test of the **exact final source** completed:

- 300.071 s total wall time, 299.421 s search interval, **21,010 confirmed frames** and **225,404 eligible components**.
- **122.593 s thermal pause time**, included in the observed average of **70.17 FPS**. Temperature ranged 76–82 C. Short-run 115.90 FPS is therefore not a sustained thermal guarantee on this machine.
- Six unused reserved frame indices were explicitly skipped at the deadline: next=21,016, confirmed=21,010, skipped=6, inflight=0.
- 61 metadata records, 1,427 histogram rows, zero unresolved intents, zero art PNGs, **881,772 bytes** closed footprint.
- Peak sampled process RAM **277.52 MiB**; total GPU VRAM range 794–1,024 MiB. No claim of leak freedom follows from a five-minute sample.
- SQLite integrity `ok`, all coverage denominators valid, balanced checkpoint accounting, zero used/reserved CuPy pool bytes after cleanup.

Final release benchmark footprint was **664,684 bytes**, including its slightly larger final source snapshot. It retained the same 44 records / 946 histogram rows / 10,657 eligible observations as the earlier 1,000-frame comparison.

A separate **actual iid Full HD image-preservation profile** deliberately lowered art eligibility (area>=4, score>=0, two retained images) for 100 frames. This validates I/O, not default aesthetic quality. It measured 1,044 eligible components, 23 curated-original admissions including subsequent replacements, and retained exactly **two** original PNGs totaling **12,448,042 bytes**. The 21 evicted images left metadata, not leftover PNGs. The closed directory occupied **13,387,969 bytes**. Clean-image preservation consumed **4.960 s** of the **7.490 s** search interval; throughput fell to **13.35 FPS**, with no thermal pause. Frequent full-noise PNG encoding is expensive. This supports metadata-first records and strict art curation; lowering thresholds aggressively has a substantial cost. The default 1,000-frame and soak workloads wrote no art PNGs. The final audit checks all these directories independently.

Ready-to-open inspection artifacts: `validation/phase3_top_ten.png`, `validation/phase3_statistics.svg`, and `validation/phase3_statistics.json`. The science sheet shows independent current leader positions; the same component can appear under different tolerances or objectives, so it is not a unique-frame ranking. Original art PNGs in the permissive I/O profile remain clean and separate from inspection sheets.

These are minute-scale tests. No hour-long or day-long stability claim is made. The hour/day continuation commands, safety controls and independent accounting utility are documented in `README_PHASE3.md`.

## Limits worth retaining in future work

Four-neighbor connected geometry only; no disconnected grouping, semantic recognition, neural model or public website. Circle templates and regularity are digital heuristics. Advanced point-based/canonical analysis has explicit size limits. Larger identity overflow is aggregated into `__other__`. Geometric/artistic rankings are not probability estimates; held-out component frequencies are not calibrated per-frame or sequential p-values. All-history repeated testing needs a separate statistical policy. Metadata histories are preserved until the total soft budget pauses the engine. Improve line-scan throughput, large-shape analysis and prespecified per-frame geometry calibration before adding broader recognition layers.
