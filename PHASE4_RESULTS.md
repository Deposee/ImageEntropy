# Phase 4 implementation and measured evidence

11 December 2026 · `Z:\EntropyProj` · RTX 2070 SUPER / 8,192 MiB / driver 617.24.

## Delivered architecture

Native PySide6/Qt desktop, independent CLI/search process, permanent archive serials, physical-component deduplication, CPU-only exact reconstruction, clean exports, bookmarks/titles/notes/tags/ratings, collections, manual regions, protected originals, scientific plots, a paginated canonical-shape atlas, record/session history, persistent settings and local process controls. The desktop does not open a network listener or depend on a cloud service. The search generator and four-neighbor scientific model are unchanged.

The engine retains the existing union-find and compact geometry observer. Its axial run histogram now uses a parallel run-start kernel, warp vote reductions for frequent short runs, and block-local histogram/max reduction. Each maximal run is counted exactly once; there is no smoothing or altered tolerance semantics. Idle/UI browsing reconstructs on the CPU and never asks the production CUDA context to synchronize.

The writer lock remains authoritative. Local file IPC carries bounded requests/acknowledgements and a one-second status snapshot. Scientific counts, serial links and per-run aggregate counts commit together. Historical migration is additive. Incomplete historical provenance is marked rather than guessed. The [guide](README_PHASE4.md) documents commands, interfaces, statistical meanings and storage policies.

## Real historical migration

The existing archive contained **18,138 confirmed frames**, **194,419 eligible component observations**, and **80 archived scientific record positions**. It now has **50 unique physical discoveries**, linked to all 80 original records. No original scientific row was rewritten.

SHA-256 over the preserved scientific tables before/after migration:

```text
cfc2b2ef665d4a9fec51bbbd14408f40d1c519f257a19c1fbca084aaa2a18df4
```

Both checksums are identical. A consistent pre-migration SQLite backup is `baseline/phase3_archive_before_phase4.sqlite`; full Phase 3 source is in `baseline/phase3_before_gui/`. Original 2021–2023 work remains untouched.

The motivating duplicate, frame **16108**, area **4**, whole RGB range **7**, is now **IR-00000078**. Its tolerance **8,16,24** records share one physical discovery, with all three record links preserved. CPU reconstruction verifies the original saved raw RGB hash:

```text
fc6dc0a6060c839386f85788b6198f1370dbe509c60894a52d4b4b251d6061e3
```

Evidence: `validation/phase4_production_migration.json`, `validation/phase4_real_verify.json` and the final accounting audit. Serial gaps are intentional; SQLite permanent identity allocation is not a leaderboard counter.

## Fresh Z-drive performance measurements

Before implementation installation, the preserved Phase 3 engine was freshly measured on Z. Full HD, seed 321321, tolerances 0/8/16/24, batch eight, 1,000 frames. There was no competing search workload during the before/after observer benchmarks. Monitor/thermal protection remained enabled.

| Measurement | Fresh Phase 3 | Phase 4 release profile |
|---|---:|---:|
| Observer-only throughput | 172.46 FPS | 323.29 FPS |
| Axial line kernel, total / 1,000 frames | 3,548.000 ms | 855.238 ms |
| Eligible component observations | 10,657 | 10,657 |
| Observer summary/packet host transfers | 2,000 | 2,000 |
| Complete engine wall interval, including engine initialization | 9.709 s | 7.224 s |
| Search/checkpoint interval, excluding initialization | 9.030 s | 6.434 s |
| Search/checkpoint throughput | 110.74 FPS | 155.42 FPS |

The line stage is about **4.15x faster**, the expanded observer about **1.87x faster**, and complete-session time about **25.6% lower** in this comparison. The complete comparison includes new catalog/session statistics and additional independent record boards; it is not merely a kernel microbenchmark. Wall intervals are engine-reported scopes, not process creation/GUI startup time. Clock/temperature vary across samples; these are local measurements, not guaranteed rates.

Final observer GPU-stage totals / 1,000 frames: generation 113.294 ms; connectivity 866.730 ms; compaction 424.086 ms; fused geometry features 191.088 ms; packet packing 15.805 ms; axial run distributions 855.238 ms. CPU shape geometry took 0.292 s. CUDA-event stage totals and synchronized wall counters overlap and must not be blindly summed.

Complete-engine aggregation took 0.953 s, CPU geometry 0.368 s, database commits 0.884 s. The release sample had zero thermal pause, temperature 75–77 C and SM clock 1,860 MHz. Early post-optimization runs measured 323.19 observer FPS / 155.57 checkpointed FPS, consistent with the final profile.

Evidence: `benchmarks/phase4_before_observer.json`, `benchmarks/phase4_final_observer.json`, `validation/phase4_before_cli.log`, `validation/phase4_final_benchmark.log`. Earlier optimized profiles are retained in `benchmarks/phase4_after_observer.json` and `benchmarks/phase4_release_observer.json`.

## GUI workload overhead

Separate independent engine, 1,000 Full HD frames per case, same seed/batch/tolerances. Qt renders actual widgets using its offscreen raster platform for reproducibility. This measures GUI event-loop/database/CPU reconstruction work; **it does not measure native Windows compositor overhead**. Every case had zero thermal pause and zero reported GUI errors.

| Concurrent workload | Engine search FPS | Engine total wall |
|---|---:|---:|
| CLI only | 152.67 | 7.35 s |
| Dashboard open | 153.17 | 7.34 s |
| Discovery browsing | 152.60 | 7.36 s |
| Repeated CPU original reconstruction | 153.13 | 7.34 s |
| Statistical queries/plot refresh | 153.82 | 7.31 s |
| CPU original PNG exports | 150.75 | 7.44 s |

The idle dashboard difference is within normal sample variation; these runs do not establish a statistically significant speedup or an exact zero overhead. Repeated PNG export was modestly slower. An earlier sample measured 144.62 browsing FPS, showing that cache/startup conditions matter. Both complete JSON sets are retained; do not cherry-pick the fastest rate as a sustained guarantee.

Evidence: `benchmarks/phase4_scenarios.json`, `benchmarks/phase4_scenarios_before_reader_polish.json`, and their per-case data/log paths. To measure a visible native window, deliberately set `QT_QPA_PLATFORM=windows` when running the scenario script.

## Progressive operation and GUI responsiveness

The first installed-engine sequence completed on one resumable stream with the dashboard attached read-only:

| Requested duration | Confirmed frames | Search interval | Thermal wait | Effective search FPS |
|---|---:|---:|---:|---:|
| 30 s | 2,953 | 29.266 s | 10.922 s | 100.90 |
| 120 s | 8,878 | 119.340 s | 64.876 s | 74.39 |
| 300 s | 21,024 | 299.318 s | 171.000 s | 70.24 |

Total: **32,855 confirmed frames**, **352,938 eligible observations**, **130 record links**, **57 unique discoveries**, **1,510 cumulative histogram rows** and the same number of per-run histogram rows. Checkpoint equation: **32,864 next = 32,855 confirmed + 9 skipped + 0 inflight**. There were no unresolved image intents, missing record links or invalid coverage denominators. SQLite integrity was `ok`. The directory occupied **2,808,238 bytes** after closure, with no automatic art PNGs under default admission criteria.

That sequence reached the default 82 C pause threshold and cooled to 76 C. The five-minute process RAM peak was 280.02 MiB. VRAM samples were 1,363–1,769 MiB including the desktop/driver/GUI environment, not solely the engine. Sustained effective throughput is limited by the actual thermal pauses, despite the faster kernel. Do not advertise 153 FPS as guaranteed continuous throughput on this machine under the default policy.

The Qt attachment ran **460.235 seconds**, reported **zero errors**, peaked at **136.91 MiB process RAM**, and measured **47 ms maximum and 99th-percentile event-loop gaps** under the test's sleep/timer resolution. Frame/thumbnail caches and pending work stayed within their configured bounds. This is a minute-scale responsiveness/memory sample, not proof of leak freedom over days.

Source revisions after the first progressive sequence hardened mixed-version resume selection, stoppable preflight and transient-file handling. Those changes received dedicated repeated regression tests and an additional final-version endurance check. The exact final-source check and audit are recorded in `validation/phase4_final_release.log` and `validation/phase4_release_audit.json`.

That final-source run completed **300.125 s total wall**, **21,004 confirmed frames**, **224,504 eligible observations**, **50 unique discoveries**, **124 record links**, and **1,457 cumulative histogram rows**. It spent **173.156 s in thermal cooldown**, yielding **70.17 effective search FPS**. Checkpoint equation: **21,008 next = 21,004 confirmed + 4 skipped + 0 inflight**. Closed footprint: **2,669,970 bytes**, no automatic PNGs, no missing record links, integrity `ok`. Peak sampled process RAM was **276.92 MiB**. A superseded validation engine overlapped the beginning of this run briefly and was stopped gracefully; this run is endurance evidence rather than a controlled throughput benchmark.

The exact final 1,000-frame throughput sample retained 31 unique discoveries / 81 scientific record links / 955 cumulative and 955 per-run histogram rows, occupying **1,842,515 bytes** after closure, with no automatic art PNGs. The extra catalog and per-run distributions deliberately use more metadata than Phase 3; they avoid specimen-file proliferation rather than guaranteeing a smaller database.

All completed GPU workloads released their **used and reserved CuPy pool bytes to zero**. A diagnostic printed while two observer objects existed in one test can show the other live observer's allocation; both closed returns to zero. Total system VRAM is not expected to become zero while the desktop or other applications are running.

## Validation and faults found

The final tests cover:

- Bit-exact CPU/GPU Philox output: aligned/unaligned dimensions, Full HD, nonzero frames, high seed; real historical frame 16108 also verifies counter values crossing 32-bit boundaries.
- Exact old/new line histograms, maxima, matching edges, component counts and descriptor equality on noise, uniform and gradient inputs at tolerances 0/8/24/64/255 and nonaligned boundaries.
- All 120 existing geometric fixtures run through the optimized observer: every fixed tetromino, all fixed pentomino orientations, larger examples, digital disks/rings, squares/rectangles/crosses, staircase lines, symmetry/repetition, boundaries, drift, overflow and uniform controls. Independent CPU agreement remains intact.
- Persistent serials, tolerance deduplication, distinct streams/components, changed membership, bookmarks, notes, tags, ratings, collections, manual regions, hash-deduplicated protected originals and repair after missing files.
- Exact clean exports, refused overwrites, temporary-file cleanup, bounded frame/thumbnail caches, and protected content surviving automatic-art cleanup.
- Real independent Qt/engine processes; pause/continue/stop; GUI close/reopen without stopping search; writer exclusion; read-only snapshots and matching per-run/cumulative statistics.
- Compatible Phase 4 resume despite a pending historical Phase 3 run, preserving that historical state.
- Core/stale/thread/emergency checks; hardware-constrained 86/80 configuration and hysteresis validation; GUI Stop during deliberately forced thermal preflight **before CUDA initialization or frame reservation**.
- Concurrent IPC clients, acknowledgement consumption and atomic status publication. Windows sharing violations are retried; disappearing files are explicitly tolerated by disk accounting.
- Windows Python 3.8 SQLite without JSON1: deterministic standard-library scalar JSON fallbacks support generator filters, orphan recovery and legacy record reads without replacing the user's SQLite/Python.
- Readable historical Phase 2/3 data, unchanged old runtime validation, exact record/table checksums, and access to all **369 free octominoes** through bounded 120-card atlas pages.

An important concurrency failure was reproduced and diagnosed rather than dismissed as a timeout: Phase 3's filesystem-size routine assumed files remained between `is_file()` and `stat()`. A newly published/removed IPC temporary file violated that assumption and terminated the engine after preserving its commits. Phase 4 now overrides that scan to use one guarded stat, with a direct disappearing-file test. Another Windows sharing race required bounded atomic-replace retries. These fixes preserve the Phase 3 source rather than silently editing its baseline. Final tests include multiple clients and repeated control runs.

Evidence: `validation/phase4_release_validation.log`, `validation/phase4_validation.json`, `validation/phase4_release_gui_validation.log`, `validation/phase4_scientific_final.log`, `validation/phase4_legacy_runtime.log`, `validation/phase4_gui_soak.json` and the accounting audits. Fixtures/test curation stay in isolated validation directories; the real migration and screenshot tool do not add human titles/bookmarks or synthetic observations to the real archive.

## Screenshots and operating limits

Actual native Qt-widget renderings, using real archived pixels and permanent serials:

- [Overview](validation/phase4_screenshots/overview.png)
- [Deduplicated discoveries](validation/phase4_screenshots/discoveries.png)
- [Original-pixel viewer](validation/phase4_screenshots/viewer.png)
- [Statistics](validation/phase4_screenshots/statistics.png)
- [Shape atlas](validation/phase4_screenshots/atlas.png)

The real-archive screenshots show the engine offline because migration deliberately did not start or replace the user's interrupted Phase 3 experiment. The live validation dashboard screenshot is separately saved alongside `phase4_gui_soak.json`.

Remaining limitations/technical debt:

- No hour/day/month stability claim. The guide supplies hour/day commands. Elevated 86/80 settings were validated; endurance samples used conservative defaults, not an assurance of safe long-term operation at higher limits.
- This GPU's public driver telemetry does not expose hotspot temperature. Unsupported means unsupported; core/memory are not substituted.
- Search-affecting fingerprints remain strict. Old versions stay readable/reconstructible, but cannot be silently resumed under changed detector code. Presentation-only reader edits are separate from observation semantics.
- The GUI's advanced filters/settings expose technical fields/JSON values. Date filtering uses Unix seconds. A more polished typed filter builder is a future UI improvement.
- Exact membership reconstruction for exceptionally large irregular components can be CPU-expensive. Existing geometry/canonical/bounding-box caps remain explicit; nothing is silently counted as fully measured when omitted.
- Complete theoretical shape enumeration is available through area eight; higher-area views contain observed tracked identities. Identity overflow is still aggregated into `__other__`.
- Connected-line rankings use component pixel count/PCA; exact axial maximal-run lengths remain separate statistics. There is no disconnected-pattern, OCR or semantic detector.
- Automatic art encoding and explicitly requested permanent preservation still serialize work in the engine's archive/writer path. Frequent permissive art admission can reduce throughput; ordinary browsing and clean exports use CPU GUI workers.
- Migration/source fingerprinting and offset/random browsing can become expensive for very large archives. The preserved scientific loop and additive Phase 4 loop have deliberate source duplication that could later be refactored after a stable compatibility API exists.
- Per-session aggregates do not exist retroactively for Phase 3; old missing timestamps/hashes are reported as absent. Record progression charts bound rendering to recent promotions, while the history table remains paginated.
- Explicit manual preservation may exceed the soft total budget; protected originals are retained and exploration pauses. Cleanup is opt-in/offline and never deletes protected/manual originals or scientific/bookmarked metadata.

There is no neural recognizer, public website, random-generation bias, automatic denoising/interpolation/colour correction, or automatically saved crop/thumbnail collection.
