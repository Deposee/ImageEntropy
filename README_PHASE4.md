# ImgReborn Phase 4 — desktop exploration and archival curation

Installed in `Z:\EntropyProj`, 11 December 2026. The original 2021–2023 work remains untouched. `phase3.py` remains executable; its full source is additionally frozen in `baseline/phase3_before_gui/`. No random generator, RGB distribution, geometry definitions or four-neighbor connectivity model was replaced. See [measured results](PHASE4_RESULTS.md), [Phase 3 methodology](README_PHASE3.md), and [screenshots](validation/phase4_screenshots/).

## Launch

Double-click **Launch ImgReborn.cmd**. This opens a native PySide6/Qt application, not a website. It does not automatically start exploration.

From PowerShell in `Z:\EntropyProj`:

```powershell
venv\Scripts\python.exe phase4.py gui
venv\Scripts\python.exe phase4.py gui --data another_experiment
```

The existing environment includes the desktop bindings. To install on a comparable Windows/Python 3.8/CUDA machine:

```powershell
venv\Scripts\python.exe -m pip install -r requirements-phase4.txt
```

Qt Essentials supplies the native widgets; custom charts use Qt painting, so no browser frontend or large chart dependency is required. Normal operation needs no internet connection, cloud account or server.

## First use and independent operation

Existing `exploration` discoveries have received permanent serials via an additive migration. A consistent pre-migration archive backup is `baseline/phase3_archive_before_phase4.sqlite`. Original scientific table checksums were identical before and after migration. If you open another older archive, stop its Phase 3 writer with Ctrl+C, then click **Initialize / migrate permanent discovery catalog**, or run:

```powershell
venv\Scripts\python.exe phase4.py migrate --data older_archive
```

An active Phase 3 engine has no Phase 4 control protocol. The GUI can read its older statistics but cannot safely take over its process controls. The writer lock prevents migration or a second writer while it is running. Existing Phase 3 commands and resume behavior remain available. Phase 3 detector fingerprints differ from Phase 4: continue a historical Phase 3 stream with its original CLI, or create a new Phase 4 stream. Phase 4 resumes its own compatible streams.

In the GUI, **Start** creates a fresh independent stream; **Resume stream** restarts a compatible saved stream. **Pause** retains the process and waits without generating; **Continue** releases that pause; **Stop** gracefully commits completed frames and accounts for unused reservations. Closing the GUI sends no stop/kill instruction. Reopen with the same `--data` directory to reconnect. The engine is a separate process with its own lifetime, writer lock and logs.

Standalone and detached CLI commands:

```powershell
venv\Scripts\python.exe phase4.py run --continuous
venv\Scripts\python.exe phase4.py run --continuous --resume
venv\Scripts\python.exe phase4.py run --frames 10000 --seed 12345 --batch 8
venv\Scripts\python.exe phase4.py run --continuous --seconds 3600
venv\Scripts\python.exe phase4.py start
venv\Scripts\python.exe phase4.py start --resume
venv\Scripts\python.exe phase4.py status
venv\Scripts\python.exe phase4.py control pause
venv\Scripts\python.exe phase4.py control resume
venv\Scripts\python.exe phase4.py control stop
```

All commands accept `--data`. Supplying `--frames` without `--continuous` makes a finite run. A new run chooses an OS-generated seed unless explicitly supplied. Reusing an explicit seed repeats its deterministic stream and is not additional independent evidence. Ctrl+C is the standalone CLI's graceful stop.

## Temperature and persistent settings

Conservative defaults remain **82 C pause / 76 C resume**. Configuration is stored in the selected data directory's `phase4_config.json`. The GUI Settings page saves persistent settings for the next engine process. All engine/detector settings require a process restart; observation-affecting changes create a new fingerprint/population. Curation and pause/continue/stop are live actions.

An explicitly selected **86 / 80 C** policy is supported on this RTX 2070 SUPER. Set `max_temp` to `86.0` and `cool_temp` to `80.0` in GUI Settings and acknowledge the elevated-temperature warning. Keep `emergency_temp` at `87.0` on this device. Or select elevated limits for one CLI invocation:

```powershell
venv\Scripts\python.exe phase4.py run --continuous --max-temp 86 --cool-temp 80
```

For persistent CLI configuration in PowerShell 7:

```powershell
venv\Scripts\python.exe phase4.py settings --set '{"max_temp":86.0,"cool_temp":80.0}'
```

The application reads the GPU's reported maximum operating, slowdown and shutdown temperatures. Pause must be below the independent emergency threshold; resume must be at least two degrees below pause. Emergency is bounded by the most restrictive configured/reported ceiling: at most 90 C, operating maximum minus one, shutdown minus five, slowdown minus one. This GPU reports operating 88 C, slowdown 92 C, shutdown 95 C, hence the software emergency ceiling is 87 C. Elevated limits are rejected if the required hardware limits cannot be read.

The monitor thread independently latches an emergency event; the engine checks it before further work and during cooldown/manual pause. Stale sensor readings and a dead monitor stop operation. Monitoring begins before CUDA initialization/tuning. Thermal waiting remains responsive to stop requests and deadlines. Fan speed is read where supported. This driver does not expose a public hotspot reading, so the interface explicitly displays unsupported rather than reusing core or memory temperature.

No device thermal limit, fan curve, power limit, clock or overclock is changed. Device protections remain enabled. `max_power` and `max_util` are application duty-cycle controls, not device-wide caps. Telemetry cadence is configurable within validated freshness bounds.

## Permanent identity and deduplication

`IR-00000001` is a permanent database serial, not a gallery rank or frame number. Numbers can have gaps and are never reused. Each physical discovery has:

- Stable Philox generator ABI and configuration, including seed and dimensions.
- A stream identifier `S-...`, derived from that generator configuration.
- Original frame index within the stream and raw RGB content identity.
- Exact absolute component membership, encoded by a sorted-index SHA-256 digest.
- Separate links to every scientific record, tolerance, objective and run that observed it.

Translation-normalized membership in record metadata is anchored back to the component's original box before physical identity is calculated. Different components in one image remain distinct. Identical membership across tolerances shares a serial, while genuinely expanded/shrunk components retain distinct identities. Different streams with the same numeric frame are not merged. Scientific records and aggregate histograms are never deduplicated or rewritten to produce a gallery.

The documented example is now **IR-00000078**: frame 16108, area four, whole RGB range seven, with three record links at tolerances 8, 16 and 24. It appears once in the default gallery with all tolerances attached. Historical incomplete provenance gets a stable unresolved entry with its limitation recorded; unsupported generator data is not guessed.

## Browsing and viewing

Overview shows confirmed counts, lifetime pixels/RGB bytes, neighbor comparisons, eligible observations, current/effective throughput, thermal pause duration/percentage, core/fan/clock/power/utilization/VRAM, process and system RAM, storage, stream/seed, checkpoint accounting and recent discoveries. Counts come from completed transactions; reserved/inflight frames are not counted as successful exploration.

Discoveries are paginated, with recent/oldest/area/coherence/rarity-bound/geometry/artistic/random sorting. Search targets manual titles, notes and tags. Category and tolerance filters are visible; Advanced filters accepts exact stream, generator, canonical identity, area range, date range (Unix seconds), collection, bookmark and run filters. Scientific bounds and artistic/geometry scores remain distinct; do not interpret a cross-model rarity sort as a universal calibrated probability.

The gallery mode selector offers:

- **unique**: unique physical discoveries, filling from subsequent distinct entries.
- **frames**: one representative per stream/frame.
- **raw**: current independent scientific leaderboard positions, including repeated physical discoveries.

Cards show serial, frame, area/classification, RGB range, all tolerances, timestamp and bookmark status. Associated record categories are in the tooltip and detailed metadata. **Find serial** opens a permanent serial directly; it also accepts `S-stream-id:frame` to navigate all archived discoveries from that exact stream/frame.

Click a preview for the individual viewer. It opens the complete original RGB frame and initially focuses on the component context. Original/Context/Exact box change the viewport without changing pixels. Wheel zoom and drag pan preserve nearest-neighbor pixels. Padding is adjustable. Clean/Outline/Mask/Bounding box and an optional pixel grid are separate display overlays. Hover reports original coordinates, exact RGB, hexadecimal colour and component membership. Previous/Next navigate within the current page; slideshow and full-screen controls are available. Scientific descriptors, provenance, all record links, statistical estimates and their qualifications remain inspectable in the metadata panel.

Export controls produce original PNG, exact bounding box, clean padded context, nearest-neighbor enlargement or a separately annotated scientific view. Existing files are refused; exports cannot overwrite the managed archive. Encoding uses a temporary file and atomic, no-overwrite publication, so an interrupted export never publishes a partial PNG as the final filename.

## Retrieval without SQLite inspection

```powershell
venv\Scripts\python.exe phase4.py list --limit 20
venv\Scripts\python.exe phase4.py show IR-00000078
venv\Scripts\python.exe phase4.py show --stream S-YOUR_STREAM_ID --frame 16108
venv\Scripts\python.exe phase4.py export IR-00000078 --kind verify
venv\Scripts\python.exe phase4.py export IR-00000078 --kind original --output exports\IR-00000078_original.png
venv\Scripts\python.exe phase4.py export IR-00000078 --kind context --padding 8 --output exports\context.png
venv\Scripts\python.exe phase4.py export IR-00000078 --kind box --output exports\exact_box.png
venv\Scripts\python.exe phase4.py export IR-00000078 --kind pixels --scale 32 --output exports\pixels.png
venv\Scripts\python.exe phase4.py export IR-00000078 --kind scientific --output exports\scientific.png
venv\Scripts\python.exe phase4.py export IR-00000078 --kind locate
```

The CPU renderer implements the existing immutable Philox4x32-10 little-endian byte ABI. It is tested byte-for-byte against the GPU, including Full HD, unaligned sizes, high seeds and nonzero frames. It does not redraw or select a substitute image. Stored full-frame hashes are verified. If an old full hash is absent, the export explicitly says deterministic ABI reconstruction rather than claiming verification against a nonexistent historical hash. Unknown generator versions and incomplete dimensions/seed/frame are refused.

## Bookmarks, compositions and artwork

Bookmark any discovery, optionally give it a title, personal notes, tags and a 0–5 rating. Marking it Artwork includes it in the dedicated clean art gallery. Create a named collection in the viewer; the Collections page filters by saved collection names. Compare up to four selected discoveries side by side, with independent clean zoomable views.

Bookmarks and artwork labels normally save **metadata only**. **Preserve full original permanently** is a separate explicit action. It reconstructs/verifies the image, deduplicates by raw RGB hash (including existing automatic art), and protects the retained original. Manually preserved files use `phase4_originals/` unless a verified existing `phase3_art/` original can be reused. Multiple discoveries/compositions from the same frame can reference one clean PNG.

Shift+drag in the viewer selects an arbitrary original-frame rectangle. **Bookmark selected region** stores its coordinates and source frame as a manual composition, including the parent detector metadata separately. It does not alter scientific classifications or add fixture observations to statistics. No permanent crop is required. The art view defaults to clean source pixels; overlays are opt-in viewer controls.

On startup, committed protected manual originals are verified and missing originals are reconstructed. Recoverable orphan originals are relinked; unknown originals are preserved. Protected originals are never automatically evicted. Total storage is a soft engine budget: explicit manual preservation can exceed it; exploration then pauses rather than deleting protected content.

## Statistics, shapes and record/session history

Statistics selects an **exact observation population**, metric, and optional Phase 4 logical run/session identifier. It shows counts, eligible/evaluated/missing denominators, assumptions, linear/log scales and normalized frequencies. Normalization uses the evaluated observation denominator; multi-label categories can sum above one. Side-by-side population comparison keeps the two models separate rather than pooling tolerances or implying independence. Neighbor-match panels compare the observed pair marginal with its exact iid theoretical marginal.

JSON/CSV exports preserve population/model/coverage context; chart PNG export captures the selected plot. Existing Phase 3 cumulative histograms are fully readable. Per-session aggregates are available for Phase 4 runs; historical Phase 3 per-session histograms were never recorded and are explicitly unavailable. Resuming a logical run aggregates that run's checkpointed counts; each process invocation separately records timestamps, thermal/manual waiting, completion reason and frame count.

The Shape atlas shows complete theoretical polyomino catalogs through area eight, observed/unobserved status, orientation multiplicity, area-conditional frequency and the most coherent archived specimen where one exists. Larger areas show tracked observed identities, subject to the existing canonical/identity limits. A statistically observed shape need not have an archived reconstructible specimen. No theoretical shape probability is invented.

Records retain independent size/coherence/scientific/category boards and add separate symmetry, circularity, linearity, connected-line length and artistic-heuristic boards. The connected-line board is not a new disconnected or eight-neighbor detector; axial maximal run distributions remain separate. The record table is paginated, supports an exact family filter, and can plot chronological progression within one family. Surpassed records remain in SQLite. Sessions show stream/seed/configuration, confirmed/skipped/inflight counts, runtime/effective FPS, timestamps, thermal totals and individual invocation metadata. Legacy Phase 2 discoveries and runs remain inspectable where their provenance supports reconstruction.

## Storage and concurrency

SQLite remains the scientific authority. New `p4_` tables hold serials, record links, curation, collections, manual originals, invocation history and session aggregates. The existing writer lock prevents concurrent engines/offline writers. New scientific counts, serial links and per-run aggregate counts commit in the same transaction. Migration is idempotent and only adds catalog rows/tables.

Lightweight local file IPC carries commands, acknowledgements and a once-per-second status snapshot. Requests have a per-process token and unique IDs; old-token requests are discarded, pending work is bounded, and acknowledgements are bounded. Windows file sharing contention is handled by bounded atomic-replace retries. No network listener is opened. Stop/pause controls are polled during ordinary observation and thermal/manual pauses.

The GUI uses short read-only WAL snapshots and a two-worker pool with at most four pending tasks. Database queries, reconstruction and PNG encoding run in workers. Full-frame cache is bounded at 64 MiB; thumbnail cache defaults to 32 MiB and is configurable. Thumbnails are lazy and memory-only. Browsing uses CPU reconstruction, so it never synchronizes the production CUDA stream. Large context images are not repeatedly copied from the search GPU.

Settings includes storage inspection and thumbnail-memory clearing. **Clean automatic art** requires exploration to be stopped, takes the writer lock, and asks for explicit confirmation. It only evicts unprotected automatic PNGs over the saved automatic-art budget/count. It retains scientific/discovery metadata, bookmarks, protected/manual originals, historical source snapshots and unknown files. CLI preview/apply:

```powershell
venv\Scripts\python.exe -m explorer.maintenance4 --data exploration
venv\Scripts\python.exe -m explorer.maintenance4 --data exploration --apply
```

Automatic curation remains bounded by its configured art budget/count; the total engine budget pauses rather than deleting scientific history. Source snapshots, historical baselines and metadata are not removed during migration or routine cleanup. `phase4_errors.log` rotates; detached engine console summaries are in `phase4_engine.log`.

## Static galleries

```powershell
venv\Scripts\python.exe phase4.py gallery --limit 10 --output top_ten_unique.png
venv\Scripts\python.exe phase4.py gallery --limit 25 --padding 8 --sort coherence --output coherent.png
venv\Scripts\python.exe phase4.py gallery --mode frames --output unique_frames.png
venv\Scripts\python.exe phase4.py gallery --mode raw --output raw_leaders.png
venv\Scripts\python.exe phase4.py gallery --mode art --clean --output art_sheet.png
```

Sheets show stable serial, original frame, area, classification, RGB range, applicable tolerances and optional title. Clean art sheets omit scientific descriptors. Original images remain untouched. Sheets are generated only on request, never after every discovery. The preserved Phase 3 gallery command still shows its original raw position behavior; use Phase 4 for deduplication.

## Validation and further endurance

```powershell
venv\Scripts\python.exe validate_phase4.py
venv\Scripts\python.exe validate_phase3.py
venv\Scripts\python.exe validate_phase3_runtime.py
venv\Scripts\python.exe benchmark_phase4.py --frames 1000 --output benchmarks\phase4_repeat.json
venv\Scripts\python.exe benchmark_phase4_scenarios.py --frames 2000
venv\Scripts\python.exe phase4.py run --data endurance4 --continuous --seconds 3600
venv\Scripts\python.exe phase4.py run --data endurance4 --continuous --seconds 86400 --resume
```

GUI interaction tests use isolated validation copies, because they deliberately create test bookmarks. Never point `validate_gui4.py` at a real archive. `capture_phase4.py` is the read-only screenshot tool. `soak_gui4.py --data endurance4 --seconds 3600` attaches read-only, samples event responsiveness/cache/RAM, and does not stop the engine. GUI benchmark/probe scripts default to Qt's offscreen raster platform; set `QT_QPA_PLATFORM=windows` when deliberately measuring a visible native window/compositor.

Actual completed durations and limitations are in `PHASE4_RESULTS.md`. Minute-scale tests are not evidence of day/month stability. Calibration and older specialized workflows remain available through the unchanged Phase 3 CLI. There is no OCR, neural recognition, semantic classifier, new connectivity model, randomness bias, public website, or automatic enhancement.

Implementation references: [Qt 6.6.3.1 Python bindings](https://pypi.org/project/PySide6-Essentials/6.6.3.1/), [NVIDIA telemetry field definitions](https://docs.nvidia.com/deploy/nvidia-smi/). Hardware ceilings used by the application are read from the installed GPU, not copied from a generic recommendation.
