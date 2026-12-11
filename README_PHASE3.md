# ImgReborn Phase 3 — Geometry, statistics and emergent art

Implemented 11 December 2026 in `Z:\EntropyProj`. This is an additive engine: `phase3.py`. The previous `explore.py`, its detector, the `baseline/phase2_before_geometry` snapshot, previous databases and archived images remain available. Original 2021–2023 work remains in `C:\Users\DeposeE\Desktop\ImgReborn`.

## Start and inspect

Run these commands from `Z:\EntropyProj` using its existing NVIDIA/CUDA/CuPy environment. Phase 3 requires the GPU; the original engines remain available separately:

```powershell
venv\Scripts\python.exe phase3.py run --continuous
```

This uses Full HD, independent RGB Philox bytes, tolerances 0/8/16/24, eligible area >=4, a fresh OS-chosen seed, automatic batch selection, required fresh GPU telemetry, thermal pause at 82 C and resume at 76 C. The terminal display includes a progress bar (frame or timed runs), elapsed time, tolerance passes, current/average FPS, pixel and component rates, confirmed frames, records, archive bytes, RAM, GPU temperature/power/utilization/clock/VRAM, memory-pool use, checkpoint and telemetry age, and skipped frames. Open-ended runs display continuous mode rather than an invented completion percentage. Redirected output is JSON. Stop with Ctrl+C; completed observations are committed and unused reservations are explicitly skipped.

```powershell
venv\Scripts\python.exe phase3.py run --continuous --resume
venv\Scripts\python.exe phase3.py run --continuous --new-run
venv\Scripts\python.exe phase3.py run --frames 10000 --seed 12345 --batch 8 --data experiment
venv\Scripts\python.exe phase3.py report --data exploration --output statistics.json --chart statistics.svg
venv\Scripts\python.exe phase3.py gallery --data exploration --mode science --limit 10 --output top_ten.png
venv\Scripts\python.exe phase3.py gallery --data exploration --mode art --limit 10 --output art_gallery.png
```

`--resume` restores the saved observation settings and seed, continues beyond the durable high-water mark, and rejects an implementation/runtime fingerprint change. `--new-run` preserves history and starts a separate run. Without either flag, an unfinished run requires an explicit choice. Changing the seed is unnecessary for ordinary new runs. Intentionally reusing an explicit seed repeats its deterministic stream: use that for comparisons, not additional independent evidence.

The science gallery shows independent current leader positions across tolerances/objectives, so a component can appear more than once. The art gallery uses retained clean-image entries. The report contains identifiers such as `p3:...`, `art:<hash>`, and legacy records can be addressed as `legacy:<integer>`. Substitute an actual identifier below:

```powershell
venv\Scripts\python.exe phase3.py export p3:RECORD_ID --kind verify
venv\Scripts\python.exe phase3.py export p3:RECORD_ID --kind original --output original.png
venv\Scripts\python.exe phase3.py export p3:RECORD_ID --kind context --context 8 --output context.png
venv\Scripts\python.exe phase3.py export p3:RECORD_ID --kind pixels --scale 32 --output pixels.png
venv\Scripts\python.exe phase3.py export p3:RECORD_ID --kind scientific --scale 32 --output annotated.png
```

Original exports are unmodified lossless RGB PNGs. Context is an exact crop; enlarged pixels use nearest-neighbor interpolation. Scientific annotation is a separate, explicitly requested export. Existing export paths and managed archive paths are refused. Galleries are inspection sheets, not modifications to archived originals. A science gallery remains available even when no image meets the artistic retention threshold.

## Architecture and coverage

1. `provenance3.PhiloxSource` calls the existing GPU Philox4x32-10 generator. Every pixel channel is an independent uniform byte under the pseudorandom model. There is no smoothing, training, rejection of input frames, or pattern construction. Benchmark seeds and synthetic fixtures do not enter search statistics.
2. The existing GPU union-find labels the same maximal four-neighbor graph: neighboring RGB pixels join when their maximum channel difference is <= the chosen edge tolerance.
3. `geometry_kernels.cu` compacts **every eligible root**, accumulates descriptors, and captures small-component pixel coordinates. It does not choose a size winner first. Sparse normal operation transfers compact summaries and one merged feature packet: two observer host transfers per frame across four tolerances. Record hashing/art preservation may additionally transfer the full RGB image; ordinary label arrays stay on the GPU.
4. `geometry3` computes stable PCA and bounded exact shape analysis on the CPU. Identical translated shapes share an LRU cache of 16,384 entries.
5. `stats3.Batch` aggregates every eligible observation, including losers. Only after measurement do independent scientific and geometric objectives select record metadata. `archive3` separately maintains curated original images.
6. SQLite atomically commits complete-frame aggregates, record metadata, archive references and progress. The old schema is retained; new tables use `p3_` prefixes.

Root capacity defaults to 1,024. Overflow is detected before claiming completeness. The same image is relabeled, then processed in disjoint root-index tiles; every eligible component is visited exactly once. This can be very slow on dense inputs and is intentionally reported as overflow, not silently sampled. The default exact coordinate limit is 256 pixels, canonical identity limit 128 pixels, and expensive bounding-box analysis limit 16,384 pixels. Cheap accumulated measurements still cover all eligible components; advanced measurements above their limits are missing, with explicit eligible/evaluated counts. An unknown shape is labeled `unclassified` rather than falsely declared irregular.

Controls: `--min-area`, `--capacity`, `--max-points`, `--canonical-limit`, `--bbox-limit`, `--identity-cap`. The CLI bounds exact analysis to keep accidental configurations manageable. Allocation estimates reject unsafe workspaces; coordinate-moment overflow is checked. These are engineering guards, not guarantees against an externally exhausted GPU.

## Descriptor definitions

| Descriptor | Definition and interpretation |
|---|---|
| Area, bounding box | Exact count and inclusive lattice extent; stored box is x,y,width,height. |
| Aspect ratio/balance | width/height and min(width,height)/max(width,height). Axis aligned. |
| Centroid | Exact integer coordinate sums divided by area. |
| Perimeter | Exact number of foreground/background four-neighbor lattice edges, including image boundaries. |
| Boundary pixels | Exact foreground pixels with at least one missing four-neighbor. Distinct from perimeter. |
| Fill/rectangularity | area/(bounding-box width*height); axis-aligned rectangularity. |
| Second moments | Integer sums x,y,x²,y²,xy; centered covariance uses `(n*sum(x²)-sum(x)²)/n²` before conversion to float. |
| Principal axes | Eigenvectors/eigenvalues of population coordinate covariance; dominant orientation in radians. A disk has no meaningful unique orientation. |
| Elongation | sqrt((major variance+1/12)/(minor variance+1/12)); lattice-cell regularization keeps thin lines finite. |
| Linearity | 1-minor/major variance, or zero when major is zero. |
| Circularity | 4*pi*area/perimeter². A digital-grid heuristic, not an exact continuous-circle test. |
| Radial consistency | max(0,1-standard-deviation/mean of boundary-pixel radii about the centroid). |
| Angular coverage | Fraction of occupied boundary-angle bins: 8 for bounding-box side <=7, otherwise 16. |
| Disk/ring template fit | Best intersection/union against centered digital disks/annuli in a padded grid; padding prevents rewarding clipped templates. Several nearby radii are tested. |
| Reflection symmetry | Best exact point-overlap fraction for horizontal, vertical and diagonal lattice reflections about the box center. |
| Rotation symmetry | Point-overlap fractions under 180 and 90 degree rotation; `symmetry` is the maximum tested nonidentity symmetry. |
| Holes/Euler characteristic | Enclosed 8-connected background components inside a padded 4-connected foreground mask; Euler=1-holes for a connected component. |
| Regularity | Best foreground overlap under horizontal/vertical translations of 2..16 pixels; excludes constant row/column profiles. A bounded repetition heuristic. |
| Colour extrema/ranges | Exact whole-component channel minima/maxima, per-channel ranges and maximum range. |
| Colour variance | Population RGB variances using integer sums and squares before division; mean across channels also stored. |
| Exact uniformity | All whole-component channel ranges are zero. |
| Internal gradients | Mean adjacent-pair L1 colour difference and maximum adjacent-pair L-infinity difference inside a label. A label-internal pair can exceed the edge tolerance if another path joined its endpoints. |
| Fixed/canonical identity | Translation-normalized coordinate identity and lexicographically minimal identity over all 8 D4 lattice rotations/reflections, respectively, SHA-256 encoded. Small record metadata also retains normalized coordinates. |

Integer accumulators are uint64 on the GPU. Continuous calculations use double precision on the host. D4 normalization identifies free polyominoes; it is not invariance to arbitrary continuous rotation or scale.

## Categories and selection

Categories are multi-label and heuristic, with exact cases distinguished:

- `line`: area>=4 and PCA linearity>=.96, allowing connected staircase lines at non-axis orientations.
- `square`/`rectangle`: exactly filled axis-aligned box, both sides >=2.
- `cross`: centered, odd-sided plus shape with exactly width+height-1 pixels.
- `hollow`: at least one enclosed hole.
- `disk`: area>=13, minimum box side>=5, aspect balance>=.65, angular coverage>=.75, fill<.95, no holes, template IoU>=.84, radial consistency>=.70, circularity>=.25.
- `ring`: the same size/aspect/coverage checks, exactly one hole, annulus IoU>=.80, radial consistency>=.45, perimeter>2*(width+height).
- `symmetric`/`approximately_symmetric`: area>=5 and best tested symmetry exactly 1 / at least .90 respectively.
- `regular`: translation-overlap regularity>=.95.
- `irregular`: none of the above after complete exact analysis; `unclassified` when necessary analysis was omitted.

Thin diagonal-only outlines are disconnected under four-neighbor connectivity and **are not grouped into circles**. There is no eight-neighbor or disconnected-pattern detector. Rotated rectangles, text semantics, arbitrary object recognition and symmetry about arbitrary axes are outside this version.

Scientific leaderboards independently track size rarity and whole-colour coherence by size group. Geometric boards independently track each category using `order*log(1+area)`. Order is the maximum relevant line, fill, template, symmetry or repetition quality. This size weighting prevents a perfect 2x2 square automatically beating every larger ordered shape. Empirical frequencies are reported separately; they are not currently fed back into geometric ranking.

Art uses a separate heuristic: order * (1-exp(-area/12)) * mean(1-wholeRange/255, 1-maxInternalDifference/255). Default retention requires area>=12 and score>=.62. This is a curation tool, not beauty or probability. Configure `--objectives scientific geometric artistic`, `--art-min-area`, and `--art-score`. Exceptional scientific results bypass ordinary art eligibility and are protected, including a completely uniform frame. The full original is preserved even if aesthetically blank.

## Persistent statistics

Every population records dimensions, tolerance, minimum area, compaction capacity, exact-analysis limits, identity capacity, generator, connectivity model, geometry/statistics/rarity versions, complete implementation/runtime fingerprint, label, and calibration/search/evaluation origin. Different fingerprints never silently pool. Every distribution records eligible and evaluated denominators and missing coverage.

Component sizes and dimensions are exact 1..64, then logarithmic power-of-two bins. Unit descriptors use 32 bins; colour ranges use exact byte values; colour variance uses log1p bins; holes are exact 0..30 then >=31; selected joint histograms combine area/range/symmetry and bounding-box sizes. Histograms separately count all maximal components, all maximal horizontal/vertical runs, all neighboring pairs, and completed frame/tolerance passes. Category bins overlap and must not be summed as unique components.

Fixed/canonical identities through area 8 are finite and fully retained. Larger identities and joint keys are capped (default 4,096 per metric/population); additional observations increment `__other__`, without losing total coverage. Reports give observed identity frequencies, frequencies conditional on component area, and the least frequent tracked identities. This does not imply theoretical rarity, and `__other__` prevents an exhaustive ordering of every large shape. Percentiles report histogram-bin lower indices, not interpolated exact values.

Promoted records retain progression metadata and confirmed-frame intervals (delta+1 encoding handles same-frame promotions). Ordinary components have no individual database rows. Per-population distributions are bounded, but adding indefinitely many model versions/runs and exceptional histories still grows metadata. The total storage budget pauses the engine rather than deleting historical scientific records. Benchmark history is capped at 100 entries; logs rotate at 4x1 MiB.

## Probability methodology

All theory assumes iid uniform RGB; the actual source is deterministic Philox pseudorandomness. No geometric/artistic score is called a probability.

For a fixed connected k-set, tolerance zero gives exact constant-colour probability `256^(-3*(k-1))`. At nonzero tolerance the spanning-tree bound uses conditional edge bound `q=[min(256,2*t+1)/256]^3`, hence probability <=q^(k-1). Small-set placement counts enumerate all fixed polyomino orientations through k=8 and include image boundaries. Larger counts use the deliberately coarse `N*16^(k-1)` rooted-walk bound.

The old raw fixed-k set expectation can jump upward at 8→9. The reported maximal-component tail instead takes the connected-subset envelope: every component with area>=k contains a connected j-subset for every j<=k. Minimize the valid bounds through j=8 and the walk envelope beyond that. This is monotone in area. Raw fixed-k expectation and maximal-tail bound are separate fields; the discontinuous raw estimate is not misrepresented as a worsening event probability.

For a fixed k-set and byte range r, the exact one-channel probability that max-min<=r is `[(256-r)*(r+1)^k-(255-r)*r^k]/256^k`; cube it for independent RGB channels. A separate connected-placement/subset union bound measures colour coherence without multiplying it by an edge or geometry marginal. Whole-component range can greatly exceed edge tolerance through gradual colour drift.

Family correction conservatively includes **every area threshold and every possible byte colour-range threshold across all configured tolerances**, plus the two axial line families: `(N*257+2)*number_of_tolerances`. It deliberately overcounts nested tests. This is much more conservative than counting leaderboard names alone. Shape-specific valid-placement expectations are descriptive postselected quantities; they are not familywise geometry p-values. Overlapping placements are handled by union bounds, not assumed independent. Log10 fields avoid underflow. Per-billion-image values are expected-count bounds. Waiting time is labeled a lower bound based on throughput and an event-probability upper bound, not an exact prediction.

The run probability correction covers the finite reserved prefix of a fixed-model run. It is not an anytime-valid or all-history p-value across repeated experiments. Geometry selection and empirical component frequencies do not currently have rigorous experiment-wide calibrated p-values.

Optional held-out calibration:

```powershell
venv\Scripts\python.exe phase3.py calibrate --data calibrated --frames 100000 --seed 10001 --label cohort1
# Copy calibration_id (cal:...) printed at completion, then:
venv\Scripts\python.exe phase3.py run --data calibrated --frames 100000 --seed 20002 --calibration-id cal:ID
```

Calibration generates normal iid frames but saves no discovery records or artwork. A frozen snapshot aggregates matching calibration models; its cohort seeds are excluded from evaluation. The evaluation model/fingerprint must match. At least 200 calibration components are required. The add-one tail estimate is a held-out **component-frequency** estimate in significance bins, with dependence and selection limitations stated in metadata. It is not a calibrated per-frame or familywise p-value.

## Clean preservation, provenance and recovery

Scientific/geometric records are metadata-first: seed, frame, dimensions, origin, descriptor values, source version, RGB raw SHA-256 and model. They can be regenerated without storing a PNG per component. No automatic crop, mask, overlay, or debug PNG is written for ordinary records. Curated clean originals live in `phase3_art/<prefix>/<raw-hash>.png`; duplicates share one image. Default curation budget: 256 images / 512 MiB. Nonprotected lower-scoring curated originals may be evicted; metadata remains reconstructible. Exceptional protected originals are never evicted to satisfy budget. If protected content exceeds budget the run pauses.

Before a PNG becomes visible, a durable intent and metadata sidecar are written. Startup reconciles intents, verifies hashes, regenerates missing protected originals where possible, and marks recovered observations as unconfirmed rather than inventing aggregate statistics. Unknown orphan originals are reported and preserved. Cleanup only manages Phase 3 nonprotected art; historical archives are never pruned by migration.

The full source manifest covers Python orchestration, all observer/archive/statistical modules, original generator kernels, GPU glue, engine, monitoring helpers and dependency requirements. Runtime identity includes Python, SQLite, NumPy, Pillow and CuPy versions. A content-addressed ZIP snapshot accompanies each implementation in `phase3_provenance/`. Reconstruction uses the stable generator ABI, seed/frame/dimensions and raw RGB hash; PNG compression choices do not affect that hash. Old Phase 2 exports remain supported. Old records without a stored full-frame raw hash can be reconstructed but cannot retroactively prove that absent historical hash.

The writer lock allows one writer per data directory. Before generation, the next batch's high-water mark is durably reserved. Restart skips unconfirmed reserved indices; it does not repeat or count them. Complete-frame statistics and progress commit together. Crashes can therefore lose uncommitted observations, explicitly accounted as skipped, rather than bias counts by pretending they completed.

Required telemetry is checked **before CUDA initialization/autotuning**, then before tolerances, overflow tiles and periodically during CPU shape decoding. GPU 0 monitoring uses a two-second poll, stale-age default six seconds and thread-alive checks. Thermal cooldown also checks deadlines and freshness. Power/utilization controls are approximate application duty-cycle throttles, not device-wide hardware caps. `--allow-missing-telemetry` is an explicit opt-out; use required monitoring for unattended work. Remapped `CUDA_VISIBLE_DEVICES` is rejected to avoid monitoring the wrong GPU.

All normal exit paths close CUDA workspaces, free used/reserved CuPy pools and close SQLite/monitor resources. Abrupt process termination relies on OS/driver context cleanup; next startup reconciles persistent state.

## Reproduce validation and endurance

```powershell
venv\Scripts\python.exe validate_phase3.py
venv\Scripts\python.exe validate_phase3_runtime.py
venv\Scripts\python.exe benchmark_phase3.py --frames 1000 --output benchmarks\phase3_repeat.json
venv\Scripts\python.exe phase3.py run --data endurance --continuous --seconds 3600 --batch auto
venv\Scripts\python.exe phase3.py run --data endurance --continuous --seconds 86400 --resume
venv\Scripts\python.exe audit_phase3.py endurance --output endurance_audit.json
```

The validation suite uses temporary isolated directories, never production discovery populations. It covers all 19 fixed tetromino orientations/five free classes; all 63 pentomino orientations; representative sizes 6–8; disks, rings, square/rectangle/cross, staircase lines, symmetry controls, repetition, boundaries, colour drift, large uniform input, overflow, CPU-reference geometry, aggregate coverage, synthetic-art rejection, seed-separated calibration, clean exports, intent and process recovery, stale telemetry and thermal preflight, and legacy regeneration. See `PHASE3_RESULTS.md` for measured release results and actual completed soak durations. Hour/day commands are provided for further testing; they are not evidence that such durations have already completed.

## Remaining work

The hottest kernel is axial run-distribution scanning; it is the next optimization target after the measured row/column-local maximum optimization. Larger-shape exact geometry needs a bounded scalable method rather than silently raising current CPU limits. Better digital-circle controls, rotated rectangle descriptors and prespecified geometry null calibration would improve recognition. Empirical rarity should eventually use independent per-frame maxima and confidence intervals with an explicit sequential testing policy. Alternative sources can implement the source interface, but only the fast Philox source is implemented here. There is no neural recognizer, public website, or claim of semantic image recognition.
