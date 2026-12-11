# Phase 4 desktop

Double-click **Launch ImgReborn.cmd**, or run `venv\Scripts\python.exe phase4.py gui`. Start exploration from the GUI; closing the GUI leaves its independent engine running.

See [Phase 4 guide and commands](README_PHASE4.md), [measured results and limitations](PHASE4_RESULTS.md), and [interface screenshots](validation/phase4_screenshots/). Original scientific data and the earlier engines remain preserved.

# ImageEntropy

### An exploration of order within randomness.

**ImageEntropy** is an independent computational research and experimental art project investigating the spontaneous appearance of spatial structures in pseudorandom RGB images.

Its application, **ImgReborn**, continuously generates 1920 × 1080 images, examines their pixels for statistically interesting configurations, records observations, and preserves access to exceptional discoveries.

The generator is not instructed to create anything recognizable. There is no reference image, learned representation, prompt, or preference for a particular composition. The observer searches for structure; the generator remains independent of that search.

> The objective is not to teach randomness how to create order, but to observe the order it can produce without instruction.

## Origins

The project began in 2021 as a small Python experiment inspired by the infinite monkey theorem. If random characters can theoretically reproduce a meaningful text, what might random pixels produce?

A photograph, a letter, a geometric figure, an unfamiliar composition, or something that has never been imagined could all be described as arrangements of pixels. The difficulty is not describing these possibilities, but encountering them and recognizing them within an overwhelmingly large space of alternatives.

Years later, the original experiment was revived as a GPU-accelerated research instrument, combining computational geometry, statistical observation, reproducible generation, persistent archival storage and human artistic curation.

The original question remains unchanged: **what happens if we keep looking?**

## The space of possibility

A Full HD RGB image contains 2,073,600 pixels. Each pixel has 16,777,216 possible 24-bit RGB values. Under an ideal independent uniform model, the number of possible images is therefore:

$$
(2^{24})^{1920\times1080}=2^{49,766,400}\approx10^{14,981,178.4}
$$

Every specific image has the same probability under that ideal model. However, classes of images have different probabilities because they contain different numbers of possible arrangements. A coherent geometric structure is generally much less common than an unconstrained arrangement of pixels.

Exhaustive exploration is not a realistic objective. Nor is the project a promise that every image can be reached by its implemented pseudorandom generator: finite generator state and stream construction constrain the accessible space.

The experiment instead samples that space and studies what becomes observable within a finite computational budget. An extraordinary discovery need not be preceded by progressively less extraordinary discoveries.

## Why this matters

### Scientific exploration

ImageEntropy provides a platform for investigating spatial statistics in pseudorandom fields: connected components, colour coherence, geometric configurations, extreme observations and the relationship between theoretical expectations and empirical frequencies.

Its value is not contingent on discovering an unprecedented image. Building a reproducible instrument, validating its observations and studying the performance of its algorithms are research objectives in their own right.

Future controlled comparisons between generators could make the project useful as a specialized spatial randomness-testing platform. It is not currently a substitute for established randomness-testing suites or a certification of cryptographic security.

### Computational art

ImageEntropy explores an alternative to intentional image synthesis. Instead of asking a model to produce a desired composition, it searches images that were generated without knowledge of the desired result.

The observer and human curator still influence which images are selected, interpreted and displayed. The resulting collection is therefore curated, not an unbiased sample of all generated images. That distinction is central to the project.

A discovery may be scientifically unusual without being visually compelling, or visually compelling without having a particularly rare statistical signature. Both are worth preserving, but they are not interchangeable.

### Engineering research

The experiment also presents an interesting computational problem: how efficiently can a machine examine enormous quantities of mostly unstructured data while remaining sensitive to rare exceptions?

GPU kernels, sparse connectivity, memory traffic, statistical aggregation, reproducibility and sustained thermal performance all become part of the research instrument.

## Research scope

| Area | Objective |
| --- | --- |
| Random generation | Generate independent pseudorandom RGB fields without target-conditioned synthesis. |
| Spatial observation | Examine neighbouring-pixel relationships, connected components and axial runs. |
| Colour coherence | Distinguish local edge similarity from whole-component colour range. |
| Computational geometry | Describe shape, symmetry, circularity, rectangularity, elongation and other measurable properties. |
| Shape classification | Identify supported geometric categories and canonical polyominoes. |
| Statistical analysis | Accumulate distributions, occurrence counts, record progression and qualified rarity estimates. |
| Reproducibility | Recover archived frames from their generation provenance and verify original pixels. |
| Artistic curation | Preserve exceptional compositions, including manually selected regions and human interpretations. |
| Performance | Maximize scientifically valid exploration throughput and measure computational efficiency. |

## How it works

```mermaid
flowchart TD
    A[Deterministic pseudorandom RGB generation] --> B[GPU spatial observation]
    B --> C[Connectivity and line analysis]
    C --> D[Geometry and statistical aggregation]
    D --> E[Persistent scientific archive]
    D --> F[Discovery and record selection]
    F --> E
    E --> G[ImgReborn desktop explorer]
    G --> H[On-demand original reconstruction]
    G --> I[Human curation and artwork export]
```

### Generation

The current engine uses counter-based Philox generation. Stream identity, seed, frame index and generator configuration provide the provenance required for deterministic reconstruction. CPU reconstruction has been tested against GPU-generated pixels.

The standard exploration canvas is deliberately kept at 1920 × 1080. Smaller images could still contain interesting local structures, but would remove the possibility of discovering a native Full HD composition.

### Observation

The engine examines four-neighbour connectivity at configurable RGB edge tolerances, with established experiments using 0, 8, 16 and 24. It measures eligible connected components and axial line distributions, then calculates supported geometric descriptors.

Neighbour-to-neighbour similarity does not imply that all pixels in a component share a narrow colour range. Whole-component colour coherence is recorded separately.

### Statistics and selection

Scientific aggregation is separate from discovery selection. The engine collects defined observation statistics without requiring every observed component to become an archived artwork.

Exact probabilities, conservative bounds, empirical frequencies and heuristic geometry or art scores must be distinguished. Multiple comparisons, overlapping components, nested tolerances and observation denominators matter when interpreting rarity.

### Archival and exploration

Archived physical discoveries receive permanent serial numbers. Multiple scientific records can reference the same component without duplicating its identity. Distinct components within a frame remain distinct.

Metadata-first archival and deterministic reconstruction avoid permanently storing every generated image. Original artwork can be preserved explicitly, while crops and annotations can be produced on demand.

The desktop application is designed around an independently running engine, allowing exploration to continue while the interface is closed.

## Application features

- Live exploration dashboard and hardware telemetry.
- Persistent scientific statistics and record history.
- Discovery browsing with stable serial numbers and deduplication.
- Canonical shape exploration.
- Original-image reconstruction and pixel-preserving inspection.
- Clean and annotated export options.
- Bookmarks, titles, notes, tags and collections.
- Manual selection of interesting regions beyond detected components.
- Configurable thermal and storage policies.
- Independent engine operation, checkpointing and recovery.

Phase 4 introduces the desktop exploration and curation interface. Final regression and endurance validation is ongoing at the time of writing.

## Experimental results

An early Phase 3 exploration of 18,138 Full HD frames examined 37,610,956,800 pixels. The dashboard reported 194,419 eligible components across its observation populations; this is not a count of deduplicated physical discoveries.

Recent Phase 4 development benchmarks reported approximately 153 FPS for CLI-only operation and 153 FPS with an idle dashboard on an NVIDIA GeForce RTX 2070 SUPER. An optimized axial line kernel reduced its reported time from approximately 3.55 ms to 0.85 ms per frame in a separate benchmark.

These are development measurements, not guaranteed sustained performance. Thermal pauses, workload, configuration and hardware affect throughput. See the project benchmark and validation reports for experimental details.

## Scientific principles

1. **Do not bias generation toward desired discoveries.**
2. **Preserve original pixels.** No enhancement, denoising or interpolation is applied to archived originals.
3. **Separate observation from interpretation.** Human meaning and algorithmic classification are different layers.
4. **Preserve provenance.** A discovery should be reconstructable wherever sufficient generator information exists.
5. **Report uncertainty.** A heuristic score is not a calibrated probability, and an unusual observation alone does not demonstrate a generator defect.
6. **Validate before optimizing.** Performance improvements must preserve the intended observation semantics.
7. **Account for incomplete exploration.** Skipped or unconfirmed frames must not be reported as successfully observed.
8. **Keep historical evidence.** Preserve benchmark results, detector versions and scientific baselines.

## Limitations

- The implemented generator is deterministic and does not provide fresh physical entropy.
- Current geometric observation primarily concerns connected structures and axial runs; disconnected compositions and semantic objects may escape detection.
- Shape classification is heuristic in places, and geometric rarity is not universally calibrated.
- Extreme-event extrapolations from small samples are uncertain.
- Archived specimens are selected observations, not a complete record of every generated image or component.
- Finite tests cannot establish indefinite operational stability or prove the statistical quality of a generator.
- No recognizable image, scientific breakthrough or particular discovery is guaranteed.

## Technical direction

The immediate priority is a reliable, efficient single-machine research instrument. Planned performance investigations include shared tolerance calculations, sparse graph processing, native SIMD CPU exploration, asynchronous aggregation and memory-resident working data where profiling justifies them.

The standard Full HD canvas and scientific observation semantics will be retained. Distributed infrastructure, additional GPUs and semantic recognition are outside the immediate optimization scope.

Performance will be evaluated using sustained frames per second, pixels examined per second, resource utilization and, where measurable, energy efficiency.

## Running the project

The project targets a local Python/CUDA environment with a Windows-compatible desktop application. The repository includes implementation-specific documentation, requirements, validation scripts and benchmark utilities.

For the established Phase 3 CLI, from the project directory:

```powershell
venv\Scripts\python.exe phase3.py run --continuous
```

Consult `README_PHASE3.md`, `PHASE3_RESULTS.md` and the Phase 4 documentation for configuration, installation, GUI launch instructions and validation details appropriate to the checked-out version. Review thermal and storage settings before unattended operation.

## Project status

Independent research and experimental art software, under active development. Historical implementations, benchmark results and validation evidence are retained to support reproducibility and comparison.

## A final thought

The vast majority of generated images will never be seen. Most observations will be ordinary. Some will become statistics, some will become records, and a few may become art.

The experiment does not require the extraordinary to happen. It requires only that the possibility remains open, and that there is an instrument watching when it does.

**Generate randomness. Discover order. Preserve the extraordinary.**
