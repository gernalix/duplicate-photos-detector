# duplicate-photos-detector

Local reverse-image matcher for a personal photo archive. It is designed for cases where the same underlying photo may reappear later after recompression, resizing, cropping, or being photographed from a screen.

The tool does **not** identify people and does **not** perform face recognition. It answers the narrower question: “Have I already seen this same underlying image, or something visually similar?”

## Find the right section

| If you need to… | Read |
| --- | --- |
| Interpret a match | [Matching pipeline and result classes](#matching-pipeline), plus [timestamp limits](#first-seen-timestamps) when reporting when it appeared. |
| Find a duplicate or all strong occurrences | [Find](#find-whether-a-query-image-already-exists) or [group](#group-every-strong-occurrence); [similar](#ask-only-for-nearest-visual-candidates) is not proof of a duplicate. |
| Review a borderline match | [Private diagnostics](#generate-visual-diagnostics) and [thresholds](#thresholds). |
| Keep the index current without busy polling | [Incremental indexing](#keep-the-index-updated) and [Fedora templates](#fedora-indexing). Use one trigger per archive. |
| Check accuracy or cost without real photos | [Synthetic benchmark](#measure-accuracy-on-synthetic-images) and [tests](#tests). |
| Change source or install anything | [Agent procedure](#procedura-per-agenti) and [privacy](#privacy); [install](#install) is separate from tests. |

## Matching pipeline

1. **SHA-256** — exact byte-for-byte duplicates.
2. **pHash** — recompressed/resized/lightly edited copies.
3. **Crop-resistant hash** — cropped variants using ImageHash multi-hashes.
4. **SIFT + RANSAC homography** — geometric verification for perspective changes, including photos of a display.
5. **Optional OpenCLIP embedding** — local fallback for visually similar images. This is not treated as proof of identity.
6. **Optional FAISS** — accelerates embedding nearest-neighbour search for larger archives.

Results are classified as:

- `EXACT`: same file bytes.
- `SAME_IMAGE`: strong evidence for the same underlying photograph after ordinary transformations.
- `SCREEN_CAPTURE`: strong geometric match plus perspective evidence consistent with photographing/reprojecting the source image.
- `VISUALLY_SIMILAR`: semantic/visual similarity only; manual confirmation required.
- `NO_MATCH`: no sufficiently strong evidence.

## Privacy

Everything is local. The SQLite index stores paths, hashes, timestamps, dimensions and optional embedding vectors. Original photos stay in the archive directory and are never copied into the repository or uploaded by this program.

OpenCLIP weights may need to be downloaded once by the upstream library. After the weights are cached, matching itself is local.

## Install

Python 3.11+ is recommended.

```bash
git clone https://github.com/gernalix/duplicate-photos-detector.git
cd duplicate-photos-detector
python3 -m pip install --user --break-system-packages .
```

Optional embedding support:

```bash
python3 -m pip install --user --break-system-packages '.[embed]'
```

Optional FAISS acceleration:

```bash
python3 -m pip install --user --break-system-packages '.[embed,faiss]'
```

## Commands

On the managed Fedora host, both command names use the flat package target
updated by FEU. The embedding path uses the official CPU wheels for Torch
and Torchvision, OpenCLIP, Faiss and a local copy of the documented model.
The launcher holds the dependency lock throughout the command.

The package installs both `grindr-photo` and the generic alias `duplicate-photo`.

### Measure accuracy on synthetic images

From the repository root on managed Fedora:

```bash
runtime="$HOME/.local/share/duplicate-photos-detector"
export PYTHONPATH="$PWD/src:$runtime/packages"
export HF_HOME="$runtime/model-cache" HF_HUB_CACHE="$runtime/model-cache/hub"
nice -n 15 ionice -c 3 flock -sn -E 75 --no-fork "$runtime/.dependency-update.lock" \
  /usr/bin/python3 -S -B tools/benchmark_accuracy.py --output /tmp/duplicate-accuracy.json
```

In an environment where the project and its dependencies are already
installed, run `python3 tools/benchmark_accuracy.py`. Add `--openclip` when
the default model is already cached and the host has room for a separate CPU
inference pass. The run uses offline mode, at most two configured compute
threads, and one image per OpenCLIP inference. Run it outside other semantic
workloads. The benchmark creates its own images and SQLite index in a private
temporary directory and removes them at exit.

The JSON includes explicit query/source labels, a corpus fingerprint and
dependency versions. Calibration and test use disjoint scene families
(8 and 12 source images). Each source yields eight duplicate variants.
Each family also contributes a query with no duplicate in the gallery.
Every query is compared to the full gallery of its split. A separately
drawn scene in the same family is a hard negative.

Threshold selection minimizes calibration false positives first, then
maximizes true positives. Ties favor the existing default, then the first
configuration in the listed grid. The JSON reports default and selected
test confusion counts by category. OpenCLIP scores are also evaluated on
pairs the detector did not accept, where they can only flag visual
similarity for review. Peak RSS is per worker across both splits and
includes its libraries. The detector's query time includes ranking, and
its geometry is evaluated within that time. The small synthetic gallery
fits within both candidate caps, so this run does not measure large-archive
candidate loss.

### Index an archive

```bash
grindr-photo index ~/Pictures/GrindrPhotos
```

The default database is:

```text
~/.local/share/duplicate-photos-detector/index.sqlite3
```

Indexing is incremental. Unchanged files are skipped.
Archive indexing and matching read regular files below the recorded archive
root. Symbolic links are skipped, and legacy index rows outside their root
are ignored. Reindex changed files before searching them again. An exact
match also checks the current bytes against the query digest.

The SQLite database and its sidecars use owner-only permissions. Custom
database and diagnostics directories must be owned by the caller and
protected against writes by other users. Image decoding accepts up to
64 mebipixels per image.

To calculate OpenCLIP embeddings while indexing:

```bash
grindr-photo index ~/Pictures/GrindrPhotos --embeddings
```

### Find whether a query image already exists

```bash
grindr-photo find ~/Downloads/query.jpg
```

The report includes:

- match class and confidence;
- archive path;
- earliest known appearance;
- pHash distance;
- crop-resistant matching regions;
- SIFT/RANSAC inliers and inlier ratio;
- perspective strength;
- optional embedding similarity;
- a compact timeline of strong matching occurrences.

### Generate visual diagnostics

```bash
grindr-photo find ~/Downloads/query.jpg --diagnostics ~/tmp/photo-match
```

For the strongest results this writes:

- a side-by-side query/archive comparison;
- a SIFT feature-match image showing geometrically verified correspondences.

Diagnostic files are published atomically with owner-only permissions.

This is intended for manual validation of borderline matches.

### Group every strong occurrence

```bash
grindr-photo group ~/Downloads/photo.jpg
```

`group` broadens the hash/crop scan across the whole index, applies geometric verification to plausible candidates, and prints every strong `EXACT`, `SAME_IMAGE` or `SCREEN_CAPTURE` occurrence it finds, together with the occurrence count, earliest appearance and timeline. This is the command to use when the main question is “when have I already seen this underlying photo?”

### Ask only for nearest visual candidates

```bash
grindr-photo similar ~/Downloads/query.jpg --top 10
```

With an embedding-enabled index:

```bash
grindr-photo similar ~/Downloads/query.jpg --top 10 --embeddings
```

### Keep the index updated

For archives that change only occasionally, run incremental indexing periodically instead of keeping a polling process resident:

```bash
grindr-photo index ~/Pictures/GrindrPhotos --prune
```

The Fedora templates below run that command every 5 minutes. Unchanged images are skipped, while `--prune` removes index rows for files that were deleted or moved.

The interactive `watch` command is still available when near-immediate updates are temporarily useful:

```bash
grindr-photo watch ~/Pictures/GrindrPhotos --interval 10
```

`watch` recursively scans the archive on every interval, so it is not the recommended always-on mode for a mostly static archive. If another importer owns creation of archive files, invoking `grindr-photo index ... --prune` once after a successful import is even cheaper than periodic polling.

## First-seen timestamps

For each file the index tries, in order:

1. EXIF `DateTimeOriginal` when present;
2. filesystem modification time;
3. current indexing time.

When a path is re-indexed, an earlier already-known first-seen value is preserved. Search results can therefore tell you approximately when an image first entered the archive even if the current query was received much later.

These timestamps are evidence from the local archive, not timestamps from Grindr and not a link to a Grindr conversation.

## Screen photographs

A photo of a monitor/phone display often defeats exact hashes and can weaken perceptual hashes because of perspective, borders, glare, moiré and resampling. SIFT feature correspondences followed by a RANSAC homography are therefore used as a geometric verification stage.

`SCREEN_CAPTURE` is intentionally conservative: it requires a strong geometric match and measurable projective distortion. A front-on display photo may instead be classified as `SAME_IMAGE`, which is still the desired answer.

## Thresholds

Defaults are deliberately conservative and live in `MatchThresholds` in `engine.py`. They should be calibrated against representative real archive examples before treating confidence labels as stable. The CLI exposes the most useful pHash and geometry limits.

No threshold should be interpreted as proof that two different photographs depict the same person.

## Tests

```bash
pytest
```

The automated suite covers exact duplicates, re-encoding/resizing, crop-resistant hashing, database indexing and geometric verification on synthetic transformed images.

## Fedora indexing

The repository includes user-systemd templates:

- `systemd/duplicate-photos-detector-index.service.template`: one incremental indexing pass with pruning.
- `systemd/duplicate-photos-detector-index.timer.template`: starts the service after login and then every 5 minutes.
- `systemd/duplicate-photos-detector-watch.service.template`: always-on archive watcher with systemd restart.

Copy the chosen unit or timer pair into `~/.config/systemd/user/` without the `.template` suffix and replace `__ARCHIVE_DIR__` and `__DB_PATH__`. For the always-on watcher:

```bash
systemctl --user daemon-reload
systemctl --user enable --now duplicate-photos-detector-watch.service
```

Run either the watcher or the periodic timer for one archive, not both. Machine-specific paths and activation remain local to Fedora.

Installation, model caching, real-photo calibration and service activation require a separately authorized local-Fedora runtime task where the archive actually exists. Offline source validation neither performs those operations nor requires the retired C2/C3 roadmap.

## Procedura per agenti

1. **Prepara.** Apri `AGENTS.md` e `project-capsule.yaml` nella radice; verifica con `git status --short --branch` e `git rev-parse HEAD` quale sorgente stai leggendo.
2. **Esegui.** Parti da immagini sintetiche per distinguere duplicati esatti, copie trasformate e falsi positivi. Verifica il modello e la libreria di embedding nel caso di una regressione della fase di indice. Per una libreria reale delimita la radice e il catalogo autorizzati. Convalida manualmente un campione di gruppi prima di qualsiasi azione sugli originali.
3. **Valida.** Per una modifica esegui `mv-workflow plan --base origin/<ramo-canonico>` e `mv-workflow check --mapped --base origin/<ramo-canonico>` da quel worktree. Sostituisci `<ramo-canonico>` con il ramo indicato dal progetto. Se il piano segnala un percorso senza verifica, esegui il controllo pertinente definito nella capsula e registra il motivo della scelta. Per una regressione generale usa `mv-workflow check --select test_full`.
4. **Registra.** Registra SHA, comando, exit code e prova osservata. Usa `PASS_LOCAL` per i controlli riusciti su Fedora. Riporta a parte il riscontro operativo eventualmente richiesto e il punto esatto da cui riprendere in caso di blocco.
