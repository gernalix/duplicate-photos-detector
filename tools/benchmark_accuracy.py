#!/usr/bin/env python3
"""Measure the existing detector on isolated, deterministic synthetic images."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import random
from resource import RUSAGE_SELF, getrusage
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

SEED = 20261202
FAMILIES = {"calibration": 4, "test": 6}
STAGES = ("sha256", "phash", "crop_hash", "detector", "openclip")
PHASH_LIMITS = (0, 2, 4, 6, 8, 10, 12)
CROP_RATES = (0.125, 0.1875, 0.25)
CROP_MINIMA = (1, 2, 3)
CLIP_LIMITS = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)
STRONG = {"EXACT", "SAME_IMAGE", "SCREEN_CAPTURE"}


def synthetic_scene(family, member):
    from PIL import Image, ImageDraw

    layout = random.Random(SEED + family)
    contents = random.Random(SEED * 2 + family * 101 + member)
    palette = [tuple(layout.randrange(30, 226) for _ in range(3)) for _ in range(7)]
    image = Image.new("RGB", (360, 270), palette[0])
    draw = ImageDraw.Draw(image)
    pattern = family % 4
    for i in range(1, 5):
        edge = 22 + i * 36 + layout.randrange(-10, 11)
        if pattern == 0:
            draw.rectangle((0, edge, 359, edge + 25), fill=palette[i])
        elif pattern == 1:
            draw.rectangle((edge, 0, edge + 30, 269), fill=palette[i])
        elif pattern == 2:
            draw.ellipse((edge, edge // 2, edge + 135, edge // 2 + 95), fill=palette[i])
        else:
            draw.polygon(((edge, 0), (359, edge), (edge, 269)), fill=palette[i])
    # Related scenes share the framing and palette, with independently drawn details.
    for i in range((16, 35, 56)[family % 3]):
        x, y = contents.randrange(15, 320), contents.randrange(15, 235)
        d = contents.randrange(6, 34)
        color = palette[contents.randrange(len(palette))]
        shape = (draw.rectangle, draw.ellipse, draw.line)[i % 3]
        shape((x, y, x + d, y + d), fill=color)
    return image


def variants(image):
    from PIL import Image, ImageDraw, ImageEnhance

    resampling = Image.Resampling
    w, h = image.size
    overlay = image.copy()
    ImageDraw.Draw(overlay).rectangle((w - 112, h - 42, w - 8, h - 8), fill=(18, 19, 20))
    return {
        "resize": image.resize((w // 2, h // 2), resampling.LANCZOS),
        "recompress": image,
        "crop_70pct": image.crop((28, 16, w - 20, h - 35)),
        "crop_35pct": image.crop((83, 61, 305, 214)),
        "color": ImageEnhance.Brightness(ImageEnhance.Color(image).enhance(0.35)).enhance(1.25),
        "overlay": overlay,
        "perspective": image.transform(
            image.size, Image.Transform.PERSPECTIVE,
            (1, 0.07, -12, -0.035, 0.96, 12, 0.00055, -0.00025), resampling.BICUBIC,
        ),
    }


def create_corpus(root):
    manifest = {}
    family = 0
    fingerprint = sha256()
    for split, count in FAMILIES.items():
        folder = root / split
        archives = folder / "archive"
        queries = folder / "query"
        archives.mkdir(parents=True)
        queries.mkdir()
        sources = {}
        cases = []
        for _ in range(count):
            family += 1
            for member in range(2):
                source = f"scene-{family:02d}-{member}"
                image = synthetic_scene(family, member)
                original = archives / f"{source}.png"
                image.save(original)
                sources[original.name] = family
                exact = queries / f"{source}-exact.png"
                shutil.copyfile(original, exact)
                cases.append({"query": exact.name, "source": original.name, "family": family,
                              "category": "exact"})
                for kind, transformed in variants(image).items():
                    if kind == "recompress":
                        path = queries / f"{source}-{kind}.jpg"
                        transformed.save(path, quality=34)
                    else:
                        path = queries / f"{source}-{kind}.png"
                        transformed.save(path)
                    cases.append({"query": path.name, "source": original.name, "family": family,
                                  "category": kind})
            novel = queries / f"scene-{family:02d}-novel.png"
            synthetic_scene(family, 2).save(novel)
            cases.append({"query": novel.name, "source": None, "family": family,
                          "category": "no_duplicate"})
        manifest[split] = {"archives": sources, "queries": cases}
        for path in sorted((*archives.iterdir(), *queries.iterdir())):
            fingerprint.update(str(path.relative_to(root)).encode())
            fingerprint.update(sha256(path.read_bytes()).digest())
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, fingerprint.hexdigest()


def pairs(data):
    for query in data["queries"]:
        for candidate, family in data["archives"].items():
            if candidate == query["source"]:
                kind = query["category"]
            else:
                kind = "similar_negative" if query["family"] == family else "other_negative"
            yield query["query"], candidate, candidate == query["source"], kind


@dataclass
class Timing:
    index_s: float = 0.0
    query_s: float = 0.0
    compare_s: float = 0.0


def score_hashes(mode, folder, data, timing):
    from duplicate_photos_detector.engine import MatchThresholds
    from duplicate_photos_detector import vision

    default_rate = MatchThresholds().crop_bit_error_rate

    def crop_score(query, candidate, rate):
        hits, mean = vision.crop_hash_metrics(query, candidate, bit_error_rate=rate)
        return [hits, mean if hits else None]

    if mode == "sha256":
        extract = vision.sha256_file
    elif mode == "phash":
        def extract(path):
            return str(vision.imagehash.phash(vision.load_rgb(path), hash_size=8))
    else:
        def extract(path):
            return str(vision.imagehash.crop_resistant_hash(
                vision.load_rgb(path), min_segment_size=500, segmentation_image_size=300,
            ))

    start = perf_counter()
    archive = {name: extract(folder / "archive" / name) for name in data["archives"]}
    timing.index_s = perf_counter() - start
    start = perf_counter()
    queries = {row["query"]: extract(folder / "query" / row["query"]) for row in data["queries"]}
    timing.query_s = perf_counter() - start
    start = perf_counter()
    if mode == "sha256":
        scores = [queries[q] == archive[c] for q, c, _, _ in pairs(data)]
    elif mode == "phash":
        scores = [int(vision.phash_distance(queries[q], archive[c])) for q, c, _, _ in pairs(data)]
    else:
        scores = [[crop_score(queries[q], archive[c], default_rate)]
                  for q, c, _, _ in pairs(data)]
    timing.compare_s = perf_counter() - start
    if mode == "crop_hash":
        for row, (q, c, _, _) in zip(scores, pairs(data), strict=True):
            for rate in CROP_RATES[:-1]:
                row.append(crop_score(queries[q], archive[c], rate))
    return scores


def score_detector(folder, data, timing):
    from duplicate_photos_detector.engine import DuplicatePhotoEngine

    detector = DuplicatePhotoEngine(folder / "index.sqlite3")
    start = perf_counter()
    stats = detector.index_archive(folder / "archive")
    timing.index_s = perf_counter() - start
    assert stats.indexed == len(data["archives"]) and not stats.failed, stats.failures
    start = perf_counter()
    results = {}
    top1 = []
    for case in data["queries"]:
        query = case["query"]
        ranked = detector.search(folder / "query" / query, top=len(data["archives"]))
        assert len(ranked) == len(data["archives"])
        results[query] = {Path(item.path).name: item for item in ranked}
        top1.append([Path(ranked[0].path).name, ranked[0].classification])
    timing.query_s = perf_counter() - start
    scores = []
    for query, candidate, _, _ in pairs(data):
        result = results[query][candidate]
        scores.append({
            "strong": result.classification in STRONG,
            "sha": result.sha_equal, "phash": int(result.phash_distance),
            "crop": [result.crop_regions, result.crop_average_distance if result.crop_regions else None],
            "geometry": asdict(result.geometry),
        })
    return scores, top1


def score_openclip(folder, data, timing, embedder):
    from duplicate_photos_detector.embeddings import nearest_embeddings, vector_to_blob
    from duplicate_photos_detector.vision import load_rgb

    start = perf_counter()
    gallery = []
    names = list(data["archives"])
    for index, name in enumerate(names):
        vector = embedder.encode(load_rgb(folder / "archive" / name))
        gallery.append((index, vector_to_blob(vector), len(vector)))
    timing.index_s = perf_counter() - start
    scores = {}
    for case in data["queries"]:
        name = case["query"]
        start = perf_counter()
        vector = embedder.encode(load_rgb(folder / "query" / name))
        timing.query_s += perf_counter() - start
        start = perf_counter()
        scores[name] = dict(nearest_embeddings(vector, gallery, len(gallery)))
        timing.compare_s += perf_counter() - start
    by_name = {name: i for i, name in enumerate(names)}
    return [scores[q][by_name[c]] for q, c, _, _ in pairs(data)]


def worker(mode, root):
    start = perf_counter()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    import cv2

    cv2.setNumThreads(2)
    cv2.setRNGSeed(SEED)
    embedder = None
    if mode == "openclip":
        from duplicate_photos_detector.embeddings import OpenClipEmbedder
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        embedder = OpenClipEmbedder()
        assert embedder.device == "cpu"
    result = {"startup_s": perf_counter() - start, "splits": {}}
    for split, data in manifest.items():
        folder = root / split
        timing = Timing()
        top1 = None
        if mode == "detector":
            scores, top1 = score_detector(folder, data, timing)
        elif mode == "openclip":
            scores = score_openclip(folder, data, timing, embedder)
        else:
            scores = score_hashes(mode, folder, data, timing)
        result["splits"][split] = {"scores": scores, "time": asdict(timing), "top1": top1}
    result["wall_s"] = perf_counter() - start
    result["peak_rss_mib"] = getrusage(RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(result, allow_nan=False))


def evaluate(labeled_pairs, predictions):
    groups = {}
    for (_, _, actual, category), predicted in zip(labeled_pairs, predictions, strict=True):
        key = ("tp" if predicted else "fn") if actual else ("fp" if predicted else "tn")
        for group in ("all", category):
            counts = groups.setdefault(group, dict.fromkeys(("tp", "fp", "tn", "fn"), 0))
            counts[key] += 1
    for counts in groups.values():
        tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
        counts["precision"] = tp / (tp + fp) if tp + fp else None
        counts["recall"] = tp / (tp + fn) if tp + fn else None
        counts["fpr"] = fp / (fp + tn) if fp + tn else None
    return groups


def summarize(manifest, results):
    from duplicate_photos_detector.engine import DuplicatePhotoEngine, MatchThresholds
    from duplicate_photos_detector.vision import GeometryStats

    defaults = MatchThresholds()
    labels = {split: list(pairs(data)) for split, data in manifest.items()}
    crop_indexes = {rate: index for index, rate in enumerate(
        (defaults.crop_bit_error_rate, *CROP_RATES[:-1])
    )}

    def predictions(mode, split, threshold):
        scores = results[mode]["splits"][split]["scores"]
        if mode == "sha256":
            return scores
        if mode == "phash":
            return [value <= threshold for value in scores]
        if mode == "crop_hash":
            cutoff, rate = threshold
            return [value[crop_indexes[rate]][0] >= cutoff for value in scores]
        if mode == "openclip":
            return [value >= threshold for value in scores]

        phash, cutoff, rate = threshold
        # The gallery is below both candidate caps, so replay can reuse the same
        # production geometry for every threshold without changing candidate membership.
        classifier = SimpleNamespace(thresholds=MatchThresholds(
            phash_same=phash, crop_region_cutoff=cutoff, crop_bit_error_rate=rate,
        ))
        crops = results["crop_hash"]["splits"][split]["scores"]
        return [
            DuplicatePhotoEngine._classify(
                classifier, sha_equal=row["sha"], phash_dist=row["phash"],
                crop_regions=hits, crop_avg=mean if mean is not None else float("inf"),
                geometry=GeometryStats(**row["geometry"]), embedding_similarity=None,
            )[0] in STRONG for row, (hits, mean) in zip(
                scores, (crop[crop_indexes[rate]] for crop in crops), strict=True,
            )
        ]

    baseline = {
        "sha256": None, "phash": defaults.phash_same,
        "crop_hash": (defaults.crop_region_cutoff, defaults.crop_bit_error_rate),
        "detector": (defaults.phash_same, defaults.crop_region_cutoff, defaults.crop_bit_error_rate),
        "openclip": defaults.embedding_similar,
    }
    grids = {
        "sha256": (None,), "phash": PHASH_LIMITS,
        "crop_hash": list(product(CROP_MINIMA, CROP_RATES)),
        "detector": list(product(PHASH_LIMITS, CROP_MINIMA, CROP_RATES)),
        "openclip": CLIP_LIMITS,
    }
    report = {}
    for split, data in manifest.items():
        assert len(data["archives"]) <= min(defaults.geometry_candidates, defaults.hash_candidates)
        records = {mode: result["splits"][split]["scores"] for mode, result in results.items()}
        for i, row in enumerate(records["detector"]):
            _, _, same_image, category = labels[split][i]
            assert row["sha"] == records["sha256"][i] == (same_image and category == "exact")
            assert row["phash"] == records["phash"][i]
            assert row["crop"] == records["crop_hash"][i][0]
        assert predictions("detector", split, baseline["detector"]) == [
            row["strong"] for row in records["detector"]
        ]
    for mode in results:
        grid = []
        for threshold in grids[mode]:
            groups = evaluate(labels["calibration"], predictions(mode, "calibration", threshold))
            grid.append((threshold, groups["all"]))
        selected, _ = min(grid, key=lambda row: (
            row[1]["fp"], -row[1]["tp"], row[0] != baseline[mode],
        ))
        report[mode] = {"calibration_grid": grid}
        for kind, threshold in (("default", baseline[mode]), ("selected", selected)):
            flags = predictions(mode, "test", threshold)
            report[mode][kind] = {"threshold": threshold, "test": evaluate(labels["test"], flags)}
            if mode == "openclip":
                accepted = results["detector"]["splits"]["test"]["scores"]
                # Semantic fallback marks visually similar candidates for manual review.
                unmatched = [not item["strong"] for item in accepted]
                report[mode][kind]["fallback_test"] = evaluate(
                    [item for item, keep in zip(labels["test"], unmatched, strict=True) if keep],
                    [flag for flag, keep in zip(flags, unmatched, strict=True) if keep],
                )
    top1 = results["detector"]["splits"]["test"]["top1"]
    cases = manifest["test"]["queries"]
    report["detector"]["default_top1"] = {
        "positive_correct": sum(case["source"] == name and classification in STRONG
                                for case, (name, classification) in zip(cases, top1, strict=True)),
        "positive_total": sum(case["source"] is not None for case in cases),
        "novel_wrong": sum(case["source"] is None and classification in STRONG
                           for case, (_, classification) in zip(cases, top1, strict=True)),
        "novel_total": sum(case["source"] is None for case in cases),
    }
    report["geometry"] = evaluate(labels["test"], [
        row["geometry"]["good_matches"] >= defaults.geometry_min_good
        and row["geometry"]["inliers"] >= defaults.geometry_min_inliers
        and row["geometry"]["inlier_ratio"] >= defaults.geometry_min_ratio
        for row in results["detector"]["splits"]["test"]["scores"]
    ])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip", action="store_true", help="use only the existing offline model cache")
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                              "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2"))
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    # Keep SQLite beneath the invoking user's trusted working directory.
    with TemporaryDirectory(prefix=".duplicate-accuracy-", dir=Path.cwd().resolve()) as directory:
        root = Path(directory)
        manifest, fingerprint = create_corpus(root)
        results = {}
        python = [sys.executable, "-B"]
        if sys.flags.no_site:
            python.append("-S")
        for mode in STAGES if args.openclip else STAGES[:-1]:
            print(f"Measuring {mode}", file=sys.stderr, flush=True)
            completed = subprocess.run(
                [*python, __file__, "--worker", mode, directory],
                env=env, check=True, stdout=subprocess.PIPE, text=True,
            )
            results[mode] = json.loads(completed.stdout)
        packages = ["Pillow", "ImageHash", "numpy", "opencv-python-headless"]
        if args.openclip:
            packages.extend(("torch", "torchvision", "open-clip-torch"))
        report = {
            "seed": SEED, "corpus_sha256": fingerprint, "ground_truth": manifest,
            "python": sys.version.split()[0], "packages": {name: version(name) for name in packages},
            "metrics": summarize(manifest, results), "measurements": results,
        }
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(encoded, encoding="utf-8")
        else:
            print(encoded, end="")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]))
    else:
        main()
