"""Prepare geometry-only MP-20 caches. Never read energy/force/property labels."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time
import warnings

from ase import Atoms
from ase.data import atomic_numbers
from ase.neighborlist import primitive_neighbor_list
import numpy as np
from pymatgen.core import Structure
import torch

from .geometry import edge_geometry, query_layout, static_labels, LABEL_VERSION


def balanced_repetitions(cell, n_atoms, minimum):
    if n_atoms >= minimum:
        return (1, 1, 1)
    needed = int(np.ceil(minimum / n_atoms))
    lengths = np.linalg.norm(cell, axis=-1)
    choices = [
        rep
        for rep in itertools.product(range(1, needed + 1), repeat=3)
        if np.prod(rep) >= needed
    ]
    return min(choices, key=lambda rep: (np.prod(rep), np.ptp(np.log(lengths * rep))))


def prepare_atoms(atoms, structure_id, cutoff=5.0, sigma=None, min_atoms=8):
    """Geometry-only record usable for CIF or explicit-atom ASE inputs."""
    atoms = atoms.copy()
    pos, cell = atoms.positions, atoms.cell.array
    if len(atoms) == 0 or not np.isfinite(pos).all() or not np.isfinite(cell).all():
        raise ValueError("Empty structure or non-finite geometry")
    if np.any(atoms.numbers <= 0):
        raise ValueError("Unknown atomic identity")
    if atoms.pbc.any() and abs(np.linalg.det(cell)) < 1e-8:
        raise ValueError("Singular periodic cell")
    parent_atoms = len(atoms)
    repetitions = (1, 1, 1)
    if atoms.pbc.all():
        repetitions = balanced_repetitions(cell, len(atoms), min_atoms)
        atoms = atoms.repeat(repetitions)
    atoms.wrap()
    src, dst, shifts = primitive_neighbor_list(
        "ijS",
        atoms.pbc,
        atoms.cell.array,
        atoms.positions,
        cutoff,
        self_interaction=False,
    )
    edge_index = torch.from_numpy(np.stack((src, dst))).long()
    shifts = torch.from_numpy(shifts @ atoms.cell.array).double()
    positions = torch.from_numpy(atoms.positions.copy()).double()
    vectors = positions[edge_index[1]] - positions[edge_index[0]] + shifts
    d, e, w, dw_dd = edge_geometry(vectors, cutoff, sigma)
    z = torch.from_numpy(atoms.numbers.copy()).long()
    centers, query_z, edge_query = query_layout(z, edge_index)
    static = static_labels(e, w, edge_query, len(centers))
    # Geometry identity excludes sampled velocities. This fingerprint catches
    # literal duplicates, not every rotated/translated/crystallographic equivalent.
    frac = atoms.get_scaled_positions(wrap=True) if atoms.pbc.all() else atoms.positions
    rows = np.concatenate((atoms.numbers[:, None], np.round(frac, 8)), axis=1)
    rows = rows[np.lexsort(rows.T[::-1])]
    fingerprint = hashlib.sha256(
        np.round(atoms.cell.array, 8).tobytes() + rows.tobytes()
    ).hexdigest()
    record = {
        "structure_id": str(structure_id),
        "fingerprint": fingerprint,
        "parent_n_atoms": parent_atoms,
        "repetitions": list(map(int, repetitions)),
        "positions": positions,
        "cell": torch.from_numpy(atoms.cell.array.copy()).double(),
        "pbc": torch.from_numpy(atoms.pbc.copy()),
        "atomic_numbers": z,
        "masses": torch.from_numpy(atoms.get_masses()).double(),
        "edge_index": edge_index,
        "shifts": shifts,
        "d": d,
        "e": e,
        "w": w,
        "dw_dd": dw_dd,
        "center_index": centers,
        "query_z": query_z,
        "edge_query": edge_query,
        "static": static,
    }
    for key, value in record.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite {key}")
            record[key] = value.float()
    return record


def parse_cif(text):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        structure = Structure.from_str(text, fmt="cif", primitive=False)
    if not structure.is_ordered:
        raise ValueError("Mixed/partial occupancy")
    atoms = Atoms(
        numbers=[site.specie.Z for site in structure],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        pbc=True,
    )
    return atoms, sorted({str(w.message) for w in caught})


def _read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val"],
    )
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--min-atoms", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--extra-elements", nargs="*", type=int, default=[8, 14])
    parser.add_argument("--exclude-ids", type=Path, help="One MP material_id per line")
    args = parser.parse_args()
    if (
        args.shard_size < 1
        or args.min_atoms < 1
        or (args.limit_per_split is not None and args.limit_per_split < 1)
    ):
        parser.error("shard-size, min-atoms and limit-per-split must be positive")
    if args.cache_dir.exists() and any(args.cache_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty cache {args.cache_dir}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = {
        split: _read_csv(args.raw_dir / f"{split}.csv")
        for split in ("train", "val", "test")
    }
    id_sets = {
        split: {r["material_id"] for r in values} for split, values in rows.items()
    }
    for a, b in itertools.combinations(rows, 2):
        if id_sets[a] & id_sets[b]:
            raise ValueError(f"Material IDs overlap across {a}/{b}")
    excluded = set(args.exclude_ids.read_text().split()) if args.exclude_ids else set()
    # Only train metadata plus explicit downstream elements defines the vocabulary.
    elements = set(args.extra_elements)
    for row in rows["train"]:
        if row["material_id"] not in excluded:
            elements.update(
                atomic_numbers[s] for s in ast.literal_eval(row["elements"])
            )
    mapper = {z: i for i, z in enumerate(sorted(elements))}
    download_manifest = args.raw_dir / "download_manifest.json"
    manifest = {
        "label_version": LABEL_VERSION,
        "units": {"length": "Angstrom", "time": "fs", "mass": "amu"},
        "source": (
            json.loads(download_manifest.read_text())
            if download_manifest.exists()
            else {
                "files": {
                    s: hashlib.sha256(
                        (args.raw_dir / f"{s}.csv").read_bytes()
                    ).hexdigest()
                    for s in rows
                }
            }
        ),
        "atom_type_mapper": mapper,
        "cutoff": args.cutoff,
        "sigma": args.cutoff / 2 if args.sigma is None else args.sigma,
        "min_atoms": args.min_atoms,
        "limit_per_split": args.limit_per_split,
        "excluded_ids": sorted(excluded),
        "splits": {},
        "split_check": "all source material IDs disjoint; literal cached geometry fingerprints audited; crystallographic matching not performed",
    }
    fingerprints = {}
    started = time.perf_counter()
    with (args.cache_dir / "filter_log.jsonl").open("w") as filters:
        for split in args.splits:
            target_dir = args.cache_dir / split
            target_dir.mkdir()
            records, pending = [], []
            counts, elements_atoms, elements_structures, species_histogram = (
                Counter(),
                Counter(),
                Counter(),
                Counter(),
            )
            split_info = {"source_rows": len(rows[split]), "records": records}
            manifest["splits"][split] = split_info

            def flush():
                if not pending:
                    return
                shard = f"{split}/shard-{len(records) // args.shard_size:05d}.pt"
                torch.save(pending, args.cache_dir / shard)
                for offset, record in enumerate(pending):
                    records.append(
                        {
                            "structure_id": record["structure_id"],
                            "shard": shard,
                            "offset": offset,
                            "n_atoms": len(record["positions"]),
                            "n_edges": record["edge_index"].shape[1],
                            "n_queries": len(record["center_index"]),
                        }
                    )
                pending.clear()

            for index, row in enumerate(rows[split]):
                if args.limit_per_split is not None and index >= args.limit_per_split:
                    break
                sid = row["material_id"]
                try:
                    if sid in excluded:
                        raise ValueError("Explicitly excluded material ID")
                    atoms, parsing_warnings = parse_cif(row["cif"])
                    if not set(atoms.numbers).issubset(mapper):
                        raise ValueError(
                            "Element absent from training/downstream vocabulary"
                        )
                    record = prepare_atoms(
                        atoms, sid, args.cutoff, args.sigma, args.min_atoms
                    )
                    fp = record["fingerprint"]
                    if fp in fingerprints and fingerprints[fp][0] != split:
                        raise ValueError(
                            f"Literal geometry duplicate of {fingerprints[fp]}"
                        )
                    fingerprints[fp] = (split, sid)
                    pending.append(record)
                    counts["accepted"] += 1
                    counts["parent_atoms"] += record["parent_n_atoms"]
                    counts["cached_atoms"] += len(record["positions"])
                    counts["self_image_edges"] += int(
                        (record["edge_index"][0] == record["edge_index"][1]).sum()
                    )
                    counts["edges"] += record["edge_index"].shape[1]
                    for z, n in Counter(map(int, record["atomic_numbers"])).items():
                        elements_atoms[z] += n
                        elements_structures[z] += 1
                    species_histogram[len(set(atoms.numbers))] += 1
                    if parsing_warnings:
                        filters.write(
                            json.dumps(
                                {
                                    "split": split,
                                    "id": sid,
                                    "warnings": parsing_warnings,
                                }
                            )
                            + "\n"
                        )
                    if len(pending) >= args.shard_size:
                        flush()
                except (
                    ValueError,
                    KeyError,
                    RuntimeError,
                    np.linalg.LinAlgError,
                ) as exc:
                    counts["filtered"] += 1
                    filters.write(
                        json.dumps({"split": split, "id": sid, "reason": str(exc)})
                        + "\n"
                    )
                if (index + 1) % 1000 == 0:
                    print(
                        json.dumps({"split": split, "processed": index + 1, **counts}),
                        flush=True,
                    )
            flush()
            split_info.update(
                {
                    "counts": dict(counts),
                    "element_atoms": dict(elements_atoms),
                    "element_structures": dict(elements_structures),
                    "species_histogram": dict(species_histogram),
                }
            )
            if not records:
                raise ValueError(
                    f"No valid structures in {split}; inspect filter_log.jsonl"
                )
            (args.cache_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            print(json.dumps({"split": split, **counts}), flush=True)
    manifest["preprocessing_seconds"] = time.perf_counter() - started
    (args.cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
