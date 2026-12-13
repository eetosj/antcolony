"""Reproducible, public, uncredentialed inputs for the design experiments."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".research"
RAW = CACHE / "raw"
COMPILED = CACHE / "compiled"
RESULTS = ROOT / "experiments" / "results"
MALE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
LABELS = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/v3.2.0/supplemental_files/"
)


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str

    def path(self, download: bool = False) -> Path:
        target = RAW / self.name
        if not target.is_file() and download:
            RAW.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {self.name}", flush=True)
            with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                partial = Path(tmp) / self.name
                digest = hashlib.sha256()
                with urlopen(self.url, timeout=180) as response, partial.open("wb") as out:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        out.write(block)
                        digest.update(block)
                if digest.hexdigest() != self.sha256:
                    raise ValueError(f"Unexpected digest for {self.name}")
                partial.replace(target)
            return target
        if not target.exists():
            raise FileNotFoundError(f"{target} missing. Run inputs.py with the matching group.")
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != self.sha256:
                raise ValueError(
                    f"Digest mismatch for {target}. Check the source before replacing this file."
                )
        return target


def male(file: str, hash_: str) -> Source:
    return Source(file, MALE + file, hash_)


def zenodo(record: int, file: str, hash_: str) -> Source:
    return Source(file, f"https://zenodo.org/records/{record}/files/{file}?download=1", hash_)


SHIU = (
    "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/"
    "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/"
)


def shiu(file: str, hash_: str) -> Source:
    return Source(file.split("/")[-1], SHIU + file, hash_)


SOURCES = {
    "reference": {
        "cells630": shiu(
            "2023_03_23_completeness_630_final.csv",
            "e6b71e17671a9bdb05f55e4bc6774640a1418cb7a05125e0fc994ad40f9bfdfb",
        ),
        "graph630": shiu(
            "2023_03_23_connectivity_630_final.parquet",
            "94db8c650533bc36ffa3223f2e62325d5648b8d6bd31c3a4e1c804628c7557b3",
        ),
        "sugar": shiu(
            "results/example/sugarR.parquet",
            "83921d50089d966785e402d6c0e3be5ab3eba5beb680410a09c557b0f22dcc28",
        ),
        "sugar100": shiu(
            "results/example/sugarR_100Hz.parquet",
            "93722ec03c3faa5a85790d77ed16bdd7f1e38a7c847ed0bc3af3dc2e4d0c3d34",
        ),
        "cells783": shiu(
            "Completeness_783.csv",
            "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311",
        ),
        "graph783": shiu(
            "Connectivity_783.parquet",
            "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347",
        ),
    },
    "ants": {
        "visits": zenodo(
            10894114,
            "OpLan_D1_metadata.csv",
            "26cae24cd882e20b3fe4226504bd4b07c161525ea888e76103d07b34c075f230",
        ),
        "tracks": zenodo(
            10894114,
            "OpLan_D2_DLC_coordinates.zip",
            "f493a12528cf28195ccbaafe149a8a0913b32ffffb9f4066604f1f8bf53f796b",
        ),
        "fragments": zenodo(
            12073128,
            "CTA_D4_colony_foraging_dynamics_metadata.csv",
            "cfae36d7dcb7fb8b8e99ce31c680da863fe5447e6d9c6a128e33b4343617445f",
        ),
        "manual": zenodo(
            12073128,
            "CTA_D5_manual_ImageJ_ant_count_comparison.csv",
            "06decf3675c0bca1ab25d3551f1e8783a4a1141a40cc2256d2f3ba44125c293b",
        ),
        "counts": zenodo(
            12073128,
            "CTA_D6_ImageJ_ant_counts.zip",
            "f226d7d1e2c648034be068d25f6440795141e469213ad232bd0b25fea817f6e1",
        ),
        "phases": zenodo(
            12073128,
            "CTA_D7_colony_foraging_dynamics_phases.csv",
            "11ff16e5ceea1a7994790040c3b2120931043df02f6c03ace096e00ad2ed4637",
        ),
    },
    "male": {
        "labels": male(
            "body-annotations-male-cns-v1.0-minconf-0.5.feather",
            "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2",
        ),
        "nt": male(
            "body-neurotransmitters-male-cns-v1.0.feather",
            "95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621",
        ),
        "edges": male(
            "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
            "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1",
        ),
    },
    "fafb": {
        "labels": Source(
            "annotations.tsv",
            LABELS + "Supplemental_file1_neuron_annotations.tsv",
            "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd",
        ),
        "ids": zenodo(
            10676866,
            "proofread_root_ids_783.npy",
            "7c7b7e818e9232e5ab64793d52ba20574dbe9da3a6509fbc74193b0f259a01be",
        ),
        "edges": zenodo(
            10676866,
            "proofread_connections_783.feather",
            "24f960ae3e7d4f8cd30db3b62e99fb5179cc3d1e76d8c155bfb441e9737d3faf",
        ),
    },
}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=SOURCES, nargs="+")
    for group in cli.parse_args().group:
        for entry in SOURCES[group].values():
            print("Verified", entry.path(download=True))
