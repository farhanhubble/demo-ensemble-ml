"""
Transform the source insurance dataset into a travel-claims style dataset.

Source file: data/insurance.csv
Output file: data/travel_claims.csv

Columns in the output match the narrative in background.md:
- age: copied directly from source
- sex: copied directly from source (0/1)
- destination: deterministic integer derived from region + row index
- length: synthetic trip duration in days derived from charges
- air/land/sea: travel mode flags derived from existing signals
- health: normalized health score derived from BMI, smoker status, and children
- claim: copied from insuranceclaim
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable, Iterator, Tuple


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "insurance.csv"
DEST = ROOT / "data" / "travel_claims.csv"


def destination_code(region: int, row_idx: int) -> int:
    """Deterministically generate a destination code between 100 and 355."""
    digest = hashlib.sha256(f"{region}-{row_idx}".encode()).digest()
    return 100 + digest[0]


def trip_length_days(charges: float) -> int:
    """Map insurance charges to a 3-30 day trip duration."""
    return int((charges / 1000) % 28) + 3


def travel_modes(region: int, children: int, charges: float, bmi: float) -> Tuple[int, int, int]:
    """
    Derive travel mode flags.
    - air: higher spenders or coastal regions likely to fly
    - land: families or mid-range spenders lean on land travel
    - sea: heavier BMI or non-flying travelers pick up a sea leg
    """
    air = 1 if charges >= 15000 or region in {0, 1} else 0
    land = 1 if children > 0 or 6000 <= charges < 20000 or region in {1, 2} else 0
    sea = 1 if (bmi >= 32 and air == 0) or (region == 3 and air == 0) else 0
    return air, land, sea


def health_score(bmi: float, smoker: int, children: int) -> float:
    """
    Produce a 0-1 health score:
    - lower BMI helps, higher BMI hurts
    - smoking penalizes
    - additional children slightly reduce available energy for travel
    """
    base = 1.2 - (bmi / 45) - (0.28 * smoker) - (0.02 * children)
    score = max(0.05, min(1.0, base))
    return round(score, 3)


def transform_rows(rows: Iterable[dict]) -> Iterator[list]:
    for idx, row in enumerate(rows):
        age = int(row["age"])
        sex = int(row["sex"])
        bmi = float(row["bmi"])
        children = int(row["children"])
        smoker = int(row["smoker"])
        region = int(row["region"])
        charges = float(row["charges"])
        claim = int(row["insuranceclaim"])

        dest_code = destination_code(region=region, row_idx=idx)
        length = trip_length_days(charges=charges)
        air, land, sea = travel_modes(region=region, children=children, charges=charges, bmi=bmi)
        health = health_score(bmi=bmi, smoker=smoker, children=children)

        yield [
            age,
            sex,
            dest_code,
            length,
            air,
            land,
            sea,
            health,
            claim,
        ]


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"Source dataset not found: {SRC}")

    with SRC.open(newline="") as src_f:
        reader = csv.DictReader(src_f)
        transformed = transform_rows(reader)

        with DEST.open("w", newline="") as dest_f:
            writer = csv.writer(dest_f)
            writer.writerow(
                [
                    "age",
                    "sex",
                    "destination",
                    "length",
                    "air",
                    "land",
                    "sea",
                    "health",
                    "claim",
                ]
            )
            writer.writerows(transformed)

    print(f"Wrote derived dataset to {DEST}")


if __name__ == "__main__":
    main()
