"""Compare candidate QIDs between the 10-candidate dataset and the 50-candidate dataset.

For each row (matched by `id`), checks whether the QIDs of all candidates in the small dataset
equal the QIDs of the first 10 candidates in the large dataset, in the same order. Prints every
mismatch and the percentage of rows with a mismatch.
"""

import argparse
import json
import sys
from pathlib import Path


def load_by_id(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def candidate_qids(row, limit=None):
    candidates = row.get("candidates") or []
    if limit is not None:
        candidates = candidates[:limit]
    return [candidate["qid"] for candidate in candidates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--small",
        default="data/el_dataset.jsonl",
        help="dataset with 10 candidates per mention",
    )
    parser.add_argument(
        "--large",
        default="data/el_dataset_large.jsonl",
        help="dataset with up to 50 candidates per mention",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional path to write mismatch details as JSON",
    )
    args = parser.parse_args()

    small = load_by_id(args.small)
    large = load_by_id(args.large)
    common_ids = [row_id for row_id in small if row_id in large]
    small_only = [row_id for row_id in small if row_id not in large]
    large_only = [row_id for row_id in large if row_id not in small]

    mismatches = []
    for row_id in common_ids:
        small_qids = candidate_qids(small[row_id])
        large_qids = candidate_qids(large[row_id], limit=10)
        if small_qids != large_qids:
            first_diff = next(
                (
                    index
                    for index, (left, right) in enumerate(zip(small_qids, large_qids))
                    if left != right
                ),
                min(len(small_qids), len(large_qids)),
            )
            mismatches.append(
                {
                    "id": row_id,
                    "small_qids": small_qids,
                    "large_first_10_qids": large_qids,
                    "first_diff_position": first_diff,
                }
            )

    print(f"Small dataset rows: {len(small)}")
    print(f"Large dataset rows: {len(large)}")
    print(f"Common ids compared: {len(common_ids)}")
    if small_only:
        print(f"Ids only in small dataset: {len(small_only)}")
    if large_only:
        print(f"Ids only in large dataset: {len(large_only)}")

    total = len(common_ids)
    mismatch_count = len(mismatches)
    percentage = mismatch_count / total * 100 if total else 0.0
    print(f"Mismatched rows: {mismatch_count}/{total} ({percentage:.2f}%)")

    for mismatch in mismatches:
        position = mismatch["first_diff_position"]
        print(f"\nMISMATCH {mismatch['id']}")
        print(f"  small ({len(mismatch['small_qids'])}): {mismatch['small_qids']}")
        print(
            f"  large ({len(mismatch['large_first_10_qids'])}): {mismatch['large_first_10_qids']}"
        )
        if position < min(
            len(mismatch["small_qids"]), len(mismatch["large_first_10_qids"])
        ):
            print(
                f"  first difference at position {position}: "
                f"small={mismatch['small_qids'][position]} "
                f"large={mismatch['large_first_10_qids'][position]}"
            )
        else:
            print("  lists differ in length")

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                {
                    "small": str(args.small),
                    "large": str(args.large),
                    "rows_compared": total,
                    "mismatch_count": mismatch_count,
                    "mismatch_percentage": percentage,
                    "mismatches": mismatches,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote mismatch details to {args.output}")


if __name__ == "__main__":
    sys.exit(main())
