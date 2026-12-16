import json

import pandas as pd

from .config import DEFAULT_DATASET


def load_records(path=DEFAULT_DATASET):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_dataframe(path=DEFAULT_DATASET):
    df = pd.DataFrame(load_records(path))
    df = df[~df["status"].isin(["unlinkable", "skipped"])]
    return df.reset_index(drop=True)


def deduplicate(df):
    frame = df.copy()
    frame["mention_lower"] = frame["mention"].str.lower()
    return (
        frame.drop_duplicates(subset=["mention_lower"])
        .drop(columns=["mention_lower"])
        .reset_index(drop=True)
    )


def dataset_stats(df):
    linked = df["status"] == "linked"
    size = len(df)
    linked_count = int(linked.sum())
    return {
        "examples": size,
        "nil": int((df["status"] == "NIL").sum()),
        "linked": linked_count,
        "gold_in_search_top_k": int(df["gold_in_search_top_k"].eq(True).sum()),
        "candidate_recall_3": df.loc[linked, "gold_search_rank"].le(3).sum()
        / linked_count
        * 100
        if linked_count
        else 0.0,
        "candidate_recall_5": df.loc[linked, "gold_search_rank"].le(5).sum()
        / linked_count
        * 100
        if linked_count
        else 0.0,
    }
