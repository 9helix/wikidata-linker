"""
el_example.py -- load and read the CliReRE entity-linking dataset (el_dataset.jsonl). Python 3.8+, stdlib only, offline.
See EL_DATASET_USAGE.md for the data format.

    python el_example.py summary el_dataset.jsonl
    python el_example.py show    el_dataset.jsonl --n 3
    python el_example.py check   el_dataset.jsonl --id "p1:3|0|7"        # stored search results + links to compare by hand
    python el_example.py check   el_dataset.jsonl --index 12             # same, by row number (0-based)
    python el_example.py check   el_dataset.jsonl --random 3 --status NIL
"""
import argparse
import json
import random
import sys
import urllib.parse
from collections import Counter

WD = "https://www.wikidata.org"


# --------------------------------------------------------------------------- loading and reading

def load(path):
    """List of record dicts."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mention_in_context(r, width=250):
    """Sentence with the mention in [[double brackets]], trimmed around it."""
    s, a, b = r["sentence"], r["start"], r["end"]
    assert s[a:b] == r["mention"], "offsets do not match the mention text"
    return (f"{'...' if a > width else ''}{s[max(0, a - width):a]}[[{s[a:b]}]]"
            f"{s[b:b + width]}{'...' if b + width < len(s) else ''}")


def correct_qids(r):
    """QIDs that count as the correct answer (linked records only; includes the QID the annotator pasted before a redirect)."""
    return {r["gold"]["qid"], r["gold_annotator"]["qid"]} if r["status"] == "linked" else set()


def search_only(r):
    """Candidates exactly as the search returned them (injected gold removed)."""
    return [c for c in r["candidates"] if not c["injected"]]


def flags(c):
    return " ".join(x for x, on in (("GOLD", c["is_gold"]), ("PROXY", c["is_proxy"]), ("INJECTED", c["injected"])) if on)


def show_record(r):
    print("=" * 100)
    print(f"id      {r['id']}    status {r['status']}    NER type {r['ner_type']}")
    print(f"text    {mention_in_context(r)}")
    if r["note"]:
        print(f"note    {r['note']}")
    if r["gold"]:
        g = r["gold"]
        extra = f" [REDIRECTED from {r['gold_redirected_from']}]" if r.get("gold_redirected_from") else ""
        extra += " [MISSING on Wikidata at build time]" if r.get("gold_missing") else ""
        print(f"gold    {g['qid']} {g['label']} -- {g['description']}{extra}")
        print(f"        rank of gold in the real search: {r['gold_search_rank'] or 'not in top 10 (injected)'}")
    for p in r["proxy"]:
        print(f"proxy   {p['qid']} {p['label']} -- {p['description']}   (close proxy, NOT a correct link)")
    if r["candidates"]:
        print(f"candidates for query {r['query']!r}:")
        for c in r["candidates"]:
            al = ", ".join(c["aliases"][:4]) + (" ..." if len(c["aliases"]) > 4 else "")
            print(f"  {c['rank']:>2}. {c['qid']:<10} {c['label'] or '-':<30.30} {c['description'] or '-':<42.42} "
                  f"{('aka: ' + al) if al else ''} {flags(c)}")


# --------------------------------------------------------------------------- summary

def summary(rows, k=10):
    st = Counter(r["status"] for r in rows)
    print(f"{len(rows)} mentions: " + ", ".join(f"{s} {n}" for s, n in st.most_common()))
    linked = [r for r in rows if r["status"] == "linked"]
    if linked:
        hit = [r["gold_search_rank"] for r in linked if r["gold_search_rank"]]
        print(f"linked: gold in search top {k}: {len(hit)}/{len(linked)} = {len(hit) / len(linked):.0%}; "
              f"rank 1: {sum(x == 1 for x in hit)}; MRR@{k} {sum(1 / x for x in hit) / len(linked):.3f}")
        print(f"        injected gold (search missed it): {len(linked) - len(hit)}; "
              f"redirected: {sum(1 for r in linked if r.get('gold_redirected_from'))}; "
              f"missing at build time: {sum(1 for r in linked if r.get('gold_missing'))}")
        by, miss = Counter(r["ner_type"] for r in linked), Counter(r["ner_type"] for r in linked if not r["gold_search_rank"])
        print("        search misses by NER type: " + ", ".join(f"{t} {miss[t]}/{n}" for t, n in by.most_common()))
    nil = [r for r in rows if r["status"] == "NIL"]
    if nil:
        print(f"NIL: {len(nil)}, with a BR proxy: {sum(1 for r in nil if r['proxy'])}")


# --------------------------------------------------------------------------- manual comparison (offline)

def check_record(r, lang="en"):
    """Prints what is stored for one row, plus the links to open in a browser to compare by hand."""
    show_record(r)
    if not r["query"]:
        print("-" * 100)
        print("no stored search for this record (status has no candidates)")
        return
    q = urllib.parse.quote(r["query"])
    print("-" * 100)
    print(f"Compare by hand. The stored list is the top {len(search_only(r))} of the search below for the query {r['query']!r}"
          + (" (+ the injected gold, which the search did not return)" if any(c["injected"] for c in r["candidates"]) else "") + ".")
    print("  search used to build the data (JSON, same call):")
    print(f"    {WD}/w/api.php?action=wbsearchentities&search={q}&language={lang}&uselang={lang}&type=item&limit=10&format=json")
    print("  website search page (full-text search, ranking can legitimately differ):")
    print(f"    {WD}/w/index.php?search={q}&ns0=1")
    print("  stored items, to open one by one:")
    for c in r["candidates"]:
        print(f"    {c['rank']:>2}. {WD}/wiki/{c['qid']}   {c['label'] or '-'} {('[' + flags(c) + ']') if flags(c) else ''}")
    print("Tick-list: same QIDs? same order? same label / description? (Wikidata drifts over time; differences are not errors in the file.)")


# --------------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["summary", "show", "check"])
    ap.add_argument("path")
    ap.add_argument("--id", default=None, help="record id, e.g. 'p1:3|0|7'")
    ap.add_argument("--index", type=int, default=None, help="row number in the file, 0-based")
    ap.add_argument("--status", default=None, choices=["linked", "NIL", "skipped", "unlinkable"])
    ap.add_argument("--n", type=int, default=3, help="show: how many records")
    ap.add_argument("--random", type=int, default=0, help="check: how many random records")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang", default="en", help="language used in the printed search links")
    ap.add_argument("--k", type=int, default=10, help="summary: k of the search recall")
    a = ap.parse_args()

    rows = load(a.path)
    if a.cmd == "summary":
        return summary(rows, a.k)
    if a.id:
        pool = [r for r in rows if r["id"] == a.id]
        if not pool:
            sys.exit(f"no record with id {a.id!r}")
    elif a.index is not None:
        if not 0 <= a.index < len(rows):
            sys.exit(f"--index must be 0..{len(rows) - 1}")
        pool = [rows[a.index]]
    else:
        pool = [r for r in rows if (not a.status or r["status"] == a.status)]
        if a.cmd == "check":
            pool = [r for r in pool if r["query"]]
            pool = random.Random(a.seed).sample(pool, min(a.random or 1, len(pool)))
        else:
            pool = pool[:a.n]
    for r in pool:
        show_record(r) if a.cmd == "show" else check_record(r, a.lang)


if __name__ == "__main__":
    main()