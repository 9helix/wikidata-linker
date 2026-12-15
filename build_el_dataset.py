"""
validation/build_el_dataset.py -- CliReRE: entity-linking dataset from the Wikidata links judged in app_sample_review.py.

    python validation/build_el_dataset.py --annotator AP --tag v0 --user-agent "CliReRE-EL/0.1 (you@example.org)"
    python validation/build_el_dataset.py --annotator AP --tag v0 --max-mentions 20          # smoke

Reads (nothing is written back to them)
    <sample>                                   analysis/out/design/sample.jsonl (sentence text, mention offsets)
    RESULTS/SAVES_VALIDATION/entity_links_<annotator>.jsonl      the links (last line per mention wins)
    RESULTS/SAVES_VALIDATION/judgements_<annotator>.jsonl        only to find mentions with a bad-span NER judgement
Writes to <out-dir>/<tag>/ (default data/el/<tag>/)
    el_dataset.jsonl     one record per MENTION (sid + offsets), see below
    el_report.json       counts, gold-in-top-k rate, redirects, missing items, BR proxies
    cache/               raw API answers (append-only jsonl), so reruns and crashes cost no API calls

Record
    id, sid, sentence, start, end, mention, ner_type
    status          linked | NIL | skipped | unlinkable      ("not reached" mentions have no record and are not exported)
    gold            linked only: {qid, label, description, aliases} as Wikidata says TODAY (redirects resolved);
                    gold_annotator keeps what the annotator pasted (qid, label, description, date) as an audit snapshot
    gold_redirected_from / gold_missing   flags when the pasted QID was merged or deleted since
    proxy           NIL only: close-proxy items from "BR:Q<digits>" tags in the note (several allowed), each with
                    {qid, label, description, aliases}. NOT gold: the mention was not successfully linked.
    note            the annotator's note, unchanged
    query, candidates, gold_in_search_top_k, gold_search_rank
    candidates      [{rank, qid, label, description, aliases, match_type, match_text, is_gold, is_proxy, injected}]
                    Top-k of wbsearchentities for the mention string. If the gold item is not in the top k, the top k-1
                    are kept and the gold item is appended (injected = true, last rank). Proxies are never injected.
                    label = surface form Wikidata uses, aliases = synonyms, description = definition,
                    match_type/text = which label/alias the search matched.

Choices you can change
    --drop-ner {none,span,any}   ner_problem is recorded per PAIR, so a mention is dropped if ANY judged pair containing
                                 it carries the problem (default span: bad span, bad span and type). `unlinkable`
                                 mentions are never dropped (that status is the answer).
    --search-statuses            statuses that get candidates (default linked NIL)
Needs network access to www.wikidata.org (the Claude sandbox cannot reach it; run this on your machine).
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    sys.path.insert(0, "validation")
import wikidata_link as wd  # noqa: E402

API = "https://www.wikidata.org/w/api.php"
BR_RE = re.compile(r"\bBR:\s*(Q\d+)\b", re.I)
NER_DROP = {"none": set(), "span": {"bad span", "bad span and type"}, "any": {"bad span", "bad type", "bad span and type"}}


def parse_br(note):
    """'... BR:Q42 ... BR: q7' -> ['Q42', 'Q7'] (order kept, duplicates removed)."""
    return list(dict.fromkeys(q.upper() for q in BR_RE.findall(note or "")))


# --------------------------------------------------------------------------- API client with disk cache

class JsonlCache:
    def __init__(self, path):
        self.path, self.d = Path(path), {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.d[r["k"]] = r["v"]

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")


class WikidataClient:
    """wbsearchentities (candidates) + wbgetentities (label, description, aliases). Cached, polite, retrying."""

    def __init__(self, cache_dir, user_agent, lang="en", delay=0.2, retries=5):
        self.ua, self.lang, self.delay, self.retries = user_agent, lang, delay, retries
        self.search_cache = JsonlCache(Path(cache_dir) / "search.jsonl")
        self.entity_cache = JsonlCache(Path(cache_dir) / "entities.jsonl")

    def _call(self, params):
        url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "maxlag": 5})
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.ua})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.load(r)
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2 ** attempt)
                continue
            err = data.get("error")
            if err and err.get("code") == "maxlag":
                time.sleep(2 ** attempt)
                continue
            if err:
                raise RuntimeError(f"Wikidata API error: {err}")
            time.sleep(self.delay)
            return data
        raise RuntimeError(f"Wikidata API unreachable after {self.retries} tries: {url}")

    def search(self, query, limit=10):
        key = f"{self.lang}|{limit}|{query}"
        hit = self.search_cache.get(key)
        if hit is not None:
            return hit
        data = self._call({"action": "wbsearchentities", "search": query, "language": self.lang, "uselang": self.lang,
                           "type": "item", "limit": limit})
        res = [{"qid": h["id"], "match_type": (h.get("match") or {}).get("type"),
                "match_text": (h.get("match") or {}).get("text")} for h in data.get("search", [])]
        self.search_cache.put(key, res)
        return res

    def entities(self, qids):
        """-> {requested qid: {qid (resolved), label, description, aliases, missing, redirected_from}}."""
        out, todo = {}, []
        for q in dict.fromkeys(qids):
            c = self.entity_cache.get(f"{self.lang}|{q}")
            if c is not None:
                out[q] = c
            else:
                todo.append(q)
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            data = self._call({"action": "wbgetentities", "ids": "|".join(chunk), "props": "labels|descriptions|aliases",
                               "languages": self.lang})
            ents = data.get("entities", {})
            by_target = {}
            for key, e in ents.items():
                rf = (e.get("redirects") or {}).get("from")
                by_target[rf or key] = e
            for q in chunk:
                e = by_target.get(q)
                if e is None or "missing" in e:
                    info = {"qid": q, "label": "", "description": "", "aliases": [], "missing": True, "redirected_from": None}
                else:
                    info = {"qid": e["id"], "label": (e.get("labels", {}).get(self.lang) or {}).get("value", ""),
                            "description": (e.get("descriptions", {}).get(self.lang) or {}).get("value", ""),
                            "aliases": [a["value"] for a in e.get("aliases", {}).get(self.lang, [])],
                            "missing": False, "redirected_from": q if e["id"] != q else None}
                self.entity_cache.put(f"{self.lang}|{q}", info)
                out[q] = info
        return out


# --------------------------------------------------------------------------- candidates

def assemble(hits, gold_ids, ents, proxy_ids, top_k):
    """hits: ordered search results. gold_ids: QIDs that count as the gold item (pasted + resolved). Returns
    (candidates, gold_search_rank). Gold outside the top k replaces the k-th hit (top k-1 + gold)."""
    res = lambda q: ents[q]["qid"] if q in ents else q
    seen, ordered = set(), []
    for h in hits:
        q = res(h["qid"])
        if q not in seen:
            seen.add(q)
            ordered.append({**h, "qid": q})
    top = ordered[:top_k]
    gold_rank = next((i + 1 for i, h in enumerate(top) if h["qid"] in gold_ids), None)
    injected = None
    if gold_ids and gold_rank is None:
        top = top[:top_k - 1]
        injected = {"qid": sorted(gold_ids)[0], "match_type": None, "match_text": None}
    rows = []
    for h in top + ([injected] if injected else []):
        e = ents.get(h["qid"], {})
        rows.append({"rank": len(rows) + 1, "qid": h["qid"], "label": e.get("label", ""),
                     "description": e.get("description", ""), "aliases": e.get("aliases", []),
                     "match_type": h["match_type"], "match_text": h["match_text"],
                     "is_gold": h["qid"] in gold_ids, "is_proxy": h["qid"] in proxy_ids,
                     "injected": h is injected})
    return rows, gold_rank


def entity_block(q, ents):
    e = ents.get(q, {})
    return {"qid": e.get("qid", q), "label": e.get("label", ""), "description": e.get("description", ""),
            "aliases": e.get("aliases", [])}


# --------------------------------------------------------------------------- build

def build(sample, links, ner_by_mention, client, a):
    mentions = wd.build_mentions(sample)
    sent = {it["sid"]: it["text"] for it in sample}
    rep = Counter()
    kept = []
    for k, m in sorted(mentions.items(), key=lambda kv: (kv[1]["sid"], kv[1]["start"])):
        r = links.get(k)
        if r is None:
            rep["not_reached_not_exported"] += 1
            continue
        if r["status"] != "unlinkable" and NER_DROP[a.drop_ner] & set(ner_by_mention.get(k, ())):
            rep["dropped_by_ner_rule"] += 1
            continue
        text = sent[m["sid"]]
        if text[m["start"]:m["end"]] != m["text"]:
            rep["dropped_span_mismatch"] += 1
            continue
        kept.append((k, m, r))
    if a.max_mentions:
        kept = kept[:a.max_mentions]

    hits = {}
    for k, m, r in kept:
        if r["status"] in a.search_statuses:
            hits[k] = client.search(m["text"], a.top_k)
    want = []
    for k, m, r in kept:
        if r["status"] == "linked":
            want.append(r["qid"])
        if r["status"] == "NIL":
            want += parse_br(r.get("note"))
        want += [h["qid"] for h in hits.get(k, [])]
    ents = client.entities(want)

    out = []
    for k, m, r in kept:
        st = r["status"]
        rep[f"status_{st}"] += 1
        rec = {"id": k, "sid": m["sid"], "sentence": sent[m["sid"]], "start": m["start"], "end": m["end"],
               "mention": m["text"], "ner_type": m["ner_type"], "status": st, "gold": None, "gold_annotator": None,
               "proxy": [], "note": r.get("note", ""), "annotator": r.get("annotator"),
               "query": None, "candidates": [], "gold_in_search_top_k": None, "gold_search_rank": None}
        gold_ids, proxy_ids = set(), set()
        if st == "linked":
            e = ents[r["qid"]]
            rec["gold_annotator"] = {"qid": r["qid"], "label": r["label"], "description": r["description"],
                                     "retrieved_utc": r["retrieved_utc"]}
            rec["gold"] = entity_block(r["qid"], ents)
            if e["missing"]:                                       # deleted since: keep the annotator's snapshot
                rec["gold"].update(label=r["label"], description=r["description"])
                rec["gold_missing"] = True
                rep["gold_missing_on_wikidata"] += 1
            if e["redirected_from"]:
                rec["gold_redirected_from"] = r["qid"]
                rep["gold_redirected"] += 1
            gold_ids = {r["qid"], rec["gold"]["qid"]}
        proxies = parse_br(r.get("note"))
        if proxies and st != "NIL":
            rep["br_tag_on_non_nil_ignored"] += 1
        if st == "NIL" and proxies:
            rec["proxy"] = [entity_block(q, ents) for q in proxies]
            proxy_ids = {p["qid"] for p in rec["proxy"]} | set(proxies)
            rep["nil_with_proxy"] += 1
        elif st == "NIL":
            rep["nil_without_proxy"] += 1
        if k in hits:
            rec["query"] = m["text"]
            rec["candidates"], rank = assemble(hits[k], gold_ids, ents, proxy_ids, a.top_k)
            if st == "linked":
                rec["gold_search_rank"], rec["gold_in_search_top_k"] = rank, rank is not None
                rep["gold_in_top_k" if rank else "gold_injected"] += 1
                if rank == 1:
                    rep["gold_rank_1"] += 1
            if st == "NIL" and proxies:
                rep["proxy_in_candidates"] += any(c["is_proxy"] for c in rec["candidates"])
            if not hits[k]:
                rep["search_returned_nothing"] += 1
        out.append(rec)
    return out, dict(rep)


# --------------------------------------------------------------------------- io

def read_last_wins(path, key):
    out = {}
    if path and Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r[key]] = r
    return out


def ner_problems_by_mention(sample, J):
    out = {}
    for it in sample:
        rec = J.get(it["serve_id"])
        if not rec:
            continue
        for side in ("e1", "e2"):
            e = it[side]
            out.setdefault(wd.mention_key(it["sid"], e["start"], e["end"]), set()).add(rec.get("ner_problem", "none"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotator", default=None)
    ap.add_argument("--links", default=None)
    ap.add_argument("--judgements", default=None)
    ap.add_argument("--sample", default="analysis/out/design/sample.jsonl")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--out-dir", default="data/el")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--drop-ner", choices=list(NER_DROP), default="span")
    ap.add_argument("--search-statuses", nargs="+", default=["linked", "NIL"], choices=wd.STATUSES)
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between API calls")
    ap.add_argument("--user-agent", default="CliReRE-EL-builder/0.1 (set --user-agent with a contact address)")
    ap.add_argument("--max-mentions", type=int, default=0, help="smoke test: first N mentions only")
    a = ap.parse_args()
    if not (a.links or a.annotator):
        raise SystemExit("give --annotator or --links")
    save = Path("RESULTS/SAVES_VALIDATION")
    lpath = a.links or save / f"entity_links_{a.annotator}.jsonl"
    jpath = a.judgements or (save / f"judgements_{a.annotator}.jsonl" if a.annotator else None)

    sample = [json.loads(l) for l in open(a.sample, encoding="utf-8") if l.strip()]
    links = wd.load_links(str(lpath))
    if not links:
        raise SystemExit(f"no link records in {lpath}")
    ner = ner_problems_by_mention(sample, read_last_wins(jpath, "serve_id"))
    out_dir = Path(a.out_dir) / a.tag
    client = WikidataClient(out_dir / "cache", a.user_agent, a.lang, a.delay)
    rows, rep = build(sample, links, ner, client, a)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "el_dataset.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    linked = rep.get("status_linked", 0)
    rep = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "args": vars(a),
           "link_records": len(links), "records_written": len(rows), **rep,
           "gold_in_top_k_rate": (rep.get("gold_in_top_k", 0) / linked) if linked else None,
           "note": "gold_in_top_k_rate is measured on the plain wbsearchentities query = the mention string"}
    json.dump(rep, open(out_dir / "el_report.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
