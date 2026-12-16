# Entity-linking dataset: usage

## Files in the export folder

| File | What it is |
|---|---|
| `data/el_dataset.jsonl` | **the dataset** (built 6 Nov 2026), one row per mention, format below |
| `scripts/el_example.py` | loader and viewer (Python 3.8+, no dependencies, offline) |
| `docs/EL_DATASET_USAGE.md` | this manual |
| `scripts/build_el_dataset.py` | the script that built `el_dataset.jsonl` from the three origin files below |
| `data/entity_links_AP.jsonl` | origin: the annotator's link records (QID, label, description, status, note), one line per save, last line per mention wins |
| `data/judgements_AP.jsonl` | origin: the annotator's relation judgements. Used only to find mentions judged to have a bad NER span |
| `data/sample.jsonl` | origin: the validation sample (19 Oct 2026): sentence text, the two entities of each sampled pair, offsets, NER types |

You do not need the origin files to use the dataset. They are included so the build can be traced and repeated.

## Where the data comes from

1. **Sentences and mentions.** Sentences come from the climate-change corpus ("Bronze", 50 papers). Entity spans and
   their NER types were predicted by a GLiNER model. A stratified sample of entity *pairs* was drawn for relation
   validation (`sample.jsonl`). Every entity of a sampled pair is a candidate mention.
2. **Links by hand.** While judging the pairs, one annotator (AP) used the review app's Wikidata panel to look each
   mention up on wikidata.org and paste the QID, label and description. Nothing was fetched automatically at this stage.
   Each mention got a status: `linked`, `NIL` (looked, nothing suitable), `skipped`, or `unlinkable` (bad span).
   On some NIL mentions the annotator added a tag `BR:Q<digits>` in the note, meaning "not linked, but this item is a
   close proxy". Mentions never reached have no record and are not in the dataset.
3. **Candidates.** `build_el_dataset.py` then queried Wikidata for each linked and NIL mention (see Candidates below)
   and fetched label, description and aliases for every result, for the gold item and for the BR proxies.

Command used (run from `re_exploratory/`):

```bash
python validation/build_el_dataset.py --annotator AP --tag v0 --user-agent "CliReRE-EL/0.1 (andrija.poleksic@uniri.hr)"
```

Defaults that applied, since no other flags were given:

- inputs: `RESULTS/SAVES_VALIDATION/entity_links_AP.jsonl`, `RESULTS/SAVES_VALIDATION/judgements_AP.jsonl`,
  `analysis/out/design/sample.jsonl`; output `data/el/v0/el_dataset.jsonl` (plus `el_report.json` and a `cache/`
  folder with the raw API answers, not part of this export);
- search: `wbsearchentities`, English, items only, top 10, query = the mention string as it appears in the sentence;
- candidates only for `linked` and `NIL` mentions;
- `--drop-ner span`: a mention was dropped if any judged pair containing it was marked "bad span" or "bad span and
  type" (pair-level judgement, so this is conservative). `unlinkable` mentions are never dropped.

### Caveats to know before using it

- **Not a random sample of mentions.** Mentions come from a stratified sample of pairs that over-represents rare
  relation labels and pairs several classifiers agree on. Do not read class proportions (for example the share of NIL)
  as corpus statistics.
- **One annotator**, no second judgement on the links. Whether an item "matches exactly" is a judgement call.
- **Entities are model-predicted** (GLiNER), so some spans and types are wrong. Bad-span mentions were filtered as
  described above, bad-type ones were not.
- **Snapshot in time.** Labels, descriptions, aliases and search results are as Wikidata returned them on the build
  date (the file was written 6 Nov 2026). Later they drift; see the section on comparing.

## What a row is

One JSON object per line = one entity **mention** in a sentence. `id` is `<sentence id>|<start>|<end>`; offsets are
characters, end exclusive, so `sentence[start:end] == mention`.

| Field | Meaning |
|---|---|
| `sentence`, `start`, `end`, `mention`, `ner_type` | the mention in context and its NER type (from the NER model) |
| `status` | `linked`, `NIL`, `skipped` or `unlinkable` (see below) |
| `gold` | linked only: `{qid, label, description, aliases}` as Wikidata said at build time (redirects resolved) |
| `gold_annotator` | linked only: what the annotator pasted (QID, label, description, date). Audit snapshot |
| `gold_redirected_from`, `gold_missing` | present only if the pasted QID was merged or deleted since |
| `proxy` | NIL only: close-proxy items from `BR:Q<digits>` tags in the note (list, may be empty) |
| `note` | the annotator's note, unchanged |
| `query`, `candidates` | the search string and its results (linked and NIL only) |
| `gold_in_search_top_k`, `gold_search_rank` | linked only: did the real search contain the gold, and at which rank |

### Status

- **linked**: `gold` is the correct item.
- **NIL**: the annotator looked and no suitable item exists. A `proxy` is the nearest thing, **not** a correct link.
  Do not score it as gold.
- **skipped**: not looked at. **unlinkable**: the span is not a real mention (bad NER span). Neither has candidates.
- Mentions the annotator never reached are not in the file.

### Candidates

`candidates` is the top 10 of Wikidata `wbsearchentities` for the mention string (English). Each entry:
`rank`, `qid`, `label` (the surface form Wikidata uses), `aliases` (synonyms), `description` (definition),
`match_type` / `match_text` (which label or alias the search matched), and the flags `is_gold`, `is_proxy`, `injected`.

**Injected gold.** If the gold item was not in the search top 10, the top 9 are kept and the gold is appended last
(`injected: true`). Consequences:

- Measure the search itself with `gold_search_rank` / `gold_in_search_top_k`, never with the position in `candidates`.
- An injected gold is always last. Do not train a ranker on rank alone.

## Using the script

```bash
python scripts/el_example.py summary data/el_dataset.jsonl     # counts, gold-in-top-10 rate, MRR, redirects, misses by NER type
python scripts/el_example.py show    data/el_dataset.jsonl --n 3
python scripts/el_example.py check   data/el_dataset.jsonl --id "p1:3|0|7"
python scripts/el_example.py check   data/el_dataset.jsonl --index 12
python scripts/el_example.py check   data/el_dataset.jsonl --random 3 --status NIL
```

- `show` prints a row readably: the mention in `[[brackets]]`, gold, proxy, and the candidate table.
- `check` prints the same row plus links to compare **by hand** (nothing is fetched): the search call that built the
  data (JSON), the Wikidata website search page, and one link per stored item. Open them and tick: same QIDs, same
  order, same label and description?
- Row selection for `show` and `check`: `--id`, `--index` (0-based row), or `--random N` / `--status` (default: random, one row).

### Comparing with the website

- The **JSON search link** is the exact call the stored list came from, so it should match, apart from drift.
- The **website search page** (`Special:Search`) is full-text and may rank differently. The small search box at the top
  of Wikidata pages behaves like the JSON call. Differences against the page are expected.
- Wikidata changes: labels, merges and result order drift over time. A difference is not an error in the file.
  If an item was merged or deleted, the row says so (`gold_redirected_from`, `gold_missing`).

### Loading in your own code

```python
from scripts.el_example import load, correct_qids, search_only
rows = load("data/el_dataset.jsonl")
linked = [r for r in rows if r["status"] == "linked"]
r = linked[0]
correct_qids(r)      # {gold qid, pasted qid}: accept either
search_only(r)       # candidates without the injected gold
```