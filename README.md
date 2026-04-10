# plp — Programming Languages paper pipeline

`plp` is a small, self-hosted CLI for collecting Programming Languages
(PL) research papers, storing them in SQLite, classifying them against
a customizable taxonomy via a GPT-compatible Chat Completions API, and
exporting topic-organized Markdown and JSON.

It is designed to be:

- **incremental** — re-runs only fetch what's new
- **resumable** — Ctrl-C at any time is safe, committed work is never lost
- **cache-aware** — avoids repeat HTTP calls and repeat classifier calls
- **robust** — one failing paper or one failing source never kills the whole run
- **boring** — plain SQLite, plain HTTP, plain YAML

## What it does

1. **Fetch** paper metadata from enabled sources (arXiv `cs.PL` by
   default; DBLP for major PL venues: POPL, PLDI, OOPSLA, ICFP, ESOP,
   ECOOP).
2. **Deduplicate** across sources by DOI, then arXiv id, then DBLP key,
   then normalized title + year. Richer metadata wins merges.
3. **Cache** HTTP responses with TTL and store every paper in SQLite as
   the source of truth.
4. **Classify** each paper against a PL taxonomy using a GPT-compatible
   Chat Completions endpoint. Classifications are re-used across runs
   as long as the inputs haven't changed.
5. **Export** everything to a deterministic Markdown file (grouped by
   primary topic) and a JSON file. Exports are atomic — the final file
   is only replaced once the write is complete.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run plp --help
```

## Quickstart

```bash
# 1. Write a config file you can edit
uv run plp init-config --path config.yaml

# 2. (arXiv only, no API key required)
uv run plp fetch --config config.yaml

# 3. Set your GPT-compatible API key for classification
export GPT_API_KEY=sk-...

# 4. Classify new/stale papers (safe to re-run)
uv run plp classify --config config.yaml

# 5. Export Markdown + JSON (default view: topics)
uv run plp export --config config.yaml

# Or do fetch -> enrich -> acm-index -> classify -> export in one shot:
uv run plp run --config config.yaml
```

The default `topics` export lands in `out/papers.md` and
`out/papers.json`. Other view modes default to `out/<view>.md` (see
[View modes](#view-modes) below).

## Commands

| Command       | Description |
|---------------|-------------|
| `init-config` | Write an example config file to the given path. |
| `fetch`       | Incrementally fetch papers from enabled sources. |
| `enrich`      | Enrich papers with Crossref DOI metadata (optional). |
| `acm-index`   | Index ACM-related papers from DBLP + Crossref metadata. |
| `classify`    | Classify papers whose input hash is missing or stale. |
| `export`      | Export the database to Markdown and JSON (view-mode aware). |
| `run`         | `fetch → enrich → acm-index → classify → export` in one shot. |
| `stats`       | Show database, source, and classification status. |
| `cache-stats` | Show request cache statistics. |
| `cache-clear` | Clear the request cache (all, or for one source). |

Useful options:

- `fetch --refresh` (alias `--no-cache`) bypasses the request cache.
- `fetch --source arxiv` limits a run to one source.
- `enrich --force` re-enriches every paper, `enrich --refresh` bypasses
  the Crossref request cache.
- `classify --force` reclassifies every paper regardless of its stored
  input hash.
- `export --view <view>` picks a view mode (see below).
- `run --skip-enrich`, `--skip-acm`, `--skip-classify` let you trim
  the pipeline to just what you need.

## API key

The classifier reads its API key from the `GPT_API_KEY` environment
variable by default (you can override the variable name in
`config.yaml` under `classifier.api_key_env`). You may also place the
key directly in the config, but the environment-variable path is
strongly recommended:

- config files are easier to accidentally commit,
- `plp` never logs or prints the key.

The classifier works with any OpenAI-compatible Chat Completions
endpoint — set `classifier.base_url` to the target service's base URL
(e.g. `https://api.openai.com/v1`, a self-hosted vLLM server, or an
Azure OpenAI deployment).

Structured JSON output is enabled by default via `response_format:
{"type": "json_object"}`. If your endpoint does not support that, set
`classifier.structured_json_mode: false`; `plp` also does its own
fence/object-extraction parsing so plain-text responses are handled.

## Incrementality

Fetches are checkpointed per source/query in the `source_state` table:

- **arXiv** stops fetching when the newest arXiv id of the previous
  run is encountered, when the refresh window is exceeded, or when
  `max_pages` is reached. The newest id + published date are stored so
  subsequent runs only pull the sliver of new papers.
- **DBLP** fetches one **volume XML per venue-year**, not search pages
  (DBLP's publication search is full-text only and has no working
  venue filter — see below). PACMPL volumes cover POPL/PLDI/ICFP/OOPSLA
  from 2017 onward; LNCS-style venues like ESOP and ECOOP are fetched
  per-year with split-suffix probing. Each successfully fetched volume
  is upserted in its own transaction and written to `source_state` for
  observability; stable older volumes are cached for 30 days so
  re-runs are nearly free.

Each successful paper is upserted in its own short SQLite transaction,
so if the process dies mid-page the partial page is still persisted.
Merges never overwrite richer existing data with empty values, and
changes to title/abstract/venue/year automatically mark the
classification stale (the stored input hash is cleared).

## Request caching

`plp` caches HTTP responses in the `request_cache` table, keyed by
`(source, endpoint, normalized_params)`. TTLs come from the config:

- `cache.recent_ttl_seconds` — pages likely to see new records soon
- `cache.stable_ttl_seconds` — older pages / deep pagination
- `cache.empty_ttl_seconds` — empty successful results are cached only
  briefly, so a transient absence doesn't freeze indexing

Network failures are **never** stored as valid cache entries; they
raise and the fetcher preserves any already-committed work in the
database. `fetch --refresh` / `fetch --no-cache` bypasses the cache
for one run.

## Classification caching and invalidation

Classifier results are written directly onto the paper row along with
an **input hash**. The hash is a SHA-256 over every field that affects
the answer:

- normalized title
- abstract
- venue
- year
- taxonomy labels **and** their descriptions (in configured order)
- classifier prompt version
- classifier model name

On every `classify` run, each paper's current hash is recomputed. If
it matches the stored hash **and** the paper has a primary topic, the
paper is skipped — no API call is made. If any of those fields
changed, the paper is reclassified. `classify --force` bypasses the
check and reclassifies everything.

Classifier output is validated locally before being written:

- primary topic must be exactly one allowed label,
- secondary topics must be allowed labels, must not duplicate the
  primary, and must be at most three,
- `confidence` must be numeric in `[0, 1]`,
- `reason` must be a non-empty string,
- `keywords` must be an array of strings.

If the model returns invalid JSON, `plp` retries **once** with a
stricter repair prompt. If that also fails, the error is recorded on
the paper row and the paper is not marked classified. Failed papers
are retried on the next run once the `retry_cooldown_seconds` window
elapses, so transient classifier hiccups don't waste API budget on
every tick.

Classification does **not** become stale when source URL, PDF URL,
`fetched_at`, or any other non-prompt field changes.

## Crossref enrichment (optional)

Crossref is a metadata enricher, **not** a discovery source. It runs
over papers that are already in the DB and adds publisher, member,
container title, type, and publication date. Enable it in
`config.yaml`:

```yaml
crossref:
  enabled: true
  mailto: you@example.com          # Crossref "polite pool"
  enrich_from_doi: true            # /works/{doi} lookup
  search_by_title_fallback: false  # off by default — see below
  cache_ttl_days: 30
  search_cache_ttl_days: 3
```

`plp enrich` walks every paper and:

- **with DOI** — calls `GET /works/{doi}`, stores the result in
  `crossref_enrichment` (status `enriched`, or `not-found` on 404).
- **without DOI and fallback enabled** — calls
  `GET /works?query.bibliographic=<title>` and only accepts a single
  candidate whose *normalized* title exactly matches. Multiple matches
  → `ambiguous`. No matches → `not-found`.

Why DOI-only by default? Title-search on Crossref is noisy. A naive
fuzzy match happily picks up a later journal version, a related paper
from the same author, or a workshop draft. `plp` is deliberately
conservative: enable `search_by_title_fallback` only if you know what
you're trading for.

Cache policy:

- DOI lookups use the stable TTL (DOI metadata rarely changes).
- Title searches use the recent TTL.
- `404` responses are cached at the empty TTL so a genuine "not
  indexed yet" doesn't freeze the pipeline.
- `enrich --refresh` bypasses the cache for a single run.
- Network failures are **not** cached.

Staleness is keyed on `(doi, normalized_title, year, fallback_enabled)`.
If a DBLP refresh adds a missing DOI, the next `plp enrich` will
re-lookup the paper.

### Abstract handling

Crossref sometimes includes a paper's abstract as a JATS-XML fragment
(`<jats:p>…</jats:p>`). When it does, `plp enrich` strips the markup,
decodes HTML entities, and copies the plain-text version onto the
paper row — but only if doing so honors the provenance rules:

| Existing `abstract_source` | Crossref sends abstract | Result |
|----------------------------|-------------------------|--------|
| `arxiv`                    | yes                     | **kept** — arXiv wins |
| `crossref`                 | yes, longer             | replaced with newer Crossref |
| `crossref`                 | yes, same length        | kept |
| `None` (no abstract)       | yes                     | Crossref fills the slot |
| any                        | no                      | unchanged |

The `papers.abstract_source` column records which source the current
text came from. When the Crossref enricher replaces or fills an
abstract, the paper's `classification_input_hash` is cleared so the
next `plp classify` reconsiders it — enrichment ultimately improves
classification quality rather than dead-ending on the enrichment
table.

**Availability and reuse vary by publisher.** Only some Crossref
member publishers deposit abstracts, and the reuse terms on those
abstracts vary (many are covered by the publisher's subscription
license, not CC-BY). For this reason:

- Abstracts are **opt-in** for exports. Use `plp export --abstract`
  (or `-a`) to include them; the default `topics` export stays
  abstract-free.
- When included, exports always stamp the provenance
  (`source: arxiv` / `source: crossref`) so downstream consumers can
  apply the right license to the right text.
- `plp` **does not log abstract content** at any log level. Only
  structural details (ids, counts, titles) appear in debug output.
- The JSON exporter omits `abstract` and `abstract_source` keys
  entirely when `--abstract` is not set, so scripted pipelines don't
  accidentally persist them.

Whenever you publish a derivative dataset that includes abstracts,
check the publisher's terms for each DOI. `plp` gives you the
provenance; the licensing decision is yours.

## ACM Digital Library indexing

`plp acm-index` decides, for each paper in the DB, whether it can be
linked to the ACM Digital Library — **without scraping ACM HTML**.
Detection signals (conservative):

1. DOI starts with `10.1145/` → status `indexed`, emits
   `https://dl.acm.org/doi/<doi>` and captures the ACM article id.
2. A DBLP `ee`/URL contains `dl.acm.org`.
3. Crossref publisher is *"Association for Computing Machinery"* or
   Crossref `member == "320"`.

Decision table:

| DOI prefix | dl.acm.org URL | Crossref says ACM | Status |
|------------|---------------|-------------------|--------|
| 10.1145/   | any           | any               | `indexed` |
| other      | yes           | yes               | `indexed` (no DL URL invented) |
| other      | yes           | no                | `ambiguous` |
| other      | no            | yes               | `ambiguous` |
| other      | no            | no                | `no-acm-link` |

ACM indexing is incremental: the input hash covers the DOI, DBLP key,
any `dl.acm.org` source URLs, and the Crossref fields it uses
(`member`, `publisher`, `container_title`) plus the ACM config. If any
input changes — e.g. Crossref enrichment confirms ACM membership, or
DBLP adds a DOI — the paper is re-indexed on the next run.
`acm-index --force` re-indexes everything.

## View modes

`plp export --view <view>` selects which subset of papers to render.
Views are read-only — they never mutate the DB. Each view has sensible
defaults but accepts the same filter flags.

| View           | Answers                                              | Default source | Default group-by |
|----------------|------------------------------------------------------|----------------|------------------|
| `topics`       | What's the corpus grouped by research area?         | all            | topic            |
| `latest`       | What changed recently across the corpus?            | all            | none             |
| `arxiv`        | What are the latest PL preprints?                   | arxiv          | none             |
| `venues`       | What papers appeared in major PL conferences?       | dblp           | venue            |
| `acm`          | Which DBLP/Crossref-indexed papers link to ACM DL?  | all (`acm_index.status = 'indexed'`) | venue |
| `uncategorized`| Papers without a topic / tagged `uncategorized`.    | all            | none             |

Useful filter flags (all optional):

- `--source arxiv` / `--source dblp` (may be repeated)
- `--venue POPL --venue PLDI`
- `--year 2026`, `--year-min 2023 --year-max 2026`
- `--topic type-systems --topic compilers`
- `--since 2026-01-01`
- `--limit 50`
- `--classified` / `--unclassified`
- `--group-by topic|venue|year|none`
- `--format markdown` / `--format json` (may be repeated)
- `-o/--output path/stem` — writes `<stem>.md` and/or `<stem>.json`

Examples:

```bash
# Latest 50 changes across the corpus
uv run plp export --view latest --limit 50

# Latest PL preprints on type systems
uv run plp export --view arxiv --topic type-systems

# POPL 2026 papers only
uv run plp export --view venues --venue POPL --year 2026

# ACM-indexed compiler papers since Jan 2026
uv run plp export --view acm --topic compilers --since 2026-01-01

# Topic-grouped view (default)
uv run plp export --view topics

# Scope stats to a view
uv run plp stats --view acm
```

Output file naming:

- Without `--output`, `topics` uses the paths from `cfg.output`
  (default `out/papers.md` / `out/papers.json`).
- Without `--output`, any other view lands in `out/<view>.md`
  and `out/<view>.json`.
- With `--output <stem>`, the writer uses `<stem>.md` and
  `<stem>.json` regardless of view.

## Interruption and resume

`plp` installs a friendly SIGINT handler:

- first Ctrl-C — finish the current paper / page / classification and
  stop cleanly. All committed work is preserved.
- second Ctrl-C — abort immediately (raises `KeyboardInterrupt`).

Expected behavior in each stage:

- **fetch** — the currently running page is finished, its papers are
  committed, its checkpoint is stored, then the run exits.
- **enrich** — the currently running Crossref lookup finishes, its
  enrichment row is committed, then the run exits.
- **acm-index** — per-paper upserts; the input hash means re-running
  is a no-op for already-indexed rows.
- **classify** — the currently running paper is finished, its
  classification is committed, then the run exits.
- **export** — writes go to a temp file next to the target and are
  atomically renamed; you never see a half-written Markdown/JSON file.

On the next run, fetch resumes from the stored checkpoint, classify
picks up any paper whose hash doesn't match, and export is cheap to
regenerate.

## Politeness

- arXiv, DBLP, and Crossref all have configurable
  `request_delay_seconds`.
- The HTTP client sends a `User-Agent: plp/0.1` header. Crossref users
  can set `crossref.mailto` to join the Crossref "polite pool"; `plp`
  appends `(mailto:<addr>)` to the User-Agent and forwards `mailto` as
  a query parameter.
- `plp` never scrapes arbitrary publisher HTML — it only uses the
  public APIs of arXiv, DBLP, and Crossref.
- ACM indexing is a pure local computation over those APIs' output;
  it never touches `dl.acm.org` over the network.

## Known limitations

- **DBLP fetch requires a per-venue URL plan, not a search query.**
  The `dblp.pacmpl` block enumerates PACMPL volume numbers (1→N, each
  mapping to a year) and the `<number>` values (`POPL`, `PLDI`, `ICFP`,
  `OOPSLA`, `OOPSLA1`, `OOPSLA2`) that count as each venue. The
  `dblp.confs` block lists non-PACMPL venues (ESOP, ECOOP, legacy
  proceedings) fetched as `db/<stream>/<slug><year>[<suffix>].xml`.
  Legacy search-query configs from early `plp` versions no longer
  apply — rerun `plp init-config` if your config still uses them.
- **Crossref metadata can be incomplete.** Some DOIs lack `member`,
  `publisher`, `container-title`, or `abstract`. ACM detection falls
  back to the `10.1145/` prefix, and classification of DBLP-only
  papers without Crossref abstracts still relies on title + venue +
  year only.
- **Crossref abstract availability varies by publisher.** Only some
  members deposit abstracts, and reuse terms vary. `plp` strips JATS
  markup and stamps `abstract_source` but cannot license the text for
  you — re-check the publisher's terms before redistributing.
- **ACM detection is conservative.** Papers with only a `dl.acm.org`
  URL and no corroborating signal are marked `ambiguous` rather than
  guessing. Non-`10.1145/` DOIs never produce a `dl.acm.org` link.
- **View modes depend on metadata quality.** If a DBLP-only paper has
  no abstract and a weak venue tag, it may land in `uncategorized` and
  not show up in the `topics`-filtered view — check the
  `uncategorized` view for those.
- **No abstracts from DBLP.** DBLP never supplies abstracts. A
  DBLP-only paper gets its abstract from Crossref (if available) or
  nothing at all; classification falls back to title + venue + year
  when neither is present.
- **DBLP publication search has no venue filter.** `venue:`, `stream:`,
  and `toc:` prefixes don't actually scope the result set — they
  either return 0 hits or full-text matches against unrelated papers.
  This is why `plp` skips the search API entirely and goes directly
  to the per-volume BHT XML endpoints under `https://dblp.org/db/...`.
- **SAS, VMCAI, CPP are excluded by default** per spec. Add them to
  `dblp.venues` if you want them.
- **OpenAlex / Semantic Scholar enrichment is not implemented.** The
  code is structured so an additional source can be added under
  `src/plp/sources/` without touching the pipeline contract, but no
  such source is bundled.
- **No parallelism.** The tool is sequential by design so it's easy to
  reason about cache behavior, commit boundaries, and politeness.

## Development

```bash
uv sync --all-extras
uv run pytest
```

Relevant modules:

- `src/plp/db.py` — schema, upsert/merge, source_state, fetch_runs,
  `crossref_enrichment`, `acm_index`
- `src/plp/normalize.py` — title/id normalization & dedup key rules
- `src/plp/cache.py` — request cache with TTL
- `src/plp/sources/arxiv.py` — arXiv Atom fetcher
- `src/plp/sources/dblp.py` — DBLP JSON fetcher
- `src/plp/sources/crossref.py` — Crossref enricher (DOI + title search)
- `src/plp/acm.py` — ACM DL indexer (no HTML scraping)
- `src/plp/views.py` — view modes (latest/arxiv/venues/acm/topics/uncategorized)
- `src/plp/classifier.py` — GPT-compatible client + validation + hashes
- `src/plp/exporters/` — deterministic, atomic exporters
- `src/plp/pipeline.py` — orchestration + Ctrl-C handling
- `src/plp/cli.py` — Typer CLI entry point
