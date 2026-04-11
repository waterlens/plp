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
- **DBLP** uses DBLP's **official full XML dataset dump** by default
  (``dblp.mode: dump``). The dump is ~600 MB compressed / ~5 GB
  uncompressed. `plp` downloads it once with a conditional GET
  (ETag / Last-Modified) into `dblp_data/dblp.xml.gz`, stream-parses
  it in bounded memory, and records an ingestion hash so repeat runs
  skip the parse entirely when neither the dump nor the venue config
  has changed. No repeated DBLP API calls in dump mode. A secondary
  `api` mode is preserved for users who can't afford the download —
  see [DBLP ingestion](#dblp-ingestion) below.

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

## DBLP ingestion

DBLP exposes its **entire database as a single gzipped XML file** —
see <https://dblp.org/faq/1474679.html>. `plp` uses it as the primary
DBLP source because:

- **One HTTP request.** No repeated per-venue-per-year search calls,
  no WAF-triggering bursts.
- **DBLP's publication search has no working venue filter.**
  `venue:`, `stream:`, and `toc:` prefixes all either return 0 hits
  or full-text matches against unrelated papers. The dump is the
  authoritative source.
- **Fast re-runs.** The file is cached locally, `If-None-Match` /
  `If-Modified-Since` let DBLP answer 304 on a hot cache, and an
  ingestion hash lets `plp` skip re-parsing entirely when nothing
  relevant has changed.

### Disk expectations

- `dblp.xml.gz`: ~**600 MB** compressed.
- `dblp.xml`: ~**5 GB** uncompressed (`plp` does not materialize the
  uncompressed form — it streams from the `.gz` directly via
  `gzip.open`).
- Default location: `dblp_data/` in the working directory (added to
  `.gitignore`).

### Download behavior

```yaml
dblp:
  mode: dump                                  # default
  dump_url: https://dblp.org/xml/dblp.xml.gz
  dtd_url:  https://dblp.org/xml/dblp.dtd
  local_xml_gz_path: dblp_data/dblp.xml.gz
  local_dtd_path:    dblp_data/dblp.dtd
  refresh_ttl_days: 30
  force_download: false
```

On every `plp fetch --source dblp`:

1. If the local file exists and was downloaded within
   `refresh_ttl_days`, it's reused without touching the network.
2. Otherwise `plp` issues a conditional GET
   (`If-None-Match` + `If-Modified-Since` from the stored metadata).
   - **304 Not Modified** → reuse the local file, refresh the
     `checked_at` timestamp.
   - **200** → stream the body into a sibling tempfile (`<path>.part`),
     `os.fsync` it, then atomically `os.replace` it into place. A
     crash mid-download never leaves the cached dump corrupted.
3. The DTD is downloaded alongside the dump on a best-effort basis.
   `plp` doesn't actually need it for parsing (HTML entities are
   resolved via `html.entities.html5`), but having it on disk makes
   the dump usable by other tools.
4. Dump HTTP metadata (URL, size, sha256, ETag, Last-Modified,
   downloaded_at) is recorded in `source_state` under
   `dblp / dump`.

### Streaming parse

`plp` feeds one gzip line at a time to
`xml.etree.ElementTree.XMLPullParser`, yields each completed
`<article>` / `<inproceedings>` / `<phdthesis>` / `<mastersthesis>` as
a plain-data `DumpRecord`, then clears the element **and removes it
from the root's children list**. Memory stays bounded at `O(depth)`
regardless of the dump size.

Two subtleties:

- **HTML entity resolution.** DBLP's XML uses entities like `&auml;`
  that are defined in `dblp.dtd`. `plp` resolves them per-line via
  `html.entities.html5` **while preserving the XML built-ins**
  (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`) so the stream stays
  well-formed for expat. Unknown entity names are left in place and
  will surface as a clear parse error rather than silently producing
  garbage.
- **DOCTYPE line dropped.** The dump starts with
  `<!DOCTYPE dblp SYSTEM "dblp.dtd">`. `plp` strips that declaration
  before feeding the stream to expat (otherwise expat would try to
  fetch the external DTD).

### Venue filtering

`dblp.venues` is a list of rules; each rule matches either a
`<inproceedings>`/`<article>` by key-prefix or a PACMPL `<article>`
by `<number>`:

```yaml
venues:
  - name: POPL
    key_prefixes: ["conf/popl/"]
    pacmpl_numbers: ["POPL"]
  - name: OOPSLA
    key_prefixes: ["conf/oopsla/"]
    pacmpl_numbers: ["OOPSLA", "OOPSLA1", "OOPSLA2"]
  - name: ESOP
    key_prefixes: ["conf/esop/"]
    pacmpl_numbers: []
  ...
```

The default config covers **POPL, PLDI, OOPSLA, ICFP, ESOP, ECOOP**
and their PACMPL equivalents. SAS, VMCAI, and CPP are deliberately
excluded. Add a rule with the matching `conf/<venue>/` key prefix to
include them.

`dblp.year_from` / `dblp.year_to` apply to every matched record.
Leave both `null` to ingest everything that matches a venue rule.

### Incrementality

Two `source_state` rows track ingestion:

- **`dblp / dump`** — download metadata.
- **`dblp / ingestion`** — ingestion hash over
  `(dump_identity, venue_config, year_range)` plus the last ingested
  count and completion timestamp.

When `plp fetch --source dblp` is run:

- If the dump file on disk is fresh **and** the ingestion hash
  matches the stored one, the parse is skipped entirely. `plp`
  reports `reason=skipped` and `skipped_ingestion=1` in the fetch
  summary.
- If the dump ETag changed, the venue config changed, or the year
  range changed, the hash stops matching and the parse runs again.
  Paper upserts are idempotent, so re-ingestion never creates
  duplicates.
- An interrupted parse leaves the prior ingestion state untouched,
  so the next run re-parses from the beginning of the dump. Already
  committed papers stay committed.

### CLI flags

| Flag               | Effect |
|--------------------|--------|
| `--refresh`        | Bypass the request cache for this run. Also re-checks the conditional GET for the dump. |
| `--force-download` | Re-download `dblp.xml.gz` even if the local copy is fresh. |
| `--reindex-dblp`   | Re-parse the local dump even if the ingestion hash matches. |

`plp stats` includes a **DBLP dump** section showing the local path,
size, sha256 prefix, ETag, download/check timestamps, in-DB paper
count, and the last ingestion hash + count.

### API fallback mode

If the full-dump download is genuinely prohibitive, set
`dblp.mode: api` to use the older per-volume BHT XML fetcher, which
only downloads the volumes you care about but issues many more HTTP
requests and relies on `dblp.api.pacmpl` + `dblp.api.confs`
configuration. Use dump mode when you can.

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

## Enrichment sources

`plp` supports three metadata enrichers, all of them opt-in and
running in parallel:

1. **Crossref** — publisher-deposited metadata, including JATS
   abstracts from members that deposit them.
2. **OpenAlex** — aggregator that has reconstructed abstracts for
   many older CS papers Crossref lacks. Good backfill for 1990s-2010s
   DBLP papers.
3. **arXiv title-search** — for DBLP-only papers whose published
   version is also on arXiv as a preprint. Slow (3s politeness delay)
   but picks up arXiv-quality abstracts.

All three share the same plumbing — per-paper claims, retry cooldown,
TokenBucket rate limiting, input-hash based staleness, and the
`update_paper_abstract` priority merge. **The classifier reads
whatever abstract landed on `papers.abstract` regardless of which
enricher put it there**: the provenance priority is
`arxiv (4) > crossref (3) > openalex (2) > dblp (1)`, so a higher-
priority source always wins, and the classifier's input hash is
cleared whenever a new abstract is written — so enrichment
automatically cascades into a reclassification on the next
`plp classify` run.

`plp enrich` runs every enabled enricher in sequence: Crossref →
OpenAlex → arXiv. Use `plp enrich --source <name>` (repeatable) to
restrict to a subset. Each enricher has its own config block, its
own enrichment table (`crossref_enrichment`, `openalex_enrichment`,
`arxiv_enrichment`), and its own claim columns on `papers`.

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

## OpenAlex enrichment (optional)

[OpenAlex](https://docs.openalex.org/) is a free, open metadata
graph. It reconstructs abstracts from a number of secondary sources
(including what Microsoft Academic Graph used to host), so it tends
to cover a lot of older CS papers where Crossref has nothing. For
our use case — PL venues with a heavy tail of pre-2015 OOPSLA/PLDI
proceedings — OpenAlex is the most useful filler.

Enable it in `config.yaml`:

```yaml
openalex:
  enabled: true
  mailto: you@example.org       # joins the polite pool
  enrich_from_doi: true
  search_by_title_fallback: false
  max_workers: 5
  max_inflight_requests: 5
  max_rps: 10.0
```

`plp enrich` (or `plp enrich --source openalex`) walks every paper
that needs enrichment and:

- **with DOI** — calls `GET /works/doi:<DOI>`, stores the result in
  `openalex_enrichment`, and reconstructs the paper's abstract from
  `abstract_inverted_index`.
- **without DOI and `search_by_title_fallback: true`** — calls
  `GET /works?filter=title.search:<normalized>` and accepts only a
  single candidate whose normalized title exactly matches (same
  conservative rule as Crossref's title fallback).

### Abstract provenance

OpenAlex-sourced abstracts land in `papers.abstract` with
`abstract_source = "openalex"`. The priority merge ensures:

| Existing `abstract_source` | OpenAlex returns abstract | Result |
|----------------------------|---------------------------|--------|
| `arxiv`                    | yes                       | **kept** — arXiv (4) > openalex (2) |
| `crossref`                 | yes                       | **kept** — crossref (3) > openalex (2) |
| `openalex`, shorter        | yes, longer               | replaced with newer openalex |
| `None` (no abstract)       | yes                       | OpenAlex fills the slot |

When OpenAlex actually writes a new abstract, `classification_input_hash`
is cleared, and the next `plp classify` reconsiders the paper
against its new content.

### Rate limiting & politeness

OpenAlex publishes a 10 req/sec soft ceiling for all users; the
polite pool (via `mailto`) doesn't change the numeric limit, just
queueing priority. `plp`'s default `max_rps: 10.0` sits right at
that ceiling, so set `mailto` to avoid being deprioritized. Anonymous
users should drop `max_workers` and `max_inflight_requests` to 2.

### Abstract reconstruction notes

OpenAlex stores abstracts as an inverted index (`{word: [position, …]}`).
`plp` reconstructs text by flattening positions and joining on spaces.
This is lossy at the **formatting** level (you lose paragraph breaks,
emphasis, math), but the words are exactly those the paper author
deposited. The reconstructed text is enough for a language model to
classify against — which is its only job in `plp`.

## arXiv title-search enrichment (optional)

For papers whose **published** version is in the DB via DBLP but
whose **preprint** is on arXiv (common for most POPL / PLDI / ICFP
work of the past decade), `plp` can run a title-search against the
arXiv API and pull the preprint's abstract.

Enable it in `config.yaml`:

```yaml
arxiv:
  # ...existing discovery-fetcher settings...
  enrich:
    enabled: true
    max_workers: 1              # arXiv's strict 3s politeness delay
    max_inflight_requests: 1
    max_rps: 0.3                # ~ 1 req per 3 seconds
    request_delay_seconds: 3.0
```

`plp enrich --source arxiv` walks every paper that doesn't already
have an `arxiv_id` and runs `GET /api/query?search_query=ti:"<normalized title>"`.
A match is accepted only if:

- exactly one candidate has the same normalized title, AND
- the candidate's year is within ±1 of the query paper's year
  (preprints typically predate the conference version by 6-18 months).

On a match, `plp`:

1. Writes the result to `arxiv_enrichment` with `status = enriched`.
2. Backfills the paper's `arxiv_id` column if it was empty.
3. Calls `update_paper_abstract(source="arxiv")` — **arXiv priority
   is 4, higher than Crossref and OpenAlex**, so this always wins.
4. Clears `classification_input_hash` so the classifier reconsiders
   the paper on its next pass.

### Why this enricher is slow

arXiv's published politeness policy asks for **at least 3 seconds
between requests**, and they're serious about it. The defaults
(`max_workers: 1, max_inflight_requests: 1, max_rps: 0.3`) respect
that. At one paper per 3 seconds, enriching 2,000 DBLP papers takes
~100 minutes — so treat arXiv title-search as a background batch
job, not something you run interactively after a fetch. Skip
logic is aggressive: papers that already have an `arxiv_id` are
marked as "already has arxiv_id" in the main thread with no HTTP
call at all, so only true DBLP-only papers actually hit the wire.

### Provenance cascading

arXiv title-search abstracts land with `abstract_source = "arxiv"`
and priority 4. This means:

- If a paper had a Crossref or OpenAlex abstract, arXiv will
  **replace it** (arxiv > crossref > openalex).
- If a paper had an existing arxiv abstract (from the discovery
  fetcher), that one was already priority 4; the new one only wins
  if it's strictly longer.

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

## Parallelism

Two stages run in parallel by default: **Crossref enrichment** and
**GPT classification**. Everything else (fetch, ACM indexing, export)
stays sequential — fetch is dominated by politeness delays and has a
per-source write-ordering dependency, and ACM/export are already fast
enough that thread-pool overhead would dwarf the wins.

### Concurrency model

- **`ThreadPoolExecutor`** with a configurable worker count.
- **One shared HTTP client per stage** (`httpx.Client` is thread-safe).
  Crossref workers wrap the shared client in per-worker
  `CrossrefClient` instances so cache reads/writes bind to each
  worker's own SQLite connection.
- **Per-worker SQLite connections** opened on demand via
  `db.open_worker_connection`. SQLite runs in WAL mode, so multiple
  readers + one writer coexist safely across threads.
- **Shared in-flight semaphore** bounds the number of concurrent
  outbound HTTP requests regardless of how many workers you start —
  `crossref.max_inflight_requests` and
  `classifier.max_inflight_requests`. This is the knob that keeps
  providers happy when you bump worker counts.

### Per-paper claims (lease-based)

To prevent two workers from processing the same paper simultaneously,
each paper carries a short-lived lease per lock:

```
papers.classify_claim_token       TEXT
papers.classify_claim_expires_at  TEXT
papers.enrich_claim_token         TEXT
papers.enrich_claim_expires_at    TEXT
```

Acquisition is a single atomic `UPDATE ... WHERE (token IS NULL OR
expires_at <= now)`. SQLite's row-level lock + WAL guarantee that
exactly one worker wins; losers see `rowcount == 0` and return
`busy`. Releasing is a second `UPDATE ... WHERE token = ?` after the
worker's commit, idempotent if the lease had already expired.

**Crash recovery is automatic.** If a worker crashes mid-classification
its claim stays set until the lease timeout fires (default
`lease_timeout_seconds: 300`, i.e. 5 minutes). Any later run will
reclaim the expired lease and retry the paper.

### Politeness

- **Crossref** enforces Crossref's published limits for single-DOI
  requests: **10 rps, 3 concurrent connections**
  ([blog post](https://www.crossref.org/blog/announcing-changes-to-rest-api-rate-limits/)).
  Two independent guards make sure we never exceed either cap:
    - `crossref.max_inflight_requests` (default `3`) is a shared
      `threading.Semaphore` that bounds concurrent HTTP calls.
    - `crossref.max_rps` (default `10.0`) is a shared
      [`TokenBucket`](src/plp/concurrency.py) that strictly caps the
      observed request rate. Set to `0` to disable the bucket.
    - `crossref.rps_burst` (default `null` → same as `max_rps`) sets
      the bucket's burst ceiling. `10` means the first ten requests
      can fire back-to-back after an idle period, then the rest is
      paced at `max_rps`.
  The bucket acquire happens *inside* the concurrency semaphore so
  an in-flight-but-rate-limited worker keeps its slot — the
  semaphore still bounds simultaneous HTTP sockets even when the
  bucket is slowing us down.
  Set `mailto` to a real email to join the Crossref polite pool.
- **Classifier** defaults to `max_workers: 4, max_inflight_requests: 4`
  against any OpenAI-compatible endpoint. OpenAI Tier 3+ and most
  self-hosted endpoints handle 10+ in-flight easily; small tiers
  should stay at 2–4. The classifier does not currently have a
  `max_rps` bucket — if your provider enforces a strict rps cap,
  lower `max_inflight_requests` accordingly.
- **429 / rate-limit handling** is per-request: each worker's own
  retry loop in `Classifier._post_chat` / `CrossrefClient._get`
  backs off on 5xx/429. The shared bucket + semaphore are the first
  line of defense; per-request retries handle whatever slips through.

### Configuration

```yaml
crossref:
  mailto: you@example.org     # set to join the Crossref polite pool
  request_delay_seconds: 0.0  # bucket handles pacing; leave at 0
  max_workers: 3              # keep <= max_inflight_requests
  max_inflight_requests: 3    # Crossref single-DOI concurrency cap
  max_rps: 10.0               # Crossref single-DOI rate cap (0 to disable)
  rps_burst: null             # null → same as max_rps
  lease_timeout_seconds: 300

classifier:
  max_workers: 4
  max_inflight_requests: 4
  lease_timeout_seconds: 300
```

Set `max_workers: 1` and `max_inflight_requests: 1` to force the
old strictly-sequential behavior.

### What stays sequential and why

- **Fetch** — arXiv and DBLP both want ~3s between requests per
  their polite-usage policies; most of wall time is in those sleeps,
  not parsing, so parallelizing gives a few percent at best. More
  importantly, concurrent fetches from multiple sources could race
  on the find-then-insert window in `db.upsert_paper` and create
  duplicate rows. Kept serial on purpose.
- **ACM indexing** — local CPU work over a few thousand rows,
  already finishes in seconds.
- **Export** — deterministic Markdown/JSON rendering, also fast.
- **Stage ordering** — enrich must finish before classify. Running
  them concurrently would race on `update_paper_abstract`'s
  `classification_input_hash` clearing: classify could read a stale
  abstract, compute a hash, post to GPT, and later write a row with
  a hash that doesn't match the paper's current state. Stages stay
  strictly sequential; parallelism lives *inside* each stage.

### Interrupt handling (parallel variant)

Same invariant as the sequential version: first Ctrl-C sets
`StopFlag`; workers observe it between requests (before claiming,
before the rate semaphore, inside the semaphore before the HTTP
call). Workers finish whatever HTTP call they're currently mid-way
through — Python's stdlib httpx has no reliable request-cancellation
— then return cleanly. The pool drains via `as_completed`, committed
per-paper results stay durable, unclaimed papers get their leases
released on the fast path, claimed-but-unfinished papers release
their lease via expiry. Second Ctrl-C raises `KeyboardInterrupt`.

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

- **DBLP dump download is ~600 MB.** Dump mode is the default because
  it's dramatically more reliable than repeated API calls, but the
  one-time download isn't free. Set `dblp.mode: api` to use the
  per-volume BHT XML fetcher instead, or pre-populate
  `dblp_data/dblp.xml.gz` out-of-band (e.g., from a shared cache).
- **Venue aliases / PACMPL-style records need explicit rules.**
  DBLP's per-record metadata is sometimes surprising: OOPSLA moved
  from a single `OOPSLA` number to `OOPSLA1`/`OOPSLA2` once it went
  biannual; ICFP papers live under `Proc. ACM Program. Lang.` with
  `<number>ICFP</number>`; pre-2017 conference proceedings still use
  `conf/<venue>/<venue><year>`. The default `dblp.venues` rules
  cover all the common cases for the six PL venues, but venues added
  by the user need a rule with the correct `key_prefixes` and
  `pacmpl_numbers` entries.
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
  and `toc:` prefixes don't actually scope the result set. This is
  why `plp` skips the search API entirely and uses the official XML
  dump (default) or per-volume BHT XML endpoints (api fallback).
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
- `src/plp/sources/dblp/` — DBLP package
  - `dump.py` — default: full XML dump download + streaming parse
  - `api.py` — fallback: per-volume BHT XML fetcher
  - `__init__.py` — mode dispatcher
- `src/plp/sources/crossref.py` — Crossref enricher (DOI + title search)
- `src/plp/acm.py` — ACM DL indexer (no HTML scraping)
- `src/plp/views.py` — view modes (latest/arxiv/venues/acm/topics/uncategorized)
- `src/plp/classifier.py` — GPT-compatible client + validation + hashes
- `src/plp/exporters/` — deterministic, atomic exporters
- `src/plp/pipeline.py` — orchestration + Ctrl-C handling
- `src/plp/cli.py` — Typer CLI entry point
