"""Configuration loading.

Settings are loaded from a YAML file. Missing sections inherit sane
defaults, so partial configs still work.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


DEFAULT_TAXONOMY: list[dict[str, str]] = [
    {"label": "type-systems", "description": "Type theory, type inference, refinement/dependent types, effect systems."},
    {"label": "semantics", "description": "Operational/denotational/axiomatic semantics, equational theories."},
    {"label": "program-logics", "description": "Hoare, separation, concurrent separation, relational logics."},
    {"label": "verification", "description": "Proof-based verification, interactive provers, certified software."},
    {"label": "program-analysis", "description": "Static/dynamic analysis, abstract interpretation, dataflow."},
    {"label": "compilers", "description": "Compilation, IRs, optimization, code generation, JITs."},
    {"label": "runtime-systems", "description": "GC, memory management, VMs, scheduling, runtime layers."},
    {"label": "program-synthesis", "description": "Inductive/deductive synthesis, sketching, repair."},
    {"label": "concurrency", "description": "Concurrency, parallelism, weak memory, distributed semantics."},
    {"label": "security", "description": "Language-based security, info-flow, sandboxing, crypto-in-language."},
    {"label": "databases-and-languages", "description": "Query languages, FRP-over-data, language-integrated queries."},
    {"label": "probabilistic-programming", "description": "Probabilistic languages, inference, Bayesian semantics."},
    {"label": "language-design", "description": "New languages, DSLs, macro systems, meta-programming."},
    {"label": "software-engineering", "description": "PL-adjacent SE: testing, fuzzing, refactoring, empirical studies."},
    {"label": "uncategorized", "description": "Not clearly PL, or insufficient information to classify."},
]

DEFAULT_DBLP_PACMPL_SECTIONS: dict[str, list[str]] = {
    # Venue label → list of <number> values that count as that venue in
    # PACMPL volume XMLs. OOPSLA moved from a single "OOPSLA" section
    # to split "OOPSLA1"/"OOPSLA2" once it became biannual.
    "POPL": ["POPL"],
    "PLDI": ["PLDI"],
    "ICFP": ["ICFP"],
    "OOPSLA": ["OOPSLA", "OOPSLA1", "OOPSLA2"],
}


DEFAULT_DBLP_CONFS: list[dict[str, Any]] = [
    # Venues that still publish through traditional LNCS-style
    # proceedings, not PACMPL. Used by the ``api`` fallback mode only.
    {
        "name": "ESOP",
        "stream": "conf/esop",
        "split_suffixes": ["", "-1", "-2", "-3"],
    },
    {
        "name": "ECOOP",
        "stream": "conf/ecoop",
        "split_suffixes": [""],
    },
]


DEFAULT_DBLP_DUMP_VENUES: list[dict[str, Any]] = [
    # Match rules used by dump-mode ingestion to classify a DBLP record:
    #
    # - ``key_prefixes``: applied to ``<inproceedings>``/``<article>``
    #   element keys. Any DBLP key that starts with one of these
    #   prefixes is tagged with the named venue.
    # - ``pacmpl_numbers``: for ``<article>`` elements whose
    #   ``<journal>`` is "Proc. ACM Program. Lang.", we match the
    #   ``<number>`` element against this list.
    {"name": "POPL", "key_prefixes": ["conf/popl/"], "pacmpl_numbers": ["POPL"]},
    {"name": "PLDI", "key_prefixes": ["conf/pldi/"], "pacmpl_numbers": ["PLDI"]},
    {"name": "OOPSLA", "key_prefixes": ["conf/oopsla/"], "pacmpl_numbers": ["OOPSLA", "OOPSLA1", "OOPSLA2"]},
    {"name": "ICFP", "key_prefixes": ["conf/icfp/"], "pacmpl_numbers": ["ICFP"]},
    {"name": "ESOP", "key_prefixes": ["conf/esop/"], "pacmpl_numbers": []},
    {"name": "ECOOP", "key_prefixes": ["conf/ecoop/"], "pacmpl_numbers": []},
]


@dataclass
class ArxivEnrichConfig:
    """Title-search-based arXiv enricher.

    Unlike the discovery fetcher above, this one takes an individual
    paper (which may have no arXiv id) and queries arXiv's title index
    to find a matching preprint. Used to fill in abstracts for
    DBLP-only papers whose published version is also on arXiv.
    """

    enabled: bool = False
    # arXiv's polite-usage policy asks for 3s between requests, so
    # title-search has to run slowly. Keep concurrency at 1 by default.
    request_delay_seconds: float = 3.0
    request_timeout_seconds: float = 60.0
    max_retries: int = 2
    max_title_search_results: int = 5
    max_workers: int = 1
    max_inflight_requests: int = 1
    max_rps: float = 0.3  # ~ 1 request per 3 seconds
    rps_burst: Optional[float] = 1
    lease_timeout_seconds: int = 300
    retry_cooldown_seconds: int = 3600


@dataclass
class ArxivConfig:
    enabled: bool = True
    categories: list[str] = field(default_factory=lambda: ["cs.PL"])
    page_size: int = 100
    max_pages: int = 10
    refresh_window_days: int = 120
    request_delay_seconds: float = 3.0
    base_url: str = "https://export.arxiv.org/api/query"
    # Title-search-based enricher (opt-in). See ArxivEnrichConfig above.
    enrich: ArxivEnrichConfig = field(default_factory=ArxivEnrichConfig)


@dataclass
class DblpPacmplConfig:
    """Mapping between PACMPL volumes and the venues they carry.

    Used by the API-fallback mode only. Dump mode reads ``<number>``
    directly from each article via ``DblpVenueRule.pacmpl_numbers``.
    """

    enabled: bool = True
    first_volume: int = 1
    first_year: int = 2017
    sections: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_DBLP_PACMPL_SECTIONS.items()}
    )


@dataclass
class DblpConfVenue:
    """A conference fetched via the API-fallback mode's per-volume XML endpoints."""

    name: str = ""
    stream: str = ""
    split_suffixes: list[str] = field(default_factory=lambda: [""])


@dataclass
class DblpApiFallbackConfig:
    """Settings specific to ``dblp.mode == "api"``.

    Preserved for users who want to keep the network-chatty BHT fetcher
    as a fallback when they can't afford the full-dump download.
    """

    pacmpl: DblpPacmplConfig = field(default_factory=DblpPacmplConfig)
    confs: list[DblpConfVenue] = field(
        default_factory=lambda: [DblpConfVenue(**c) for c in DEFAULT_DBLP_CONFS]
    )
    refresh_window_years: int = 3
    request_delay_seconds: float = 3.0
    request_timeout_seconds: float = 60.0
    base_url: str = "https://dblp.org"


@dataclass
class DblpVenueRule:
    """Venue classification rule used by dump-mode ingestion.

    A DBLP record is classified as this venue when either:

    - its DBLP key starts with any of ``key_prefixes``, or
    - it is a PACMPL article whose ``<number>`` is in
      ``pacmpl_numbers``.
    """

    name: str = ""
    key_prefixes: list[str] = field(default_factory=list)
    pacmpl_numbers: list[str] = field(default_factory=list)


@dataclass
class DblpConfig:
    """DBLP ingestion settings.

    ``mode`` picks the backend:

    - ``"dump"`` (default) — download DBLP's official XML dataset once,
      cache it locally, and stream-parse it. Far fewer HTTP requests
      and no reliance on per-venue-per-year search endpoints.
    - ``"api"`` — fallback: per-volume BHT XML via
      ``https://dblp.org/db/...``. Kept for users who can't afford the
      full-dump download.
    """

    enabled: bool = True
    mode: str = "dump"

    # -- dump mode ---------------------------------------------------------
    dump_url: str = "https://dblp.org/xml/dblp.xml.gz"
    dtd_url: str = "https://dblp.org/xml/dblp.dtd"
    local_xml_gz_path: str = "dblp_data/dblp.xml.gz"
    # If set, ``local_xml_path`` is read directly (useful for
    # pre-uncompressed dumps or test fixtures). Leave ``None`` to
    # stream-decompress from ``local_xml_gz_path``.
    local_xml_path: Optional[str] = None
    local_dtd_path: str = "dblp_data/dblp.dtd"
    refresh_ttl_days: int = 30
    force_download: bool = False
    request_timeout_seconds: float = 300.0

    # -- shared across modes -----------------------------------------------
    # Dump mode consults ``venues`` directly; API mode consults
    # ``api.pacmpl.sections`` + ``api.confs``.
    venues: list[DblpVenueRule] = field(
        default_factory=lambda: [DblpVenueRule(**v) for v in DEFAULT_DBLP_DUMP_VENUES]
    )
    year_from: Optional[int] = None  # inclusive; None → no lower bound
    year_to: Optional[int] = None    # inclusive; None → current year

    # -- api fallback ------------------------------------------------------
    api: DblpApiFallbackConfig = field(default_factory=DblpApiFallbackConfig)


@dataclass
class CacheConfig:
    recent_ttl_seconds: int = 6 * 60 * 60  # 6h for "recent" queries
    stable_ttl_seconds: int = 30 * 24 * 60 * 60  # 30d for older/stable pages
    empty_ttl_seconds: int = 10 * 60  # 10m for empty successful results


@dataclass
class CrossrefConfig:
    enabled: bool = False
    mailto: Optional[str] = None
    base_url: str = "https://api.crossref.org"
    # Per-request politeness delay applied INSIDE ``CrossrefClient``.
    # Defaults to 0.0 because the ``max_rps`` token bucket below is
    # now the rate shaper; leave this at 0 unless you explicitly
    # disable the bucket.
    request_delay_seconds: float = 0.0
    request_timeout_seconds: float = 30.0
    cache_ttl_days: int = 30
    search_cache_ttl_days: int = 3
    enrich_from_doi: bool = True
    search_by_title_fallback: bool = False
    max_title_search_results: int = 3
    max_retries: int = 2
    # Crossref's published limits for single-DOI requests are 10 rps
    # and 3 concurrent connections
    # (https://www.crossref.org/blog/announcing-changes-to-rest-api-rate-limits/).
    #
    # ``max_inflight_requests`` is the HARD concurrency cap, enforced
    # by a shared semaphore. ``max_workers`` can be ``>=``
    # max_inflight_requests without effect (extra workers block on
    # the semaphore); we set them equal by default.
    #
    # ``max_rps`` is the HARD rate cap, enforced by a shared
    # ``TokenBucket``. ``0`` disables the bucket (anonymous users who
    # want to fall back to per-request delays can set it to 0 and
    # bump ``request_delay_seconds``).
    #
    # ``rps_burst`` defines the max single-shot burst allowed by the
    # bucket. Defaults to the same value as ``max_rps`` (i.e. 1s of
    # rate) which keeps steady-state traffic flat. Set it higher only
    # if you know your bursty patterns are explicitly allowed.
    max_workers: int = 3
    max_inflight_requests: int = 3
    max_rps: float = 10.0
    rps_burst: Optional[float] = None
    lease_timeout_seconds: int = 300
    # When a Crossref call fails (3× 429, network error, ...) we write
    # a ``failed`` row stamped with the current input_hash. Without a
    # cooldown those rows would be pinned forever. This mirrors the
    # classifier's ``retry_cooldown_seconds`` behavior: after the
    # cooldown elapses, the ``failed`` row is retried on the next
    # enrich pass even though its input_hash still matches.
    retry_cooldown_seconds: int = 3600


@dataclass
class OpenAlexConfig:
    """Enrichment settings for the OpenAlex REST API.

    OpenAlex (https://docs.openalex.org/) is a free, open metadata
    graph. Its value for ``plp`` is the ``abstract_inverted_index``
    field — OpenAlex has reconstructed abstracts for many older CS
    papers where Crossref has nothing. We only hit the API for
    papers that already exist in the DB; OpenAlex is an enricher,
    not a discovery source.
    """

    enabled: bool = False
    mailto: Optional[str] = None  # joins the polite pool
    base_url: str = "https://api.openalex.org"
    # The TokenBucket + in-flight semaphore combo is the real rate
    # shaper; request_delay_seconds is an extra safety margin for
    # anonymous users.
    request_delay_seconds: float = 0.0
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    cache_ttl_days: int = 30
    search_cache_ttl_days: int = 3
    enrich_from_doi: bool = True
    search_by_title_fallback: bool = False
    max_title_search_results: int = 5
    # OpenAlex's published policy:
    # https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication
    # 10 req/sec is a soft ceiling for all users; the polite pool (via
    # mailto) just guarantees better queueing. Defaults match.
    max_workers: int = 5
    max_inflight_requests: int = 5
    max_rps: float = 10.0
    rps_burst: Optional[float] = None
    lease_timeout_seconds: int = 300
    retry_cooldown_seconds: int = 3600


@dataclass
class AcmConfig:
    enabled: bool = True
    doi_prefixes: list[str] = field(default_factory=lambda: ["10.1145/"])
    acm_url_hosts: list[str] = field(default_factory=lambda: ["dl.acm.org"])
    crossref_member_id: str = "320"  # ACM's Crossref member id
    # Only emit an ACM DL URL if the DOI prefix is known-ACM; otherwise
    # use only the DOI URL so we never link to a page that isn't ours.
    emit_dl_url_when_doi_prefix_matches: bool = True


@dataclass
class ClassifierConfig:
    enabled: bool = True
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None  # may be None; env var used instead
    api_key_env: str = "GPT_API_KEY"
    # Which endpoint shape to call:
    #   "chat_completions" → POST {base_url}/chat/completions
    #                        (the classic OpenAI Chat Completions API)
    #   "responses"        → POST {base_url}/responses
    #                        (OpenAI's newer Responses API; useful for
    #                        providers whose Chat Completions
    #                        translator is unreliable under load)
    api_style: str = "chat_completions"
    timeout_seconds: float = 60.0
    max_retries: int = 2
    structured_json_mode: bool = True
    temperature: float = 0.0
    prompt_version: str = "v1"
    retry_cooldown_seconds: int = 60 * 60  # skip failed papers for 1h
    batch_commit_size: int = 1  # commit after each paper by default
    # Bounded parallelism. ``max_workers`` is the thread-pool size;
    # ``max_inflight_requests`` bounds concurrent outbound HTTP calls
    # to the classifier endpoint via a shared semaphore.
    max_workers: int = 4
    max_inflight_requests: int = 4
    lease_timeout_seconds: int = 300


@dataclass
class OutputConfig:
    markdown_path: str = "out/papers.md"
    json_path: str = "out/papers.json"


@dataclass
class Config:
    db_path: str = "plp.sqlite"
    output: OutputConfig = field(default_factory=OutputConfig)
    arxiv: ArxivConfig = field(default_factory=ArxivConfig)
    dblp: DblpConfig = field(default_factory=DblpConfig)
    crossref: CrossrefConfig = field(default_factory=CrossrefConfig)
    openalex: OpenAlexConfig = field(default_factory=OpenAlexConfig)
    acm: AcmConfig = field(default_factory=AcmConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    taxonomy: list[dict[str, str]] = field(default_factory=lambda: list(DEFAULT_TAXONOMY))

    def taxonomy_labels(self) -> list[str]:
        return [item["label"] for item in self.taxonomy]

    def classifier_api_key(self) -> Optional[str]:
        if self.classifier.api_key:
            return self.classifier.api_key
        return os.environ.get(self.classifier.api_key_env)


def _merge(dst: Any, src: Any) -> Any:
    """Recursively merge ``src`` into dataclass ``dst``."""
    if src is None:
        return dst
    for key, value in src.items():
        if not hasattr(dst, key):
            # Unknown keys are ignored to stay forward-compatible.
            continue
        current = getattr(dst, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            setattr(dst, key, _merge(current, value))
        else:
            setattr(dst, key, value)
    return dst


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a ``Config``.

    Missing file or missing sections fall back to defaults.
    """
    cfg = Config()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    _merge(cfg, data)
    # ``_merge`` leaves list-of-dicts values as raw dicts; coerce
    # dump-mode venue rules and api-mode confs into proper dataclass
    # instances so downstream code can access fields by attribute.
    cfg.dblp.venues = [
        v if isinstance(v, DblpVenueRule) else DblpVenueRule(**v)
        for v in cfg.dblp.venues
    ]
    cfg.dblp.api.confs = [
        c if isinstance(c, DblpConfVenue) else DblpConfVenue(**c)
        for c in cfg.dblp.api.confs
    ]
    return cfg


EXAMPLE_CONFIG_YAML = """# plp configuration
# See README.md for a description of each field.

db_path: plp.sqlite

output:
  markdown_path: out/papers.md
  json_path: out/papers.json

arxiv:
  enabled: true
  categories:
    - cs.PL
  page_size: 100
  max_pages: 10
  refresh_window_days: 120
  request_delay_seconds: 3.0
  # Title-search-based arXiv enricher (opt-in). Looks up papers by
  # their normalized title to find a matching preprint. Fills in
  # abstracts for DBLP-only papers whose published version is also
  # on arXiv. Respects arXiv's strict 3-second politeness delay.
  enrich:
    enabled: false
    request_delay_seconds: 3.0
    request_timeout_seconds: 60
    max_retries: 2
    max_title_search_results: 5
    max_workers: 1
    max_inflight_requests: 1
    max_rps: 0.3
    rps_burst: 1
    lease_timeout_seconds: 300
    retry_cooldown_seconds: 3600

dblp:
  enabled: true
  mode: dump              # "dump" (default) or "api" fallback — see README

  # -- dump mode ---------------------------------------------------------
  # DBLP publishes its full dataset as a single gzipped XML. We download
  # it once, cache it locally, and stream-parse it. ~600 MB compressed,
  # ~5 GB uncompressed — check your disk before enabling.
  dump_url: https://dblp.org/xml/dblp.xml.gz
  dtd_url:  https://dblp.org/xml/dblp.dtd
  local_xml_gz_path: dblp_data/dblp.xml.gz
  local_dtd_path:    dblp_data/dblp.dtd
  # If you pre-uncompress the dump you can point local_xml_path at the
  # plain XML; otherwise leave it null and we stream from the .gz.
  local_xml_path: null
  refresh_ttl_days: 30
  force_download: false
  request_timeout_seconds: 300

  # Year filter applied during dump ingestion. Leave both null to
  # ingest every record that matches a venue rule.
  year_from: 2020
  year_to: null   # null → current year

  # Dump-mode venue classification rules. Each record is tagged with
  # the first venue whose rule it matches.
  venues:
    - name: POPL
      key_prefixes: ["conf/popl/"]
      pacmpl_numbers: ["POPL"]
    - name: PLDI
      key_prefixes: ["conf/pldi/"]
      pacmpl_numbers: ["PLDI"]
    - name: OOPSLA
      key_prefixes: ["conf/oopsla/"]
      pacmpl_numbers: ["OOPSLA", "OOPSLA1", "OOPSLA2"]
    - name: ICFP
      key_prefixes: ["conf/icfp/"]
      pacmpl_numbers: ["ICFP"]
    - name: ESOP
      key_prefixes: ["conf/esop/"]
      pacmpl_numbers: []
    - name: ECOOP
      key_prefixes: ["conf/ecoop/"]
      pacmpl_numbers: []

  # -- api fallback mode -------------------------------------------------
  # Only consulted when mode == "api". Issues per-volume BHT XML GETs
  # against https://dblp.org/db/... — more network traffic than dump
  # mode but needs no local storage.
  api:
    refresh_window_years: 3
    request_delay_seconds: 3.0
    request_timeout_seconds: 60
    pacmpl:
      enabled: true
      first_volume: 1
      first_year: 2017
      sections:
        POPL:   ["POPL"]
        PLDI:   ["PLDI"]
        ICFP:   ["ICFP"]
        OOPSLA: ["OOPSLA", "OOPSLA1", "OOPSLA2"]
    confs:
      - name: ESOP
        stream: conf/esop
        split_suffixes: ["", "-1", "-2", "-3"]
      - name: ECOOP
        stream: conf/ecoop
        split_suffixes: [""]

crossref:
  enabled: false              # opt-in: enable only if you want DOI enrichment
  mailto: null                # set to your email for the Crossref "polite pool"
  # ``max_rps`` below is now the rate shaper; leave this at 0 unless
  # you disable the bucket (max_rps: 0).
  request_delay_seconds: 0.0
  request_timeout_seconds: 30
  cache_ttl_days: 30          # DOI metadata is stable; long TTL
  search_cache_ttl_days: 3    # title searches expire faster
  enrich_from_doi: true       # /works/{doi} lookups
  search_by_title_fallback: false  # conservative: only enable if you need it
  max_title_search_results: 3
  max_retries: 2
  # Crossref's published single-DOI limits are 10 rps and 3 concurrent
  # (https://www.crossref.org/blog/announcing-changes-to-rest-api-rate-limits/).
  # max_inflight_requests is the HARD concurrency cap (semaphore) and
  # max_rps is the HARD rate cap (token bucket). Both must be honored.
  # Set max_rps to 0 to disable the bucket entirely.
  max_workers: 3
  max_inflight_requests: 3
  max_rps: 10.0
  rps_burst: null             # null → same as max_rps (1s of rate)
  lease_timeout_seconds: 300
  # Retry cooldown for ``failed`` enrichment rows. Without this,
  # 429/network errors would pin the input hash and the row would be
  # skipped forever. Mirrors classifier.retry_cooldown_seconds.
  retry_cooldown_seconds: 3600

openalex:
  enabled: false              # opt-in: fills in abstracts Crossref lacks
  mailto: null                # set to your email for the polite pool
  request_delay_seconds: 0.0
  request_timeout_seconds: 30
  cache_ttl_days: 30
  search_cache_ttl_days: 3
  enrich_from_doi: true
  search_by_title_fallback: false
  max_title_search_results: 5
  max_retries: 2
  # OpenAlex publishes a 10 req/sec soft limit. The TokenBucket below
  # is the real shaper; anonymous users can drop max_workers to 2.
  max_workers: 5
  max_inflight_requests: 5
  max_rps: 10.0
  rps_burst: null
  lease_timeout_seconds: 300
  retry_cooldown_seconds: 3600

acm:
  enabled: true
  doi_prefixes:
    - "10.1145/"
  acm_url_hosts:
    - "dl.acm.org"
  crossref_member_id: "320"
  emit_dl_url_when_doi_prefix_matches: true

cache:
  recent_ttl_seconds: 21600    # 6 hours
  stable_ttl_seconds: 2592000  # 30 days
  empty_ttl_seconds: 600       # 10 minutes

classifier:
  enabled: true
  base_url: https://api.openai.com/v1
  model: gpt-4o-mini
  # api_key: sk-...    # prefer env var GPT_API_KEY
  api_key_env: GPT_API_KEY
  # Which endpoint shape to call:
  #   "chat_completions" (default): POST {base_url}/chat/completions
  #   "responses":                  POST {base_url}/responses
  # If your provider's chat-completions translator returns empty
  # content under load, switch to "responses".
  api_style: chat_completions
  timeout_seconds: 60
  max_retries: 2
  structured_json_mode: true
  temperature: 0.0
  prompt_version: v1
  retry_cooldown_seconds: 3600
  # Bounded parallel classification. A shared semaphore bounds
  # concurrent HTTP requests to the classifier endpoint. Tune up if
  # your provider tolerates it; leave at 1/1 for strict serialism.
  max_workers: 4
  max_inflight_requests: 4
  lease_timeout_seconds: 300

# The taxonomy; classifier must pick the primary label from this list.
taxonomy:
  - { label: type-systems,           description: "Type theory, type inference, refinement/dependent types, effect systems." }
  - { label: semantics,              description: "Operational/denotational/axiomatic semantics, equational theories." }
  - { label: program-logics,         description: "Hoare, separation, concurrent separation, relational logics." }
  - { label: verification,           description: "Proof-based verification, interactive provers, certified software." }
  - { label: program-analysis,       description: "Static/dynamic analysis, abstract interpretation, dataflow." }
  - { label: compilers,              description: "Compilation, IRs, optimization, code generation, JITs." }
  - { label: runtime-systems,        description: "GC, memory management, VMs, scheduling, runtime layers." }
  - { label: program-synthesis,      description: "Inductive/deductive synthesis, sketching, repair." }
  - { label: concurrency,            description: "Concurrency, parallelism, weak memory, distributed semantics." }
  - { label: security,               description: "Language-based security, info-flow, sandboxing, crypto-in-language." }
  - { label: databases-and-languages,description: "Query languages, FRP-over-data, language-integrated queries." }
  - { label: probabilistic-programming, description: "Probabilistic languages, inference, Bayesian semantics." }
  - { label: language-design,        description: "New languages, DSLs, macro systems, meta-programming." }
  - { label: software-engineering,   description: "PL-adjacent SE: testing, fuzzing, refactoring, empirical studies." }
  - { label: uncategorized,          description: "Not clearly PL, or insufficient information to classify." }
"""


def write_example_config(path: str | Path) -> Path:
    """Write the example config to ``path`` (refuses to overwrite)."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(EXAMPLE_CONFIG_YAML, encoding="utf-8")
    return p
