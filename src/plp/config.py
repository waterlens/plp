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
    # proceedings, not PACMPL.
    {
        "name": "ESOP",
        "stream": "conf/esop",
        # ESOP frequently splits across multiple LNCS volumes; try the
        # base filename first, then -1 / -2 / -3 suffixes.
        "split_suffixes": ["", "-1", "-2", "-3"],
    },
    {
        "name": "ECOOP",
        "stream": "conf/ecoop",
        "split_suffixes": [""],
    },
]


@dataclass
class ArxivConfig:
    enabled: bool = True
    categories: list[str] = field(default_factory=lambda: ["cs.PL"])
    page_size: int = 100
    max_pages: int = 10
    refresh_window_days: int = 120
    request_delay_seconds: float = 3.0
    base_url: str = "https://export.arxiv.org/api/query"


@dataclass
class DblpPacmplConfig:
    """Mapping between PACMPL volumes and the venues they carry.

    ``first_volume`` at ``first_year``; each subsequent volume bumps the
    year by one. ``sections`` maps the user-visible venue label to a
    list of ``<number>`` values found inside the PACMPL volume XML
    (POPL, PLDI, ICFP, OOPSLA, OOPSLA1, OOPSLA2, ...).
    """

    enabled: bool = True
    first_volume: int = 1
    first_year: int = 2017
    sections: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_DBLP_PACMPL_SECTIONS.items()}
    )


@dataclass
class DblpConfVenue:
    """A conference that publishes through LNCS-style proceedings.

    Fetched via ``https://dblp.org/db/<stream>/<slug><year><suffix>.xml``
    where ``slug`` is the last path component of ``stream`` (``conf/esop`` → ``esop``).
    """

    name: str = ""
    stream: str = ""
    split_suffixes: list[str] = field(default_factory=lambda: [""])


@dataclass
class DblpConfig:
    enabled: bool = True
    # Effective year range: ``[year_min, year_max]`` if both set,
    # otherwise ``[current_year - refresh_window_years + 1, current_year]``.
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    refresh_window_years: int = 3
    request_delay_seconds: float = 3.0
    request_timeout_seconds: float = 60.0
    base_url: str = "https://dblp.org"
    pacmpl: DblpPacmplConfig = field(default_factory=DblpPacmplConfig)
    confs: list[DblpConfVenue] = field(
        default_factory=lambda: [DblpConfVenue(**c) for c in DEFAULT_DBLP_CONFS]
    )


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
    request_delay_seconds: float = 1.0
    request_timeout_seconds: float = 30.0
    cache_ttl_days: int = 30
    search_cache_ttl_days: int = 3
    enrich_from_doi: bool = True
    search_by_title_fallback: bool = False
    max_title_search_results: int = 3
    max_retries: int = 2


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
    timeout_seconds: float = 60.0
    max_retries: int = 2
    structured_json_mode: bool = True
    temperature: float = 0.0
    prompt_version: str = "v1"
    retry_cooldown_seconds: int = 60 * 60  # skip failed papers for 1h
    batch_commit_size: int = 1  # commit after each paper by default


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
    # ``dblp.confs`` into proper dataclass instances so downstream code
    # can access ``conf.name`` etc.
    cfg.dblp.confs = [
        c if isinstance(c, DblpConfVenue) else DblpConfVenue(**c)
        for c in cfg.dblp.confs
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

dblp:
  enabled: true
  refresh_window_years: 3
  request_delay_seconds: 3.0
  request_timeout_seconds: 60
  # year_min/year_max override refresh_window_years when set
  # year_min: 2022
  # year_max: 2026

  # PACMPL is the journal form of POPL/PLDI/ICFP/OOPSLA (2017 onward).
  # PACMPL volume 1 == 2017; each subsequent volume bumps the year by 1.
  pacmpl:
    enabled: true
    first_volume: 1
    first_year: 2017
    # Venue label -> the <number> values in the volume XML that count
    # as that venue. OOPSLA moved from a single section to OOPSLA1/2
    # once it became biannual.
    sections:
      POPL:   ["POPL"]
      PLDI:   ["PLDI"]
      ICFP:   ["ICFP"]
      OOPSLA: ["OOPSLA", "OOPSLA1", "OOPSLA2"]

  # Venues that still publish through LNCS-style proceedings.
  # Fetched via https://dblp.org/db/<stream>/<slug><year><suffix>.xml
  # where <slug> is the last segment of <stream>.
  confs:
    - name: ESOP
      stream: conf/esop
      # ESOP frequently splits across several LNCS volumes; we probe
      # base -> -1 -> -2 -> -3 and stop at the first 404.
      split_suffixes: ["", "-1", "-2", "-3"]
    - name: ECOOP
      stream: conf/ecoop
      split_suffixes: [""]

crossref:
  enabled: false              # opt-in: enable only if you want DOI enrichment
  mailto: null                # set to your email for the Crossref "polite pool"
  request_delay_seconds: 1.0
  request_timeout_seconds: 30
  cache_ttl_days: 30          # DOI metadata is stable; long TTL
  search_cache_ttl_days: 3    # title searches expire faster
  enrich_from_doi: true       # /works/{doi} lookups
  search_by_title_fallback: false  # conservative: only enable if you need it
  max_title_search_results: 3
  max_retries: 2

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
  timeout_seconds: 60
  max_retries: 2
  structured_json_mode: true
  temperature: 0.0
  prompt_version: v1
  retry_cooldown_seconds: 3600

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
