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

DEFAULT_DBLP_VENUES: list[dict[str, Any]] = [
    # Core PL venues. SAS/VMCAI/CPP deliberately excluded per spec.
    {"name": "POPL", "queries": ["stream:conf/popl", "stream:journals/pacmpl number:POPL"]},
    {"name": "PLDI", "queries": ["stream:conf/pldi", "stream:journals/pacmpl number:PLDI"]},
    {"name": "OOPSLA", "queries": ["stream:conf/oopsla", "stream:journals/pacmpl number:OOPSLA", "stream:journals/pacmpl number:OOPSLA1", "stream:journals/pacmpl number:OOPSLA2"]},
    {"name": "ICFP", "queries": ["stream:conf/icfp", "stream:journals/pacmpl number:ICFP"]},
    {"name": "ESOP", "queries": ["stream:conf/esop"]},
    {"name": "ECOOP", "queries": ["stream:conf/ecoop"]},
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
class DblpConfig:
    enabled: bool = True
    venues: list[dict[str, Any]] = field(default_factory=lambda: list(DEFAULT_DBLP_VENUES))
    year_min: Optional[int] = None  # if None, use refresh_window_years
    year_max: Optional[int] = None
    refresh_window_years: int = 3
    page_size: int = 1000
    max_pages: int = 5
    request_delay_seconds: float = 2.0
    base_url: str = "https://dblp.org/search/publ/api"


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
  page_size: 1000
  max_pages: 5
  request_delay_seconds: 2.0
  # year_min/year_max override refresh_window_years when set
  # year_min: 2022
  # year_max: 2025
  venues:
    - name: POPL
      queries:
        - "stream:conf/popl"
        - "stream:journals/pacmpl number:POPL"
    - name: PLDI
      queries:
        - "stream:conf/pldi"
        - "stream:journals/pacmpl number:PLDI"
    - name: OOPSLA
      queries:
        - "stream:conf/oopsla"
        - "stream:journals/pacmpl number:OOPSLA"
        - "stream:journals/pacmpl number:OOPSLA1"
        - "stream:journals/pacmpl number:OOPSLA2"
    - name: ICFP
      queries:
        - "stream:conf/icfp"
        - "stream:journals/pacmpl number:ICFP"
    - name: ESOP
      queries:
        - "stream:conf/esop"
    - name: ECOOP
      queries:
        - "stream:conf/ecoop"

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
