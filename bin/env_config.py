"""
Centralized environment variable configuration for SKOL scripts.

This module provides a unified way to read configuration from environment
variables with sensible defaults, used by all bin scripts.

Configuration priority (highest to lowest):
1. Command-line arguments
2. Experiment values (from skol_experiments CouchDB, when --experiment is set)
3. Environment variables
4. /home/skol/.skol_env file
5. Default values
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List, Set

# Cache for .skol_env file contents
_skol_env_cache: Optional[Dict[str, str]] = None


def _load_skol_env() -> Dict[str, str]:
    """
    Load configuration from /home/skol/.skol_env file.

    This file uses VAR=value syntax (compatible with shell source but not exported).
    We parse it to provide fallback values when environment variables aren't set.

    Returns:
        Dictionary of key-value pairs from the file
    """
    global _skol_env_cache
    if _skol_env_cache is not None:
        return _skol_env_cache

    _skol_env_cache = {}
    # Check both the production path and the current user's home directory.
    # Later paths override earlier ones so ~/.skol_env takes precedence over
    # the shared /home/skol/.skol_env on dev machines.
    candidate_paths = [
        Path('/home/skol/.skol_env'),
        Path.home() / '.skol_env',
    ]
    seen: Set[Path] = set()
    for skol_env_path in candidate_paths:
        if skol_env_path in seen or not skol_env_path.exists():
            continue
        seen.add(skol_env_path)
        try:
            with open(skol_env_path) as f:
                for line in f:
                    line = line.strip()
                    # Skip comments and empty lines
                    if not line or line.startswith('#'):
                        continue
                    # Parse VAR=value (handle quoted values)
                    if '=' in line:
                        key, _, value = line.partition('=')
                        key = key.strip()
                        value = value.strip()
                        # Remove surrounding quotes if present
                        if (value.startswith('"') and value.endswith('"')) or \
                           (value.startswith("'") and value.endswith("'")):
                            value = value[1:-1]
                        _skol_env_cache[key] = value
        except (IOError, OSError):
            pass  # File not readable, use defaults

    return _skol_env_cache


from skol_share import share_dir as _share_dir  # noqa: E402
from treatments_to_structured.merge_metric import (  # noqa: E402
    DEFAULT_MERGE_THRESHOLD as _DEFAULT_MERGE_THRESHOLD,
)


def _get_env(key: str, default: str = '') -> str:
    """
    Get environment variable with fallback to .skol_env file.

    Args:
        key: Environment variable name
        default: Default value if not found anywhere

    Returns:
        Value from environment, .skol_env file, or default
    """
    # First check environment
    value = os.environ.get(key)
    if value is not None:
        return value

    # Then check .skol_env file
    skol_env = _load_skol_env()
    if key in skol_env:
        return skol_env[key]

    return default


def _parse_optional_int(value: Optional[str]) -> Optional[int]:
    """Parse an optional integer from string, returning None if empty or invalid."""
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_embedding_expire(value: Optional[str]) -> Optional[int]:
    """Parse EMBEDDING_EXPIRE: only an explicit positive integer sets a TTL.

    Empty, "None", "0", negative values, or garbage all map to None
    (no expiration).  The previous behaviour — defaulting to a 2-day
    TTL — caused v3_hand embeddings to evaporate when the nightly
    refresh cron failed for two consecutive days; embeddings the
    pipeline depends on must persist until explicitly invalidated.
    """
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() == 'none':
        return None
    try:
        parsed = int(stripped)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _parse_doc_ids(value: Optional[str]) -> Optional[List[str]]:
    """Parse a comma-separated list of document IDs, returning None if empty."""
    if not value:
        return None
    return [doc_id.strip() for doc_id in value.split(',') if doc_id.strip()]


def _load_experiment(config: Dict[str, Any], experiment_name: str) -> Dict[str, Any]:
    """Load an experiment document from the skol_experiments CouchDB database.

    Uses lazy import of couchdb to avoid adding a hard dependency for scripts
    that don't use experiments.

    Args:
        config: Base configuration with CouchDB connection settings.
        experiment_name: The experiment document ID to load.

    Returns:
        The experiment document as a dict.

    Raises:
        SystemExit: If the experiment database or document is not found.
    """
    try:
        import couchdb as couchdb_lib
    except ImportError:
        print(
            "Error: python-couchdb is required for --experiment. "
            "Install it with: pip install couchdb",
            file=sys.stderr,
        )
        sys.exit(1)

    db_name = config.get('experiments_database', 'skol_experiments')
    try:
        server = couchdb_lib.Server(config['couchdb_url'])
        server.resource.credentials = (
            config['couchdb_username'],
            config['couchdb_password'],
        )
        if db_name not in server:
            print(
                f"Error: experiments database '{db_name}' not found.",
                file=sys.stderr,
            )
            sys.exit(1)
        db = server[db_name]
        doc = db.get(experiment_name)
        if doc is None:
            print(
                f"Error: experiment '{experiment_name}' not found in {db_name}.",
                file=sys.stderr,
            )
            sys.exit(1)
        return dict(doc)
    except SystemExit:
        raise
    except Exception as exc:
        print(
            f"Error: could not load experiment '{experiment_name}': {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


def _apply_experiment(
    config: Dict[str, Any],
    experiment_doc: Dict[str, Any],
    cli_explicit_keys: Set[str],
) -> None:
    """Apply experiment values to config, skipping CLI-explicit keys.

    Mapping from experiment document fields to config keys:
        experiment.databases.ingest                  -> ingest_db_name
        experiment.databases.training                -> training_database
        experiment.databases.annotations             -> annotations_db_name
        experiment.databases.annotations_eval        -> eval_annotations_db_name
        experiment.databases.treatments_prose  ->
            treatments_db_name, source_db, treatments_prose_db_name
        experiment.databases.treatments_structured   -> dest_db, treatments_structured_db_name
        experiment.databases.treatments        ->
            treatments_db_name, source_db          (deprecated alias)
        experiment.databases.treatments_full   ->
            dest_db                                (deprecated alias)
        experiment.databases.taxa              ->
            treatments_db_name, source_db          (deprecated alias)
        experiment.databases.taxa_full         ->
            dest_db                                (deprecated alias)
        experiment.databases.golden                  -> golden_db_name
        experiment.databases.golden_ann              -> golden_ann_db_name
        experiment.redis_keys.classifier_model       -> classifier_model_key
        experiment.redis_keys.embedding              -> embedding_name
        experiment.redis_keys.menus                  -> menus_key
        experiment.model_name                        -> model_name

    Args:
        config: The config dict to modify in place.
        experiment_doc: The experiment document from CouchDB.
        cli_explicit_keys: Set of config keys explicitly set via CLI args.
    """
    databases = experiment_doc.get('databases', {})
    redis_keys = experiment_doc.get('redis_keys', {})

    db_mapping = [
        ('ingest', ['ingest_db_name']),
        ('training', ['training_database']),
        ('annotations', ['annotations_db_name']),
        # Decision 2026-06-09: eval predictions land in a sibling
        # DB with the ``_eval`` suffix.  ``annotations_eval`` is the
        # experiment-doc field that lets operators override the
        # default (otherwise build_variables synthesises
        # ``{annotations_db}_eval`` automatically).
        ('annotations_eval', ['eval_annotations_db_name']),
        # Backward-compat: legacy doc-field names from before the
        # Step-3 (taxa→treatments) and 2026-06-10 (treatments→
        # treatments_prose/_structured) migrations.  Listed FIRST so
        # a later assignment of the canonical name can overwrite
        # them when both are present.
        ('taxa', ['treatments_db_name', 'source_db']),
        ('taxa_full', ['dest_db']),
        ('treatments', ['treatments_db_name', 'source_db']),
        ('treatments_full', ['dest_db']),
        # Post-2026-06-10 canonical doc-field names.  The prose tier
        # is what extract_treatments_to_couchdb writes; the
        # structured tier is what treatments_to_json writes.  Each
        # populates the legacy script-level key (treatments_db_name
        # / dest_db) AND the new role-named key so consumers can
        # opt into either.
        ('treatments_prose', [
            'treatments_db_name', 'source_db',
            'treatments_prose_db_name',
        ]),
        ('treatments_structured', [
            'dest_db', 'treatments_structured_db_name',
        ]),
        # Golden-set wiring (Step 1.B of docs/golden_v2_plan.md).
        # An experiment doc that omits these keys keeps the v1 default
        # values set in get_env_config(); v1 experiments stay correct.
        ('golden', ['golden_db_name']),
        ('golden_ann', ['golden_ann_db_name']),
        # bin/assess_treatments verdicts.
        ('treatment_quality', ['treatment_quality_db_name']),
    ]
    for exp_field, config_keys in db_mapping:
        value = databases.get(exp_field)
        if value:
            for config_key in config_keys:
                if config_key not in cli_explicit_keys:
                    config[config_key] = value

    redis_mapping = [
        ('classifier_model', 'classifier_model_key'),
        # v4 introduces a two-CRF pipeline (layout + treatment) keyed
        # by separate Redis bundles.  Experiment docs that opt into v4
        # carry these alongside (or instead of) the v3 single-model key.
        ('classifier_model_pass1', 'classifier_model_key_pass1'),
        ('classifier_model_pass2', 'classifier_model_key_pass2'),
        # The post-Step-7 single-CRF cutover: when an experiment doc
        # sets ``redis_keys.classifier_model_single``, predict_v4
        # defaults to single-CRF mode against that key.  CLI flags
        # (--single-crf-key / --pass1-key / --pass2-key) still
        # override the experiment-doc resolution.
        ('classifier_model_single', 'classifier_model_key_single'),
        ('embedding', 'embedding_name'),
        ('menus', 'menus_key'),
    ]
    for exp_field, config_key in redis_mapping:
        value = redis_keys.get(exp_field)
        if value:
            if config_key not in cli_explicit_keys:
                config[config_key] = value

    if experiment_doc.get('model_name') and 'model_name' not in cli_explicit_keys:
        config['model_name'] = experiment_doc['model_name']

    # Pipeline restructure: per-family pipeline modules look this
    # up via ``config['pipeline']``.  Required field — manage_experiment
    # rejects experiments that don't set it, with a migration hint.
    if (
        experiment_doc.get('pipeline')
        and 'pipeline' not in cli_explicit_keys
    ):
        config['pipeline'] = experiment_doc['pipeline']

    # P2a (docs/plans/vocab-tree-narrowing.md): the map version the
    # experiment's json_canonical is made with, {synonyms, spellings}.
    # Written only by `canonicalize_json --pin`.
    if experiment_doc.get('vocab_canonical'):
        config['vocab_canonical'] = dict(experiment_doc['vocab_canonical'])


def common_parser() -> argparse.ArgumentParser:
    """The shared parser holding the common (env_config) CLI flags.

    ``add_help=False`` so it can serve as an argparse ``parents=[...]``
    parent: a ``bin/`` script builds its own parser with
    ``parents=[common_parser()]``, adds its script-specific flags, and
    calls ``parse_args()`` — getting strict typo-rejection and a ``-h``
    listing every flag, while the common flags are defined once, here.
    Pass the resulting namespace to ``get_env_config(cli_args=...)``.
    """
    parser = argparse.ArgumentParser(add_help=False)

    # Add arguments for each configuration key
    # String arguments
    for key in [
        'couchdb_url', 'couchdb_host', 'couchdb_username', 'couchdb_password', 'couchdb_database',
        'ingest_url', 'ingest_database', 'ingest_username', 'ingest_password', 'ingest_db_name',
        'taxon_url', 'taxon_database', 'taxon_username', 'taxon_password', 'treatments_db_name',
        'golden_db_name', 'golden_ann_db_name',
        'training_database', 'annotations_db_name',
        'redis_host', 'redis_url', 'redis_username', 'redis_password',
        'model_version', 'classifier_model_expire',
        'model_name', 'menus_key',
        'embedding_name',
        'gnfinder_url', 'gnparser_url',
        'ncbi_api_key',
        'bahir_package', 'spark_driver_memory', 'spark_executor_memory'
    ]:
        arg_name = '--' + key.replace('_', '-')
        parser.add_argument(arg_name, type=str, default=None, dest=key)

    # Integer arguments
    for key in [
        'redis_port', 'embedding_expire', 'prediction_batch_size',
        'num_workers', 'cores', 'verbosity', 'union_batch_size',
        'incremental_batch_size', 'merge_threshold',
    ]:
        arg_name = '--' + key.replace('_', '-')
        parser.add_argument(arg_name, type=int, default=None, dest=key)

    # Path arguments
    parser.add_argument('--annotated-path', type=str, default=None, dest='annotated_path')
    parser.add_argument('--brat-data-dir', type=str, default=None, dest='brat_data_dir')
    parser.add_argument('--share-dir', type=str, default=None, dest='share_dir',
                        help='Directory of shipped read-only data '
                             '(default: $SKOL_SHARE, the checkout data/, '
                             'or /opt/skol/share)')

    # Work-skipping and partial computation options
    parser.add_argument('--dry-run', action='store_true', default=None, dest='dry_run',
                        help='Preview what would be done without making changes')
    parser.add_argument('--skip-existing', action='store_true', default=None, dest='skip_existing',
                        help='Skip records/documents that already have output')
    parser.add_argument('--force', action='store_true', default=None, dest='force',
                        help='Process even if output already exists (overrides --skip-existing)')
    parser.add_argument('--incremental', action='store_true', default=None, dest='incremental',
                        help='Save each record as it completes (crash-resistant)')
    parser.add_argument('--taxonomy-filter', action='store_true',
                        default=None, dest='taxonomy_filter',
                        help='Only process documents with taxonomy abbreviations')
    parser.add_argument('--skip-golden', action='store_true', default=None, dest='skip_golden',
                        help='Skip documents marked as part of the golden dataset')
    parser.add_argument('--limit', type=int, default=None, dest='limit',
                        help='Process at most N records')
    parser.add_argument('--doc-id', '--doc-ids', type=str, default=None, dest='doc_ids',
                        help='Process only specific document ID(s), comma-separated')

    # Experiment flag (resolves databases and Redis keys from experiment record)
    parser.add_argument('--experiment', type=str, default=None, dest='experiment_name',
                        help='Experiment name - resolves databases and '
                             'Redis keys from skol_experiments')

    return parser


def get_env_config(
    cli_args: Optional[argparse.Namespace] = None,
) -> Dict[str, Any]:
    """
    Get complete environment configuration from command-line args,
    environment variables, or defaults.

    Command-line arguments take priority over experiment values, which take
    priority over environment variables, which take priority over defaults.
    Arguments follow the pattern: --config-key for config['config_key']
    (underscores in keys become dashes in argument names)

    Returns:
        Dictionary of configuration values for all SKOL components
    """
    # First, get base configuration from environment variables, .skol_env file, or defaults
    base_config = {
        # CouchDB connection settings
        'couchdb_url': _get_env('COUCHDB_URL', 'http://localhost:5984'),
        'couchdb_host': _get_env('COUCHDB_HOST', '127.0.0.1:5984'),
        'couchdb_username': _get_env('COUCHDB_USER', 'admin'),
        # Sample password published by Dr. Michael Fudge.
        'couchdb_password': _get_env('COUCHDB_PASSWORD', 'SU2orange!'),
        'couchdb_database': _get_env('COUCHDB_DATABASE', 'skol_dev'),

        # Ingest database settings (for extract_treatments_to_couchdb.py)
        'ingest_url': _get_env('INGEST_URL', _get_env('COUCHDB_URL', 'http://localhost:5984')),
        'ingest_database': _get_env('INGEST_DATABASE', ''),
        'ingest_username': _get_env('INGEST_USERNAME', _get_env('COUCHDB_USER', '')),
        'ingest_password': _get_env('INGEST_PASSWORD', _get_env('COUCHDB_PASSWORD', '')),
        'ingest_db_name': _get_env('INGEST_DB_NAME', 'skol_dev'),

        # Taxon database settings (for extract_treatments_to_couchdb.py)
        'taxon_url': _get_env('TAXON_URL', ''),
        'taxon_database': _get_env('TAXON_DATABASE', ''),
        'taxon_username': _get_env('TAXON_USERNAME', ''),
        'taxon_password': _get_env('TAXON_PASSWORD', ''),
        # treatments_db_name: TREATMENTS_DB_NAME, with TAXON_DB_NAME
        # accepted as a deprecated fallback so existing .skol_env files
        # keep working until Step 2 lapses.  Default flipped to the
        # post-Step-3 DB name; rollback = set TREATMENTS_DB_NAME=skol_taxa_dev.
        'treatments_db_name': _get_env(
            'TREATMENTS_DB_NAME',
            _get_env('TAXON_DB_NAME', 'skol_treatments_dev'),
        ),

        # JSON translation settings (for treatments_to_json.py)
        'source_db': _get_env('SOURCE_DB', 'skol_treatments_dev'),
        'dest_db': _get_env('DEST_DB', 'skol_treatments_full_dev'),
        'checkpoint_path': _get_env('CHECKPOINT_PATH', ''),

        # Training database settings
        'training_database': _get_env('TRAINING_DATABASE', 'skol_training'),

        # Annotations output database (empty = write to ingest DB)
        'annotations_db_name': _get_env('ANNOTATIONS_DB_NAME', ''),

        # Decision 2026-06-09: per-experiment eval predictions live
        # in a sibling DB with the ``_eval`` suffix.  Empty default
        # = no opinion; build_variables will synthesise
        # ``{annotations_db_name}_eval`` from the production value.
        'eval_annotations_db_name': _get_env(
            'EVAL_ANNOTATIONS_DB_NAME', '',
        ),

        # Post-2026-06-10 canonical role names for the two treatment
        # tiers.  Empty defaults = no opinion; the legacy
        # treatments_db_name / dest_db keys (above) still flow from
        # the same experiment-doc fields for script consumers.
        'treatments_prose_db_name': _get_env(
            'TREATMENTS_PROSE_DB_NAME', '',
        ),
        'treatments_structured_db_name': _get_env(
            'TREATMENTS_STRUCTURED_DB_NAME', '',
        ),
        # No default: verdicts belong to an experiment.
        'treatment_quality_db_name': _get_env(
            'TREATMENT_QUALITY_DB_NAME', '',
        ),

        # Golden evaluation set wiring.  Defaults are v1 names so any
        # script run without an --experiment / experiment-doc context
        # keeps evaluating against the v1 hand standard.
        'golden_db_name': _get_env('GOLDEN_DB_NAME', 'skol_golden'),
        'golden_ann_db_name': _get_env(
            'GOLDEN_ANN_DB_NAME', 'skol_golden_ann_hand'
        ),

        # Redis settings
        'redis_host': _get_env('REDIS_HOST', 'localhost'),
        'redis_port': int(_get_env('REDIS_PORT', '6380')),
        'redis_username': _get_env('REDIS_USERNAME', 'admin'),
        'redis_password': _get_env('REDIS_PASSWORD', ''),
        'redis_tls': _get_env('REDIS_TLS', '').lower() in ('1', 'true', 'yes'),
        # When True, create_redis_client returns a RedisCluster instance
        # instead of Redis.  Default False — only tsqali and (eventually)
        # prod set REDIS_CLUSTER_MODE=yes in /home/skol/.skol_env.  See
        # docs/skol-redis-migration.md (TODO) for the migration plan.
        'redis_cluster_mode': _get_env('REDIS_CLUSTER_MODE', '').lower() in ('1', 'true', 'yes'),
        'redis_url': _get_env('REDIS_URL', ''),  # Built dynamically if not set

        # Pipeline family — required on every experiment doc; the
        # empty default is the sentinel manage_experiment rejects
        # with a migration hint.  See bin/pipelines/__init__.py for
        # the registry of known names.
        'pipeline': '',

        # Model settings
        'model_version': _get_env('MODEL_VERSION', 'v2.0'),
        'classifier_model_key': '',  # Populated by experiment resolution
        # v4 two-CRF Redis-key bundle.  Populated by experiment resolution
        # (redis_keys.classifier_model_pass1 / _pass2) or left empty so
        # predict_v4.resolve_redis_keys falls back to its defaults.
        'classifier_model_key_pass1': '',
        'classifier_model_key_pass2': '',
        # Post-Step-7 single-CRF cutover key.  When non-empty (i.e. set
        # on the experiment doc), predict_v4 defaults to single-CRF
        # mode against this key.  Empty means "no opinion — fall
        # through to two-pass defaults".
        'classifier_model_key_single': '',
        'classifier_model_expire': _get_env('MODEL_EXPIRE', ''),

        # Merge-suspect cutoff.  The hardcoded tier is the constant
        # treatments_to_structured.merge_metric defines, so the number
        # lives in exactly one place.
        'merge_threshold': int(
            _get_env('MERGE_THRESHOLD', str(_DEFAULT_MERGE_THRESHOLD))
        ),

        # Local gnservices (gnfinder + gnparser) — see v4 plan §1.A.
        # Defaults to the skol-gnservices.deb's localhost ports so v4
        # callers avoid the ~10× slower public globalnames.org API.
        'gnfinder_url': _get_env(
            'GNFINDER_URL', 'http://localhost:9080/api/v1/find',
        ),
        'gnparser_url': _get_env(
            'GNPARSER_URL', 'http://localhost:9081/api/v1',
        ),

        # Embedding settings
        'embedding_name': _get_env('EMBEDDING_NAME', 'skol:embedding:v1.1'),
        # default: no expiry
        'embedding_expire': _parse_embedding_expire(
            _get_env('EMBEDDING_EXPIRE', '')),

        # Prediction settings
        'couchdb_pattern': _get_env('COUCHDB_PATTERN', '*.txt'),
        'pattern': _get_env('PATTERN', '*.ann'),  # Matches both .txt.ann and .pdf.ann
        'prediction_batch_size': int(_get_env('PREDICTION_BATCH_SIZE', '24')),
        'num_workers': int(_get_env('NUM_WORKERS', '8')),
        'union_batch_size': int(_get_env('UNION_BATCH_SIZE', '1000')),
        'incremental_batch_size': int(_get_env('INCREMENTAL_BATCH_SIZE', '50')),

        # Taxonomy abbreviations for pre-filtering documents
        'taxonomy_abbrevs': _get_env(
            'TAXONOMY_ABBREVS',
            'comb.,fam.,gen.,nom.,ined.,var.,subg.,subsp.,sp.,f.,syn.,'
            'nov.,spec.,ssp.,spp.,sensu,s.l.,s.s.,s.str.,cf.,aff.,incertae,sed.'
        ).split(','),

        # Data paths
        'annotated_path': Path(_get_env(
            'ANNOTATED_PATH',
            str(Path.cwd().parent / "data" / "annotated"))),
        'brat_data_dir': Path(_get_env(
            'BRAT_DATA_DIR',
            '/data/piggy/src/github.com/piggyatbaqaqi/brat/data/skol')),
        # Shipped read-only data (skol_share.py): SKOL_SHARE from the
        # environment or ~/.skol_env, else the checkout's data/, else
        # /opt/skol/share.
        'share_dir': _share_dir(_get_env('SKOL_SHARE') or None),

        # Spark settings.  Defaults sized for a 24-core / 96 GB-RAM box
        # — the local-mode JVM saturates ~16 cores before shuffle
        # overhead dominates, and driver/executor memory share the
        # heap in local mode.  Override per-host with SPARK_CORES /
        # SPARK_DRIVER_MEMORY / SPARK_EXECUTOR_MEMORY env vars on
        # smaller machines.
        'cores': int(_get_env('SPARK_CORES', '16')),
        'bahir_package': _get_env(
            'BAHIR_PACKAGE',
            'org.apache.bahir:spark-sql-cloudant_2.12:2.4.0'),
        'spark_driver_memory': _get_env('SPARK_DRIVER_MEMORY', '32g'),
        'spark_executor_memory': _get_env('SPARK_EXECUTOR_MEMORY', '16g'),

        # NCBI E-utilities API key (optional, increases rate limit from 3 to 10 rps)
        'ncbi_api_key': _get_env('NCBI_API_KEY', '') or None,
        # No CLI flag: a key on a command line is visible in ps.
        'bhl_api_key': _get_env('BHL_API_KEY', '') or None,
        # Local, unserved copies of web files (ingestors/web_mirror.py).
        'www_dir': _get_env('SKOL_WWW_DIR', '/data/skol/www'),

        # Experiment framework
        'experiment_name': _get_env('EXPERIMENT_NAME', ''),
        'experiments_database': _get_env('EXPERIMENTS_DATABASE', 'skol_experiments'),

        # General settings
        'verbosity': int(_get_env('VERBOSITY', '1')),

        # Work-skipping and partial computation options
        'dry_run': _get_env('DRY_RUN', '').lower() in ('1', 'true', 'yes'),
        'skip_existing': _get_env('SKIP_EXISTING', '').lower() in ('1', 'true', 'yes'),
        'force': _get_env('FORCE', '').lower() in ('1', 'true', 'yes'),
        'incremental': _get_env('INCREMENTAL', '').lower() in ('1', 'true', 'yes'),
        'taxonomy_filter': _get_env('TAXONOMY_FILTER', '').lower() in ('1', 'true', 'yes'),
        'skip_golden': _get_env('SKIP_GOLDEN', '').lower() in ('1', 'true', 'yes'),
        'limit': _parse_optional_int(_get_env('LIMIT', '')),
        'doc_ids': _parse_doc_ids(_get_env('DOC_IDS', '')),
    }

    # Parse the common CLI flags via the shared parent parser.  A script
    # using the parents=[common_parser()] pattern passes its already-
    # parsed namespace as cli_args, in which case we don't touch sys.argv.
    parser = common_parser()
    if cli_args is None:
        # pragma: argparse-passthrough -- standalone fallback for callers
        # that don't pass a parsed namespace; the caller's own parser does
        # the strict parse, so here we only skim the common flags.
        args, _ = parser.parse_known_args()
    else:
        args = cli_args

    # Override base config with command-line arguments (if provided)
    # Track which keys were explicitly set via CLI so experiment values don't override them
    cli_explicit_keys: Set[str] = set()
    # Only the common parser's own keys — a parent-pattern namespace also
    # carries the script's flags, which must not leak into the config.
    for key in (action.dest for action in parser._actions):
        value = getattr(args, key, None)
        if value is not None:
            cli_explicit_keys.add(key)
            if key in ('annotated_path', 'brat_data_dir', 'share_dir'):
                base_config[key] = Path(value)
            elif key == 'doc_ids':
                # Parse comma-separated doc IDs from command line
                base_config[key] = _parse_doc_ids(value)
            else:
                base_config[key] = value

    # Experiment resolution: load experiment doc and apply values for
    # any config keys that were not explicitly set via CLI
    experiment_name = base_config.get('experiment_name', '')
    if experiment_name:
        experiment_doc = _load_experiment(
            base_config, str(experiment_name))
        _apply_experiment(base_config, experiment_doc, cli_explicit_keys)

    return base_config


def get_couchdb_config() -> Dict[str, Any]:
    """
    Get CouchDB-specific configuration.

    Returns:
        Dictionary with CouchDB connection settings
    """
    config = get_env_config()
    return {
        'url': config['couchdb_url'],
        'host': config['couchdb_host'],
        'username': config['couchdb_username'],
        'password': config['couchdb_password'],
        'database': config['couchdb_database'],
    }


def get_redis_config() -> Dict[str, Any]:
    """
    Get Redis-specific configuration.

    Returns:
        Dictionary with Redis connection settings including TLS and auth
    """
    config = get_env_config()
    return {
        'host': config['redis_host'],
        'port': config['redis_port'],
        'username': config['redis_username'],
        'password': config['redis_password'],
        'tls': config['redis_tls'],
        'cluster_mode': config['redis_cluster_mode'],
        'url': config['redis_url'] or build_redis_url(),
    }


def get_spark_config() -> Dict[str, Any]:
    """
    Get Spark-specific configuration.

    Returns:
        Dictionary with Spark settings
    """
    config = get_env_config()
    return {
        'cores': config['cores'],
        'bahir_package': config['bahir_package'],
        'driver_memory': config['spark_driver_memory'],
        'executor_memory': config['spark_executor_memory'],
    }


def build_couchdb_url(host: Optional[str] = None,
                      username: Optional[str] = None,
                      password: Optional[str] = None) -> str:
    """
    Build a CouchDB URL from components.

    Args:
        host: CouchDB host (default: from environment)
        username: Username (default: from environment)
        password: Password (default: from environment)

    Returns:
        CouchDB URL string
    """
    config = get_env_config()
    host = host or config['couchdb_host']

    # If host already includes protocol, return as-is
    if host.startswith('http://') or host.startswith('https://'):
        return host

    return f"http://{host}"


def build_redis_url(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    tls: Optional[bool] = None
) -> str:
    """
    Build a Redis URL from components.

    Args:
        host: Redis host (default: from environment)
        port: Redis port (default: from environment)
        username: Redis username (default: from environment)
        password: Redis password (default: from environment)
        tls: Use TLS (rediss://) (default: from environment)

    Returns:
        Redis URL string (redis:// or rediss:// for TLS)
    """
    config = get_env_config()
    host = host or config['redis_host']
    port = port or config['redis_port']
    username = username if username is not None else config['redis_username']
    password = password if password is not None else config['redis_password']
    use_tls = tls if tls is not None else config['redis_tls']

    # Use rediss:// for TLS connections
    scheme = 'rediss' if use_tls else 'redis'

    # Build URL with optional authentication
    if username and password:
        return f"{scheme}://{username}:{password}@{host}:{port}"
    elif password:
        return f"{scheme}://:{password}@{host}:{port}"
    else:
        return f"{scheme}://{host}:{port}"


def create_redis_client(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    tls: Optional[bool] = None,
    db: int = 0,
    decode_responses: bool = False,
    cluster_mode: Optional[bool] = None,
):
    """
    Create a Redis client with proper TLS and authentication configuration.

    This is the recommended way to create Redis connections in SKOL.
    It handles TLS certificates and authentication automatically based on
    environment configuration, and dispatches to redis.cluster.RedisCluster
    when cluster mode is on.

    Args:
        host: Redis host (default: from REDIS_HOST env var)
        port: Redis port (default: from REDIS_PORT env var)
        username: Redis username (default: from REDIS_USERNAME env var)
        password: Redis password (default: from REDIS_PASSWORD env var)
        tls: Use TLS (default: from REDIS_TLS env var)
        db: Redis database number (default: 0).  Ignored when cluster_mode
            is True — Redis Cluster only supports database 0.
        decode_responses: Whether to decode responses as strings (default: False)
        cluster_mode: When True, return a redis.cluster.RedisCluster instance
            (which discovers the full cluster topology from the given host
            via CLUSTER NODES) instead of a redis.Redis (single-node).
            Default: from REDIS_CLUSTER_MODE env var.

    Returns:
        redis.Redis or redis.cluster.RedisCluster: Configured client.

    Example:
        >>> from env_config import create_redis_client
        >>> r = create_redis_client()
        >>> r.set('key', 'value')
        >>> r.get('key')
    """
    import redis

    config = get_env_config()
    host = host or config['redis_host']
    port = port or config['redis_port']
    username = username if username is not None else config['redis_username']
    password = password if password is not None else config['redis_password']
    use_tls = tls if tls is not None else config['redis_tls']
    use_cluster = cluster_mode if cluster_mode is not None else config['redis_cluster_mode']

    # Build connection kwargs (shared between Redis and RedisCluster).
    kwargs: Dict[str, Any] = {
        'host': host,
        'port': port,
        'decode_responses': decode_responses,
    }

    # Add authentication if configured
    if username:
        kwargs['username'] = username
    if password:
        kwargs['password'] = password

    # Configure TLS if enabled
    if use_tls:
        kwargs['ssl'] = True
        kwargs['ssl_ca_certs'] = '/etc/ssl/certs/ca-certificates.crt'
        # Don't verify hostname (cert is for synoptickeyof.life but we connect to localhost)
        kwargs['ssl_check_hostname'] = False

    if use_cluster:
        # Redis Cluster has no multi-db concept (everything is on db 0), so
        # we don't pass `db` through.  If the caller asked for a non-zero
        # db while in cluster mode it's almost certainly a config mistake;
        # ignoring silently is cheaper than erroring at construction.
        from redis.cluster import RedisCluster
        return RedisCluster(**kwargs)

    kwargs['db'] = db
    return redis.Redis(**kwargs)
