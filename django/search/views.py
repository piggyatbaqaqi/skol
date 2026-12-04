"""
REST API views for SKOL semantic search.
"""
import logging
import math
import os
import json
import re
import traceback
import zipfile
from urllib.parse import quote

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser
from django.conf import settings
from django.http import HttpResponse
from django.utils.decorators import method_decorator
from django.views.decorators.clickjacking import xframe_options_sameorigin
import redis
import requests
from requests.auth import HTTPBasicAuth

from .deep_links import resolve_anchors
from .export_service import export_user_data
from .utils import get_redis_client
from rest_framework.permissions import IsAuthenticated, AllowAny
from django.shortcuts import get_object_or_404
from django.db import models
from .models import (
    Collection, SearchHistory, ExternalIdentifier,
    IdentifierType, MeasurementSet, MeasurementUnit, UsageEvent,
)
from .serializers import (
    CollectionListSerializer,
    CollectionDetailSerializer,
    CollectionCreateSerializer,
    CollectionUpdateSerializer,
    SearchHistorySerializer,
    NomenclatureChangeSerializer,
    ExternalIdentifierSerializer,
    ExternalIdentifierCreateSerializer,
    IdentifierTypeSerializer,
    MeasurementSetSerializer,
)

logger = logging.getLogger(__name__)

# Note: dr_drafts_mycosearch and skol packages are installed via pip
# No sys.path manipulation needed in production

# Note: Experiment is imported lazily inside SearchView.post() to avoid
# loading heavy ML dependencies (TensorFlow, transformers, etc.) at Django startup


def get_experiment_config(experiment_name):
    """Load experiment config from skol_experiments CouchDB database.

    Returns a dict with databases and redis_keys, or None if not found.
    """
    try:
        db_name = getattr(
            settings, 'EXPERIMENTS_DATABASE', 'skol_experiments'
        )
        auth = HTTPBasicAuth(
            settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD
        )
        url = f"{settings.COUCHDB_URL}/{db_name}/{experiment_name}"
        resp = requests.get(url, auth=auth, timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.warning("Failed to load experiment '%s': %s",
                       experiment_name, e)
    return None


def get_user_experiment(request):
    """Get experiment config for the authenticated user.

    Returns (experiment_name, experiment_doc) tuple.
    Falls back to 'production' if user has no preference or experiment
    is not found.
    """
    experiment_name = 'production'
    if request.user.is_authenticated:
        try:
            from .models import UserSettings
            user_settings = UserSettings.objects.filter(
                user=request.user
            ).first()
            if user_settings and user_settings.default_experiment:
                experiment_name = user_settings.default_experiment
        except Exception:
            pass

    doc = get_experiment_config(experiment_name)
    if doc is None and experiment_name != 'production':
        doc = get_experiment_config('production')
        experiment_name = 'production'
    return experiment_name, doc


# Canonical post-2026-06-10 DB field names.  Experiment docs on disk
# are migrated to these via fixes/migrate_treatments_to_prose.py;
# legacy ``treatments`` / ``treatments_full`` / ``taxa`` / ``taxa_full``
# fields are no longer consulted.  If you find yourself adding a
# fallback to an older name, run the migration on that environment
# instead.
def resolve_treatments_structured_db(exp, default):
    """Return ``exp.databases.treatments_structured`` or ``default``.
    ``exp`` may be None (no experiment context)."""
    if not exp:
        return default
    return (exp.get('databases', {}) or {}).get(
        'treatments_structured', default,
    )


def resolve_treatments_prose_db(exp, default):
    """Return ``exp.databases.treatments_prose`` or ``default``.
    ``exp`` may be None (no experiment context)."""
    if not exp:
        return default
    return (exp.get('databases', {}) or {}).get(
        'treatments_prose', default,
    )


class ExperimentListView(APIView):
    """
    API endpoint to list available experiments.

    GET /api/experiments/
        Default: returns only experiments with ``approved == True`` —
        the curated set the operator endorses for general use.
    GET /api/experiments/?include_unapproved=true
        Returns all experiments regardless of approval status.  Used
        when the operator toggles "Enable all experiments" in the UI.

    Per result, the response includes an ``approved`` boolean so the
    frontend can render a badge for the unfiltered view.

    The user's current experiment (``get_user_experiment``) is always
    listed, approved or not, and named in ``current``: choosing an
    unapproved experiment reloads the page with the approved-only
    listing, and the selector must still be able to show the choice.
    """

    def get(self, request):
        try:
            db_name = getattr(
                settings, 'EXPERIMENTS_DATABASE', 'skol_experiments'
            )
            auth = HTTPBasicAuth(
                settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD
            )
            url = (
                f"{settings.COUCHDB_URL}/{db_name}"
                f"/_all_docs?include_docs=true"
            )
            resp = requests.get(url, auth=auth, timeout=15)
            if resp.status_code == 404:
                return Response({
                    'experiments': [],
                    'count': 0,
                })
            resp.raise_for_status()
            data = resp.json()

            # Default: hide unapproved.  Query string opt-in shows all.
            include_unapproved = request.GET.get(
                'include_unapproved', ''
            ).lower() in ('1', 'true', 'yes')
            current, _ = get_user_experiment(request)

            experiments = []
            for row in data.get('rows', []):
                doc = row.get('doc', {})
                if doc.get('_id', '').startswith('_design/'):
                    continue
                approved = doc.get('approved') is True
                if (not approved and not include_unapproved
                        and doc.get('_id') != current):
                    continue
                experiments.append({
                    'name': doc.get('_id'),
                    'notes': doc.get('notes', ''),
                    'status': doc.get('status', ''),
                    'approved': approved,
                    'embedding': doc.get(
                        'redis_keys', {}
                    ).get('embedding', ''),
                    'treatments_db': resolve_treatments_prose_db(doc, ''),
                })

            return Response({
                'experiments': experiments,
                'count': len(experiments),
                'include_unapproved': include_unapproved,
                'current': current,
            })
        except Exception as e:
            logger.error("Failed to list experiments: %s", e)
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class EmbeddingListView(APIView):
    """
    API endpoint to list available embeddings from Redis.

    GET /api/embeddings/
    Returns: List of embedding names matching pattern 'skol:embedding:*'
    """

    def get(self, request):
        logger.info("EmbeddingListView.get() called")
        try:
            # Connect to Redis
            r = get_redis_client(decode_responses=True)

            # scan_iter, not keys('skol:embedding:*'): RedisCluster has no
            # KEYS command — it can't operate across shards in one call.
            # scan_iter works on both single-node and cluster (the cluster
            # client transparently fans out to every shard and concatenates).
            # count=100000 cuts the round-trip count by ~10000x vs the
            # default 10.  On a 14.5M-key DB this brings the populate
            # latency from ~2.5 min (default) to ~100ms on LAN / ~15s on
            # WAN.  Per-SCAN call blocks Redis for ~ms — acceptable for an
            # occasional UI-population query.  Above ~1M COUNT the
            # per-call blocking starts to matter for concurrent traffic.
            # Long-term fix is a maintained index key (SADD on write, SREM
            # on delete, SMEMBERS to list) instead of full-keyspace scan.
            keys = sorted(r.scan_iter(match='skol:embedding:*', count=100000))
            logger.info(f"Found {len(keys)} embeddings: {keys}")

            return Response({
                'embeddings': keys,
                'count': len(keys)
            })

        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class BuildEmbeddingView(APIView):
    """
    API endpoint to trigger building embedding model if it doesn't exist.

    GET /api/embeddings/build/
    Check if the configured embedding exists.

    POST /api/embeddings/build/
    Trigger building the embedding model if it doesn't already exist.

    Request body (optional):
        {
            "force": false,  // Set to true to rebuild even if exists
            "embedding_name": "skol:embedding:v1.1"  // Optional override
        }

    Returns:
        {
            "status": "exists" | "building" | "complete" | "error",
            "embedding_name": "skol:embedding:v1.1",
            "message": "...",
            "embedding_count": 1234  // Number of embeddings (if exists/complete)
        }
    """

    def get(self, request):
        """Check if embedding exists."""
        try:
            # Get embedding name from query param or use default
            embedding_name = request.GET.get(
                'embedding_name',
                getattr(settings, 'EMBEDDING_NAME', 'skol:embedding:v1.1')
            )

            r = get_redis_client(decode_responses=False)

            exists = r.exists(embedding_name)

            if exists:
                # Get embedding count by loading and checking size
                import pickle
                data = r.get(embedding_name)
                if data:
                    df = pickle.loads(data)
                    count = len(df)
                else:
                    count = 0

                return Response({
                    'status': 'exists',
                    'embedding_name': embedding_name,
                    'message': f'Embedding exists with {count} entries',
                    'embedding_count': count
                })
            else:
                return Response({
                    'status': 'not_found',
                    'embedding_name': embedding_name,
                    'message': 'Embedding does not exist. POST to this endpoint to build it.'
                })

        except Exception as e:
            logger.error(f"Error checking embedding status: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    def post(self, request):
        """Trigger embedding build if not exists."""
        logger.info("BuildEmbeddingView.post() called")
        try:
            # Check if user is admin (staff or superuser)
            is_admin = (
                request.user.is_authenticated and
                (request.user.is_staff or request.user.is_superuser)
            )

            # Get parameters - force and embedding_name only allowed for admins
            default_embedding = getattr(settings, 'EMBEDDING_NAME', 'skol:embedding:v1.1')

            if is_admin:
                force = request.data.get('force', False)
                embedding_name = request.data.get('embedding_name', default_embedding)
            else:
                # Non-admins can only trigger builds with defaults
                force = False
                embedding_name = default_embedding
                # Log if they tried to use restricted parameters
                if request.data.get('force') or request.data.get('embedding_name'):
                    logger.info(
                        f"Non-admin user attempted to use restricted parameters "
                        f"(force={request.data.get('force')}, "
                        f"embedding_name={request.data.get('embedding_name')})"
                    )

            r = get_redis_client(decode_responses=False)

            # Check if already exists
            exists = r.exists(embedding_name)

            if exists and not force:
                # Get embedding count
                import pickle
                data = r.get(embedding_name)
                count = len(pickle.loads(data)) if data else 0

                return Response({
                    'status': 'exists',
                    'embedding_name': embedding_name,
                    'message': f'Embedding already exists with {count} entries. '
                               f'Use force=true to rebuild.',
                    'embedding_count': count
                })

            # Trigger the embedding build as a background subprocess
            # Running in background avoids proxy timeout issues
            logger.info(f"Starting embedding build: {embedding_name} (force={force})")

            # Atomically acquire the build lock (SETNX) to prevent races
            lock_key = 'skol:build:embedding:lock'
            lock_ttl = 7260  # 121 minutes, matches embed_treatments.py LOCK_TTL

            lock_acquired = r.set(
                lock_key, 'building', nx=True, ex=lock_ttl
            )
            if not lock_acquired:
                logger.info("Embedding build already in progress (lock exists)")
                return Response({
                    'status': 'building',
                    'embedding_name': embedding_name,
                    'message': 'Build in progress. Poll GET to check status.'
                }, status=status.HTTP_409_CONFLICT)

            # Start the subprocess - we already hold the lock
            try:
                import subprocess
                import os
                from pathlib import Path

                bin_path = Path(settings.SKOL_BIN_PATH)
                # Use the with_skol symlink which activates conda environment
                embed_script = bin_path / 'embed_treatments'

                if not embed_script.exists():
                    # Fall back to .py if symlink doesn't exist
                    embed_script = bin_path / 'embed_treatments.py'
                    if not embed_script.exists():
                        return Response({
                            'status': 'error',
                            'embedding_name': embedding_name,
                            'message': f'embed_treatments not found at {bin_path}'
                        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

                # Build command — skip-lock because we already hold it
                cmd = [str(embed_script), '--verbosity=2', '--skip-lock']
                if force:
                    cmd.append('--force')

                # Set environment variables to pass configuration
                env = os.environ.copy()
                env['COUCHDB_HOST'] = f"{settings.COUCHDB_HOST}:{settings.COUCHDB_PORT}"
                env['COUCHDB_USER'] = settings.COUCHDB_USERNAME
                env['COUCHDB_PASSWORD'] = settings.COUCHDB_PASSWORD
                env['REDIS_HOST'] = settings.REDIS_HOST
                env['REDIS_PORT'] = str(settings.REDIS_PORT)
                env['EMBEDDING_NAME'] = embedding_name
                env['TREATMENTS_DB_NAME'] = getattr(
                    settings, 'TREATMENTS_DB_NAME', 'skol_taxa_dev'
                )

                # Log file for output
                log_file = '/var/log/skol/embed-taxa-api.log'

                logger.info(f"Running command: {' '.join(cmd)}")
                logger.info(f"Output will be logged to: {log_file}")

                # Run in background with output to log file
                # The lock will expire after TTL if process hangs
                with open(log_file, 'a') as log_f:
                    log_f.write(f"\n{'='*70}\n")
                    log_f.write(f"API-triggered build at "
                                f"{__import__('datetime').datetime.now()}\n")
                    log_f.write(f"Command: {' '.join(cmd)}\n")
                    log_f.write(f"{'='*70}\n")
                    log_f.flush()

                    # Start process in background (don't wait)
                    process = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,  # Detach from parent
                    )

                logger.info(f"Started embed_treatments process with PID {process.pid}")

                # Return immediately - don't wait for completion
                # Lock will auto-expire via TTL when build finishes or times out
                return Response({
                    'status': 'building',
                    'embedding_name': embedding_name,
                    'message': f'Build started (PID {process.pid}). Poll GET to check.',
                    'log_file': log_file,
                }, status=status.HTTP_202_ACCEPTED)

            except Exception as e:
                logger.error(f"Failed to start embed_treatments: {e}")
                return Response({
                    'status': 'error',
                    'embedding_name': embedding_name,
                    'message': f'Failed to start embed_treatments: {str(e)}'
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        except Exception as e:
            logger.error(f"Error building embedding: {e}")
            tb = traceback.format_exc()
            logger.error(tb)
            return Response({
                'status': 'error',
                'embedding_name': embedding_name if 'embedding_name' in locals() else 'unknown',
                'message': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


def experiment_menus_key(request):
    """(experiment name, its ``redis_keys.menus``) for the user.

    ``redis_keys.menus`` names the Redis key holding the vocabulary
    tree; the experiment record is its only source (see
    docs/plans/experiment-record-canonical.md).  The key is None when
    the record has none -- there is no shared fallback pointer.
    """
    name, exp = get_user_experiment(request)
    key = ((exp or {}).get('redis_keys') or {}).get('menus') or None
    return name, key


VOCAB_COUNTS_SUFFIX = ':counts'


def vocab_counts_key(menus_key):
    """The path -> count hash stored beside the tree at ``menus_key``
    (``counts_key`` in bin/build_vocab_tree.py): ``{<menus key>}:counts``,
    hash-tagged into the tree key's Redis Cluster slot."""
    return '{' + menus_key + '}' + VOCAB_COUNTS_SUFFIX


VOCAB_ALSO_SUFFIX = ':also'


def vocab_also_key(menus_key):
    """The path -> synonyms hash beside the tree (``also_key`` in
    bin/build_vocab_tree.py): ``{<menus key>}:also``.  Fields are
    JSON-encoded display paths; values JSON lists of the synonyms renamed
    into each (P2a, docs/plans/vocab-tree-narrowing.md).  Absent when no
    synonym was applied."""
    return '{' + menus_key + '}' + VOCAB_ALSO_SUFFIX


def _tree_child(node, part):
    """The key of ``node`` that path part ``part`` names: an exact match,
    else the first that matches ignoring case, else None.  Trees built
    from json_canonical keep case (``Pileus``)."""
    if not isinstance(node, dict):
        return None
    if part in node:
        return part
    lowered = part.lower()
    return next((k for k in node if k.lower() == lowered), None)


def vocab_min_support(request):
    """The user's vocabulary-menu minimum support: their
    ``UserSettings.vocab_min_support``, else the build floor."""
    from .models import UserSettings, VOCAB_MIN_SUPPORT_FLOOR

    if not request.user.is_authenticated:
        return VOCAB_MIN_SUPPORT_FLOOR
    value = (UserSettings.objects.filter(user=request.user)
             .values_list('vocab_min_support', flat=True).first())
    return max(VOCAB_MIN_SUPPORT_FLOOR, value or VOCAB_MIN_SUPPORT_FLOOR)


# Held by bin/build_vocab_tree while a build runs.
VOCAB_BUILD_LOCK = 'skol:build:vocab_tree:lock'


def vocab_tree_built(r, tree_key):
    """A tree counts as built only with its counts hash beside it."""
    return bool(tree_key and r.exists(tree_key)
                and r.exists(vocab_counts_key(tree_key)))


def _no_menus_key_response(experiment_name):
    return Response(
        {'error': f"Experiment '{experiment_name}' has no "
                  f"redis_keys.menus"},
        status=status.HTTP_404_NOT_FOUND,
    )


class BuildVocabTreeView(APIView):
    """
    API endpoint to trigger building vocabulary tree if it doesn't exist.

    GET /api/vocab-tree/build/
    Check if the vocabulary tree exists.

    POST /api/vocab-tree/build/
    Trigger building the vocabulary tree if it doesn't already exist.

    Request body (optional):
        {
            "force": false,  // Set to true to rebuild even if exists
            "db_name": "skol_treatments_full_dev"  // Optional database override
        }

    Returns:
        {
            "status": "exists" | "complete" | "error",
            "redis_key": "skol:ui:menus_2026_01_29_...",
            "message": "...",
            "stats": {...}  // Tree statistics (if exists/complete)
        }
    """

    def get(self, request):
        """Check if vocabulary tree exists."""
        try:
            r = get_redis_client(decode_responses=True)

            # The tree lives at the experiment's menus key.
            _, tree_key = experiment_menus_key(request)

            # A tree without its counts hash is not built: the widget
            # POSTs here when children/ fails, and that must rebuild it.
            if vocab_tree_built(r, tree_key):
                # Get stats from the tree
                import json
                tree_json = r.get(tree_key)
                if tree_json:
                    data = json.loads(tree_json)
                    stats = data.get('stats', {})
                    version = data.get('version', 'unknown')

                    return Response({
                        'status': 'exists',
                        'redis_key': tree_key,
                        'version': version,
                        'message': (f'Vocabulary tree exists with '
                                    f'{stats.get("total_nodes", 0)} nodes'),
                        'stats': stats
                    })

            # A build in progress holds the lock; the widget tells a
            # running build from one that ended without a tree by this.
            if r.exists(VOCAB_BUILD_LOCK):
                return Response({
                    'status': 'building',
                    'message': 'A vocabulary tree build is in progress.'
                })

            return Response({
                'status': 'not_found',
                'message': 'Vocabulary tree does not exist. POST to this endpoint to build it.'
            })

        except Exception as e:
            logger.error(f"Error checking vocab tree status: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    def post(self, request):
        """Trigger vocabulary tree build if not exists."""
        try:
            # Check if user is admin (staff or superuser)
            is_admin = (
                request.user.is_authenticated and
                (request.user.is_staff or request.user.is_superuser)
            )

            # Get parameters - force and db_name only allowed for admins.
            # Resolve the structured-treatments DB via the per-experiment
            # fallback chain (treatments_structured → treatments_full →
            # taxa_full) so a doc anywhere on the partial-migration
            # timeline still picks the right DB.
            # The build reads the experiment's structured treatments
            # and writes its redis_keys.menus; an admin may name a
            # different source database.
            experiment_name, tree_key = experiment_menus_key(request)

            if is_admin:
                force = request.data.get('force', False)
                db_name = request.data.get('db_name')
            else:
                # Non-admins can only trigger builds with defaults
                force = False
                db_name = None
                # Log if they tried to use restricted parameters
                if request.data.get('force') or request.data.get('db_name'):
                    logger.info(
                        f"Non-admin user attempted to use restricted parameters "
                        f"(force={request.data.get('force')}, "
                        f"db_name={request.data.get('db_name')})"
                    )

            r = get_redis_client(decode_responses=True)

            # Check if already exists (a tree without counts does not)
            exists = vocab_tree_built(r, tree_key)

            if exists and not force:
                import json
                tree_json = r.get(tree_key)
                if tree_json:
                    data = json.loads(tree_json)
                    stats = data.get('stats', {})

                    return Response({
                        'status': 'exists',
                        'redis_key': tree_key,
                        'message': f'Vocabulary tree already exists with '
                                   f'{stats.get("total_nodes", 0)} nodes. '
                                   f'Use force=true to rebuild.',
                        'stats': stats
                    })

            # Trigger the vocab tree build as a background subprocess
            logger.info(
                f"Starting vocab tree build for experiment "
                f"{experiment_name} (db={db_name or 'from record'}, "
                f"force={force})")

            # Check if a build is already in progress (lock managed by subprocess)
            lock_key = VOCAB_BUILD_LOCK

            if r.exists(lock_key):
                logger.info("Vocab tree build already in progress (lock exists)")
                return Response({
                    'status': 'building',
                    'message': 'Build in progress. Poll GET to check status.'
                }, status=status.HTTP_409_CONFLICT)

            # Start the subprocess - it will acquire its own lock
            try:
                import subprocess
                import os
                from pathlib import Path

                bin_path = Path(settings.SKOL_BIN_PATH)
                # Use the with_skol symlink which activates conda environment
                build_script = bin_path / 'build_vocab_tree'

                if not build_script.exists():
                    # Fall back to .py if symlink doesn't exist
                    build_script = bin_path / 'build_vocab_tree.py'
                    if not build_script.exists():
                        return Response({
                            'status': 'error',
                            'message': f'build_vocab_tree not found at {bin_path}'
                        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

                # Build command
                cmd = [str(build_script), '--experiment', experiment_name,
                       '--verbosity=2']
                if db_name:
                    cmd += ['--db', db_name]

                # Set environment variables
                env = os.environ.copy()
                env['COUCHDB_URL'] = settings.COUCHDB_URL
                env['COUCHDB_USER'] = settings.COUCHDB_USERNAME
                env['COUCHDB_PASSWORD'] = settings.COUCHDB_PASSWORD
                env['REDIS_HOST'] = settings.REDIS_HOST
                env['REDIS_PORT'] = str(settings.REDIS_PORT)

                # Log file for output
                log_file = '/var/log/skol/build-vocab-tree-api.log'

                logger.info(f"Running command: {' '.join(cmd)}")
                logger.info(f"Output will be logged to: {log_file}")

                # Run in background with output to log file
                with open(log_file, 'a') as log_f:
                    log_f.write(f"\n{'='*70}\n")
                    log_f.write(f"API-triggered build at "
                                f"{__import__('datetime').datetime.now()}\n")
                    log_f.write(f"Command: {' '.join(cmd)}\n")
                    log_f.write(f"{'='*70}\n")
                    log_f.flush()

                    process = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )

                logger.info(f"Started build_vocab_tree process with PID {process.pid}")

                # Return immediately - don't wait for completion
                # Lock will auto-expire via TTL when build finishes or times out
                return Response({
                    'status': 'building',
                    'message': f'Build started (PID {process.pid}). Poll GET to check.',
                    'log_file': log_file,
                }, status=status.HTTP_202_ACCEPTED)

            except Exception as e:
                logger.error(f"Failed to start build_vocab_tree: {e}")
                return Response({
                    'status': 'error',
                    'message': f'Failed to start build_vocab_tree: {str(e)}'
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        except Exception as e:
            logger.error(f"Error building vocab tree: {e}")
            tb = traceback.format_exc()
            logger.error(tb)
            return Response({
                'status': 'error',
                'message': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


def clean_float(value):
    """Convert a float value to JSON-safe format, replacing NaN/Inf with None."""
    if value is None:
        return None
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def clean_value(value):
    """
    Convert any value to JSON-safe format.

    Handles numpy types, NaN, Inf, and converts them to JSON-serializable types.
    """
    import numpy as np
    import pandas as pd

    # Handle None
    if value is None:
        return None

    # Handle pandas NA
    if pd.isna(value):
        return None

    # Handle numpy types
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()

    # Handle strings (check for nan string representation)
    if isinstance(value, str):
        return value

    # Handle dicts recursively
    if isinstance(value, dict):
        return {k: clean_value(v) for k, v in value.items()}

    # Handle lists recursively
    if isinstance(value, (list, tuple)):
        return [clean_value(v) for v in value]

    # Try to convert to native Python type
    try:
        # Check if it's a numpy scalar
        if hasattr(value, 'item'):
            return clean_value(value.item())
    except (ValueError, TypeError):
        pass

    return value


def build_result_dict(row, similarity=None):
    """Build a result dictionary from an embeddings DataFrame row.

    Used by both SearchView and NomenclatureSearchView to produce
    consistent result structures for the frontend.
    """
    result_dict = {
        'Similarity': clean_value(similarity),
        'Title': clean_value(row.get('treatment', '')),
        'Description': clean_value(row.get('description', '')),
        'Feed': clean_value(row.get('source', '')),
        'URL': clean_value(row.get('filename', '')),
    }

    if 'source_metadata' in row.index:
        src_meta = row['source_metadata']
        if isinstance(src_meta, dict):
            result_dict['SourceMetadata'] = clean_value(src_meta)
            if 'db_name' in src_meta and 'doc_id' in src_meta:
                result_dict['PDFDbName'] = clean_value(src_meta['db_name'])
                result_dict['PDFDocId'] = clean_value(src_meta['doc_id'])
    if 'source' in row.index:
        src = row['source']
        if isinstance(src, dict):
            result_dict['Source'] = clean_value(src)
    if 'ingest' in row.index:
        ingest = row['ingest']
        if isinstance(ingest, dict):
            result_dict['Ingest'] = clean_value(ingest)
    if 'line_number' in row.index:
        result_dict['LineNumber'] = clean_value(row['line_number'])
    if 'paragraph_number' in row.index:
        result_dict['ParagraphNumber'] = clean_value(row['paragraph_number'])
    if 'page_number' in row.index:
        result_dict['PageNumber'] = clean_value(row['page_number'])
    if 'pdf_page' in row.index:
        result_dict['PDFPage'] = clean_value(row['pdf_page'])
    if 'pdf_label' in row.index:
        result_dict['PDFLabel'] = clean_value(row['pdf_label'])
    if 'empirical_page_number' in row.index:
        result_dict['EmpiricalPageNumber'] = clean_value(row['empirical_page_number'])
    if 'taxon_id' in row.index:
        result_dict['taxon_id'] = clean_value(row['taxon_id'])

        taxon_id = row['taxon_id']
        if isinstance(taxon_id, str) and taxon_id.startswith('collection_'):
            result_dict['ResultType'] = 'collection'
            try:
                collection_id_str = taxon_id.replace('collection_', '')
                result_dict['CollectionId'] = int(collection_id_str)
            except (ValueError, AttributeError):
                result_dict['CollectionId'] = None

            if 'owner' in row.index:
                owner = row['owner']
                if isinstance(owner, dict):
                    result_dict['Owner'] = clean_value(owner)
        else:
            result_dict['ResultType'] = 'taxon'

    return result_dict


class SearchView(APIView):
    """
    API endpoint to perform semantic search using SKOL embeddings.

    POST /api/search/
    Request body:
        {
            "prompt": "description text to search for",
            "embedding_name": "skol:embedding:v1.1",
            "k": 3  (optional, default: 3)
        }

    Returns:
        {
            "results": [
                {
                    "Similarity": 0.95,
                    "Title": "Taxon name",
                    "Description": "...",
                    "Feed": "SKOL",
                    ...
                },
                ...
            ],
            "count": 3,
            "prompt": "original prompt"
        }
    """

    def _resolve_project_slugs(self, project_slugs):
        """Return a set of collection_ids for the given namespaced project slugs.

        Each slug is 'username/project-slug'. Unknown slugs are silently ignored.
        Returns None when project_slugs is empty or not provided (no filter).
        """
        if not project_slugs:
            return None
        from .models import CollectionProject
        allowed: set = set()
        for ns_slug in project_slugs:
            if '/' not in ns_slug:
                continue
            username, slug = ns_slug.split('/', 1)
            cids = CollectionProject.objects.filter(
                project__creator__username=username,
                project__slug=slug,
            ).values_list('collection__collection_id', flat=True)
            allowed.update(cids)
        return allowed

    def post(self, request):
        # Validate request
        prompt = request.data.get('prompt')
        embedding_name = request.data.get('embedding_name')
        k = request.data.get('k', 3)
        nomenclature_pattern = request.data.get('nomenclature_pattern')
        project_slugs = request.data.get('project_slugs') or []

        if not prompt:
            return Response(
                {'error': 'prompt is required'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if not embedding_name:
            return Response(
                {'error': 'embedding_name is required'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            k = int(k)
            if k < 1 or k > 200:
                return Response(
                    {'error': 'k must be between 1 and 200'},
                    status=status.HTTP_400_BAD_REQUEST
                )
        except (ValueError, TypeError):
            return Response(
                {'error': 'k must be an integer'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if nomenclature_pattern:
            try:
                re.compile(nomenclature_pattern)
            except re.error as e:
                return Response(
                    {'error': f'Invalid nomenclature_pattern regex: {e}'},
                    status=status.HTTP_400_BAD_REQUEST
                )

        try:
            # Python 3.11+ compatibility: Apply formatargspec shim before importing ML libraries
            import skol_compat  # noqa: F401 (imported for side effects)

            if nomenclature_pattern:
                # Pre-filter path: filter embeddings by nomenclature regex
                # before computing cosine similarity (more efficient)
                from dr_drafts_mycosearch.sota_search import (
                    read_narrative_embeddings_from_redis,
                    sort_by_similarity_to_prompt,
                )

                embeddings = read_narrative_embeddings_from_redis(
                    settings.REDIS_URL, embedding_name,
                )
                mask = embeddings['treatment'].astype(str).str.contains(
                    nomenclature_pattern, regex=True, case=False, na=False,
                )
                embeddings = embeddings[mask]

                if embeddings.empty:
                    return Response({
                        'results': [],
                        'count': 0,
                        'prompt': prompt,
                        'embedding_name': embedding_name,
                        'nomenclature_pattern': nomenclature_pattern,
                        'k': k
                    })

                nearest = sort_by_similarity_to_prompt(prompt, embeddings)

                results = []
                for i in range(min(k, len(nearest))):
                    idx = nearest.index[i]
                    similarity = nearest.iloc[i]['similarity']
                    row = embeddings.loc[idx]
                    results.append(build_result_dict(row, similarity))

            else:
                # Standard path: full similarity search via Experiment
                from dr_drafts_mycosearch.sota_search import Experiment

                experiment = Experiment(
                    prompt=prompt,
                    redis_url=settings.REDIS_URL,
                    embedding_name=embedding_name,
                    k=k
                )
                experiment.run()

                results = []
                for i in range(min(k, len(experiment.nearest_neighbors))):
                    idx = experiment.nearest_neighbors.index[i]
                    similarity = experiment.nearest_neighbors.iloc[i]['similarity']
                    row = experiment.embeddings.loc[idx]
                    results.append(build_result_dict(row, similarity))

            # Post-filter by project if project_slugs were supplied
            allowed_collection_ids = self._resolve_project_slugs(project_slugs)
            if allowed_collection_ids is not None:
                results = [
                    r for r in results
                    if r.get('ResultType') != 'collection'
                    or r.get('CollectionId') in allowed_collection_ids
                ]

            response_data = {
                'results': results,
                'count': len(results),
                'prompt': prompt,
                'embedding_name': embedding_name,
                'k': k
            }
            if nomenclature_pattern:
                response_data['nomenclature_pattern'] = nomenclature_pattern

            return Response(response_data)

        except ValueError as e:
            tb = traceback.format_exc()
            logger.error(f"Embedding error for prompt='{prompt[:50]}...', "
                         f"embedding={embedding_name}: {e}\n{tb}")
            return Response(
                {'error': f'Embedding error: {str(e)}'},
                status=status.HTTP_404_NOT_FOUND
            )
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"Search failed for prompt='{prompt[:50]}...', "
                         f"embedding={embedding_name}: {e}\n{tb}")
            return Response(
                {'error': f'Search failed: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class NomenclatureSearchView(APIView):
    """
    Regex pattern search on nomenclature (taxon) field.

    GET /api/search/nomenclature/?pattern=<regex>&embedding_name=<name>&limit=20
    """

    def get(self, request):
        pattern = request.query_params.get('pattern', '')
        embedding_name = request.query_params.get('embedding_name')
        limit = request.query_params.get('limit', 20)

        if not pattern:
            return Response(
                {'error': 'pattern is required'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if not embedding_name:
            return Response(
                {'error': 'embedding_name is required'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            limit = int(limit)
            limit = max(1, min(limit, 200))
        except (ValueError, TypeError):
            return Response(
                {'error': 'limit must be an integer'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            re.compile(pattern)
        except re.error as e:
            return Response(
                {'error': f'Invalid regex pattern: {e}'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            import skol_compat  # noqa: F401
            from dr_drafts_mycosearch.sota_search import (
                read_narrative_embeddings_from_redis,
            )

            df = read_narrative_embeddings_from_redis(
                settings.REDIS_URL, embedding_name,
            )

            mask = df['treatment'].astype(str).str.contains(
                pattern, regex=True, case=False, na=False,
            )
            matches = df[mask].head(limit)

            results = []
            for idx in matches.index:
                row = matches.loc[idx]
                results.append(build_result_dict(row))

            return Response({
                'results': results,
                'count': len(results),
                'pattern': pattern,
                'embedding_name': embedding_name,
            })

        except ValueError as e:
            logger.error("Nomenclature search embedding error: %s", e)
            return Response(
                {'error': f'Embedding error: {str(e)}'},
                status=status.HTTP_404_NOT_FOUND,
            )
        except Exception as e:
            tb = traceback.format_exc()
            logger.error("Nomenclature search failed: %s\n%s", e, tb)
            return Response(
                {'error': f'Search failed: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


def _resolve_migrated_taxa_id(treatment_id, auth):
    """Look up a taxon ID in the migration database to find its new content-based ID.

    Returns the new ID if found, or None if no mapping exists.
    """
    migration_db = os.environ.get('TAXA_MIGRATION_DB', 'skol_taxa_migration_dev')
    couchdb_url = settings.COUCHDB_URL
    try:
        migration_url = f"{couchdb_url}/{migration_db}/{treatment_id}"
        resp = requests.get(migration_url, auth=auth, timeout=10)
        if resp.status_code == 200:
            return resp.json().get('new_id')
    except Exception:
        pass
    return None


class TreatmentsInfoView(APIView):
    """
    API endpoint to get taxa document information including source PDF details.

    GET /api/treatments/<treatment_id>/
    Returns: Taxa document with source information for PDF retrieval

    Response format matches search result format for use with TaxonResultWidget:
    {
        "taxon_id": "...",
        "Title": "Taxon name",
        "Description": "...",
        "PDFDbName": "...",
        "PDFDocId": "...",
        "PDFPage": 42,
        "LineNumber": 100,
        ...
    }
    """

    def get(self, request, treatment_id, treatments_db=None):
        try:
            # Build CouchDB URL for the taxa document
            couchdb_url = settings.COUCHDB_URL
            auth = HTTPBasicAuth(settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD)

            # Use experiment's treatments DB if not explicitly provided.
            # Resolved via resolve_treatments_prose_db (canonical
            # ``databases.treatments_prose`` field — see the module-level
            # comment above the resolver).
            default_treatments_db = getattr(
                settings, 'TREATMENTS_DB_NAME', 'skol_treatments_dev',
            )
            if treatments_db is None:
                _, exp = get_user_experiment(request)
                treatments_db = resolve_treatments_prose_db(
                    exp, default_treatments_db,
                )

            # Determine the correct database based on document ID prefix
            if treatment_id.startswith('collection_'):
                treatments_db = os.environ.get('COLLECTIONS_DB_NAME', 'skol_collections_dev')

            # Fetch the taxa document
            taxa_url = f"{couchdb_url}/{treatments_db}/{treatment_id}"
            response = requests.get(taxa_url, auth=auth, timeout=30)

            # If not found and treatment_id doesn't have prefix, try with taxon_ prefix
            # This handles legacy embeddings that don't include the prefix
            if (response.status_code == 404
                    and not treatment_id.startswith('taxon_')
                    and not treatment_id.startswith('collection_')):
                taxa_url_with_prefix = f"{couchdb_url}/{treatments_db}/taxon_{treatment_id}"
                response = requests.get(taxa_url_with_prefix, auth=auth, timeout=30)
                if response.status_code == 200:
                    # Update treatment_id to include the prefix for consistency
                    treatment_id = f"taxon_{treatment_id}"

            # If still not found, check migration mapping for old->new ID
            if response.status_code == 404:
                new_id = _resolve_migrated_taxa_id(treatment_id, auth)
                if new_id:
                    taxa_url = f"{couchdb_url}/{treatments_db}/{new_id}"
                    response = requests.get(taxa_url, auth=auth, timeout=30)
                    if response.status_code == 200:
                        treatment_id = new_id

            if response.status_code == 404:
                return Response(
                    {'error': f'Taxa document not found: {treatment_id}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            response.raise_for_status()
            taxa_doc = response.json()

            # Check if this is a collection document
            is_collection = treatment_id.startswith('collection_')

            # Extract ingest metadata for PDF linking
            ingest = taxa_doc.get('ingest', {})
            pdf_db_name = None
            pdf_doc_id = None
            url = None

            if isinstance(ingest, dict):
                pdf_db_name = ingest.get('db_name')
                pdf_doc_id = ingest.get('_id')
                url = ingest.get('url', '')

            # Default PDFDbName to 'skol_dev' when not available in ingest
            if not pdf_db_name and not is_collection:
                pdf_db_name = 'skol_dev'

            if is_collection:
                # Return collection info in search result format
                collection_meta = taxa_doc.get('collection', {})
                owner = taxa_doc.get('owner', {})
                result = {
                    'taxon_id': treatment_id,
                    'treatments_db': treatments_db,
                    'ResultType': 'collection',
                    # Search result compatible fields
                    'Title': taxa_doc.get('treatment', ''),  # nomenclature
                    'Description': taxa_doc.get('description', ''),
                    'Feed': 'User Collection',
                    # Collection-specific fields
                    'CollectionId': collection_meta.get('collection_id'),
                    'CollectionName': collection_meta.get('name', ''),
                    'Notes': collection_meta.get('notes', ''),
                    'EmbargoUntil': collection_meta.get('embargo_until'),
                    # Owner info
                    'Owner': owner,
                }
            else:
                # Return taxa info in search result format for widget compatibility
                result = {
                    'taxon_id': treatment_id,
                    'treatments_db': treatments_db,
                    'ResultType': 'taxon',
                    # Search result compatible fields
                    'Title': taxa_doc.get('treatment', ''),
                    'Description': taxa_doc.get('description', ''),
                    'Feed': 'CouchDB Taxa',
                    'URL': url,
                    'Source': ingest,
                    # PDF linking fields
                    'PDFDbName': pdf_db_name,
                    'PDFDocId': pdf_doc_id,
                    'PDFPage': clean_value(taxa_doc.get('pdf_page')),
                    'PDFLabel': clean_value(taxa_doc.get('pdf_label')),
                    # Trello #401 Phase 1 Commit C: resolved
                    # polymorphic deep links (pdf / plazi /
                    # jats_section), sorted by policy in
                    # deep_links._KIND_PRIORITY.  Each entry is
                    # {kind, href, label} — the React side just
                    # renders <a href>{label}</a> and never
                    # inspects kind.
                    'DeepLinks': resolve_anchors(
                        taxa_doc.get('source_anchors') or [],
                        taxa_doc.get('ingest'),
                    ),
                    # Position metadata
                    'LineNumber': clean_value(taxa_doc.get('line_number')),
                    'ParagraphNumber': clean_value(taxa_doc.get('paragraph_number')),
                    'PageNumber': clean_value(taxa_doc.get('page_number')),
                    'EmpiricalPageNumber': clean_value(taxa_doc.get('empirical_page_number')),
                }

            return Response(result)

        except requests.exceptions.RequestException as e:
            logger.error(f"CouchDB request failed for taxa {treatment_id}: {e}")
            return Response(
                {'error': f'Failed to fetch taxa document: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# The only attachments /api/pdf/ may serve.  The view is public, so any
# other name (an annotation, extracted text, or a file kept for SKOL's
# own use) must not be reachable through it; article.pdf is the copy the
# pipeline licence-checks (docs/approved-licenses.md).  Database names:
# Trello #491.
SERVABLE_PDF_ATTACHMENTS = frozenset({'article.pdf'})


@method_decorator(xframe_options_sameorigin, name='dispatch')
class PDFAttachmentView(APIView):
    """
    API endpoint to retrieve PDF attachments from CouchDB documents.

    GET /api/pdf/<db_name>/<doc_id>/
    GET /api/pdf/<db_name>/<doc_id>/<attachment_name>/

    Returns: PDF file content (application/pdf)

    This endpoint fetches the PDF attachment from the specified CouchDB document
    and returns it as a downloadable/viewable PDF file.
    """

    def get(self, request, db_name, doc_id, attachment_name='article.pdf'):
        if attachment_name not in SERVABLE_PDF_ATTACHMENTS:
            # Same reply as a missing attachment; CouchDB is not asked.
            return Response(
                {'error': f'PDF attachment not found: {db_name}/{doc_id}/{attachment_name}'},
                status=status.HTTP_404_NOT_FOUND
            )
        UsageEvent.objects.create(
            user=request.user if request.user.is_authenticated else None,
            event_type='pdf_viewed',
            payload={'db_name': db_name, 'doc_id': doc_id},
        )
        try:
            # Build CouchDB URL for the attachment
            couchdb_url = settings.COUCHDB_URL
            auth = HTTPBasicAuth(settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD)

            # Fetch the attachment
            # Escaped: a '?' or '#' in an id must not end the CouchDB path.
            attachment_url = (f"{couchdb_url}/{quote(db_name, safe='')}/"
                              f"{quote(doc_id, safe='')}/"
                              f"{quote(attachment_name, safe='')}")
            response = requests.get(attachment_url, auth=auth, timeout=60, stream=True)

            if response.status_code == 404:
                return Response(
                    {'error': f'PDF attachment not found: {db_name}/{doc_id}/{attachment_name}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            response.raise_for_status()

            # Return the PDF content
            http_response = HttpResponse(
                response.content,
                content_type=response.headers.get('Content-Type', 'application/pdf')
            )

            # Set Content-Disposition for inline viewing or download
            disposition = request.GET.get('download', 'inline')
            if disposition == 'true':
                http_response['Content-Disposition'] = f'attachment; filename="{attachment_name}"'
            else:
                http_response['Content-Disposition'] = f'inline; filename="{attachment_name}"'

            return http_response

        except requests.exceptions.RequestException as e:
            logger.error(f"CouchDB request failed for {db_name}/{doc_id}/{attachment_name}: {e}")
            return Response(
                {'error': f'Failed to fetch PDF: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


@method_decorator(xframe_options_sameorigin, name='dispatch')
class PDFFromTreatmentsView(APIView):
    """
    API endpoint to retrieve PDF from a treatment document's source reference.

    GET /api/treatments/<treatment_id>/pdf/
    GET /api/treatments/<treatment_id>/pdf/?treatments_db=<treatments_db_name>

    This is a convenience endpoint that:
    1. Looks up the taxa document
    2. Extracts the source db_name and doc_id
    3. Returns the PDF attachment from the source document
    """

    def get(self, request, treatment_id):
        try:
            treatments_db = request.GET.get(
                'treatments_db',
                getattr(settings, 'TREATMENTS_DB_NAME', 'skol_treatments_dev'),
            )

            # Build CouchDB URL
            couchdb_url = settings.COUCHDB_URL
            auth = HTTPBasicAuth(settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD)

            # Fetch the taxa document to get source info
            taxa_url = f"{couchdb_url}/{treatments_db}/{treatment_id}"
            taxa_response = requests.get(taxa_url, auth=auth, timeout=30)

            # Check migration mapping for old->new ID
            if taxa_response.status_code == 404:
                new_id = _resolve_migrated_taxa_id(treatment_id, auth)
                if new_id:
                    taxa_url = f"{couchdb_url}/{treatments_db}/{new_id}"
                    taxa_response = requests.get(taxa_url, auth=auth, timeout=30)
                    if taxa_response.status_code == 200:
                        treatment_id = new_id

            if taxa_response.status_code == 404:
                return Response(
                    {'error': f'Taxa document not found: {treatment_id}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            taxa_response.raise_for_status()
            taxa_doc = taxa_response.json()

            # Get ingest information
            ingest = taxa_doc.get('ingest', {})
            ingest_db = ingest.get('db_name') or 'skol_dev'
            ingest_doc_id = ingest.get('_id')

            if not ingest_doc_id:
                return Response(
                    {'error': 'Taxa document does not have ingest._id information'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            # Fetch the PDF attachment from the ingest document
            attachment_name = 'article.pdf'
            attachment_url = f"{couchdb_url}/{ingest_db}/{ingest_doc_id}/{attachment_name}"
            pdf_response = requests.get(attachment_url, auth=auth, timeout=60, stream=True)

            if pdf_response.status_code == 404:
                return Response(
                    {'error': (f'PDF attachment not found in ingest document: '
                               f'{ingest_db}/{ingest_doc_id}')},
                    status=status.HTTP_404_NOT_FOUND
                )

            pdf_response.raise_for_status()

            # Return the PDF content
            http_response = HttpResponse(
                pdf_response.content,
                content_type=pdf_response.headers.get('Content-Type', 'application/pdf')
            )

            # Include page number in filename if available
            pdf_page = taxa_doc.get('pdf_page')
            if pdf_page:
                filename = f"{treatment_id}_page{pdf_page}.pdf"
            else:
                filename = f"{treatment_id}.pdf"

            disposition = request.GET.get('download', 'inline')
            if disposition == 'true':
                http_response['Content-Disposition'] = f'attachment; filename="{filename}"'
            else:
                http_response['Content-Disposition'] = f'inline; filename="{filename}"'

            # Add custom headers for client-side page navigation
            if pdf_page:
                http_response['X-PDF-Page'] = str(pdf_page)

            return http_response

        except requests.exceptions.RequestException as e:
            logger.error(f"CouchDB request failed for taxa {treatment_id}: {e}")
            return Response(
                {'error': f'Failed to fetch PDF: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# ============================================================================
# Collection Views
# ============================================================================


class IdentifierTypeListView(APIView):
    """
    GET /api/identifier-types/
    List all available identifier types.
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        identifier_types = IdentifierType.objects.all()
        serializer = IdentifierTypeSerializer(identifier_types, many=True)
        return Response({
            'identifier_types': serializer.data,
            'count': len(serializer.data)
        })


class FungariaListView(APIView):
    """
    GET /api/fungaria/
    List all fungaria/herbaria from Redis (Index Herbariorum registry).

    Returns simplified list for dropdown selection with code, organization,
    and URL information for building links.

    Query parameters:
        - search: Filter by code or organization name (case-insensitive)
        - limit: Maximum number of results (default: 0 = no limit)
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        try:
            r = get_redis_client(decode_responses=True)

            raw = r.get('skol:fungaria')
            if not raw:
                return Response({
                    'fungaria': [],
                    'count': 0,
                    'error': 'Fungaria registry not loaded. Run manage_fungaria download.'
                })

            import json
            data = json.loads(raw)
            institutions = data.get('institutions', {})

            fungaria = []
            search_query = request.GET.get('search', '').lower()
            limit = int(request.GET.get('limit', 0))

            for code, inst in institutions.items():
                # Apply search filter
                org = inst.get('organization', '')
                if search_query:
                    if search_query not in code.lower() and search_query not in org.lower():
                        continue

                # Get fungi count if available
                collections_summary = inst.get('collectionsSummary', {})
                num_fungi = 0
                if isinstance(collections_summary, dict):
                    num_fungi = collections_summary.get('numFungi', 0) or 0

                # Build URL info
                contact = inst.get('contact', {})
                collection_url = ''
                web_url = ''
                if isinstance(contact, dict):
                    collection_url = contact.get('collectionUrl', '')
                    web_url = contact.get('webUrl', '')

                # Get location
                addr = inst.get('address', {})
                location = ''
                if isinstance(addr, dict):
                    city = addr.get('physicalCity') or addr.get('city', '')
                    state = addr.get('physicalState') or addr.get('state', '')
                    country = addr.get('physicalCountry') or addr.get('country', '')
                    location = ', '.join(filter(None, [city, state, country]))

                fungaria.append({
                    'code': code,
                    'organization': org,
                    'num_fungi': num_fungi,
                    'location': location,
                    'collection_url': collection_url,  # f-string with {id}
                    'web_url': web_url,  # fallback URL
                })

            # Sort by code
            fungaria.sort(key=lambda x: x['code'].upper())

            # Apply limit if specified
            if limit > 0 and len(fungaria) > limit:
                fungaria = fungaria[:limit]

            return Response({
                'fungaria': fungaria,
                'count': len(fungaria),
                'total_in_registry': len(institutions)
            })

        except Exception as e:
            logger.error(f"Failed to fetch fungaria: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class CollectionListCreateView(APIView):
    """
    GET /api/collections/
    List all collections for the logged-in user.

    POST /api/collections/
    Create a new collection for the logged-in user.
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        collections = Collection.objects.filter(owner=request.user)

        # Optional ?project=username/slug filter (repeatable; OR semantics).
        project_params = request.query_params.getlist('project')
        if project_params:
            project_ids = []
            for ns in project_params:
                parts = ns.split('/', 1)
                if len(parts) == 2:
                    username, slug = parts
                    try:
                        from .models import Project
                        p = Project.objects.get(
                            creator__username=username, slug=slug
                        )
                        project_ids.append(p.pk)
                    except Project.DoesNotExist:
                        pass
            if project_ids:
                from .models import CollectionProject
                member_ids = CollectionProject.objects.filter(
                    project_id__in=project_ids
                ).values_list('collection_id', flat=True)
                collections = collections.filter(id__in=member_ids)
            else:
                # All requested projects unknown → empty result.
                collections = collections.none()

        serializer = CollectionListSerializer(collections, many=True)
        return Response({
            'collections': serializer.data,
            'count': len(serializer.data)
        })

    def post(self, request):
        serializer = CollectionCreateSerializer(data=request.data)
        if serializer.is_valid():
            collection = serializer.save(owner=request.user)
            return Response(
                CollectionDetailSerializer(collection).data,
                status=status.HTTP_201_CREATED
            )
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class CollectionDetailView(APIView):
    """
    GET /api/collections/<collection_id>/
    Retrieve a collection (any authenticated user can view).

    PUT /api/collections/<collection_id>/
    Update collection name/description (owner only).

    DELETE /api/collections/<collection_id>/
    Delete a collection (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_object(self, collection_id):
        return get_object_or_404(Collection, collection_id=collection_id)

    def get(self, request, collection_id):
        collection = self.get_object(collection_id)
        if collection.hidden:
            is_admin = request.user.is_staff or request.user.is_superuser
            if collection.owner != request.user and not is_admin:
                return Response(
                    {'error': 'Collection not found'},
                    status=status.HTTP_404_NOT_FOUND,
                )
        serializer = CollectionDetailSerializer(collection)
        return Response(serializer.data)

    def put(self, request, collection_id):
        collection = self.get_object(collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to edit this collection'},
                status=status.HTTP_403_FORBIDDEN
            )
        if collection.hidden:
            return Response(
                {'error': 'This collection has been hidden by an admin and cannot be modified'},
                status=status.HTTP_403_FORBIDDEN,
            )
        serializer = CollectionUpdateSerializer(collection, data=request.data, partial=True)
        if serializer.is_valid():
            updated_collection = serializer.save()
            return Response(CollectionDetailSerializer(updated_collection).data)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    def delete(self, request, collection_id):
        collection = self.get_object(collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to delete this collection'},
                status=status.HTTP_403_FORBIDDEN
            )
        collection.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class CollectionByUserView(APIView):
    """
    GET /api/collections/user/<username>/
    List all collections for a specific user (public viewing).
    """
    permission_classes = [IsAuthenticated]

    def get(self, request, username):
        collections = Collection.objects.filter(owner__username=username)
        is_admin = request.user.is_staff or request.user.is_superuser
        is_own = (request.user.username == username)
        if not (is_own or is_admin):
            collections = collections.filter(hidden=False)
        serializer = CollectionListSerializer(collections, many=True)
        return Response({
            'collections': serializer.data,
            'count': len(serializer.data),
            'username': username
        })


class CollectionByUserIdView(APIView):
    """
    GET /api/collections/user-id/<user_id>/
    List all collections for a specific user by numeric ID (stable across renames).
    """
    permission_classes = [IsAuthenticated]

    def get(self, request, user_id):
        from django.contrib.auth.models import User
        user = get_object_or_404(User, pk=user_id)
        collections = Collection.objects.filter(owner=user)
        is_admin = request.user.is_staff or request.user.is_superuser
        if not (request.user == user or is_admin):
            collections = collections.filter(hidden=False)
        serializer = CollectionListSerializer(collections, many=True)
        return Response({
            'collections': serializer.data,
            'count': len(serializer.data),
            'user_id': user_id,
            'username': user.username
        })


class CollectionFlagView(APIView):
    """
    POST   /api/collections/<collection_id>/flag/  — any authenticated user
    DELETE /api/collections/<collection_id>/flag/  — admin only
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id):
        collection = get_object_or_404(Collection, collection_id=collection_id)
        flagged_by = collection.flagged_by or []
        if request.user.id not in flagged_by:
            flagged_by.append(request.user.id)
            collection.flagged_by = flagged_by
            collection.save(update_fields=['flagged_by'])
        serializer = CollectionDetailSerializer(collection)
        return Response(serializer.data)

    def delete(self, request, collection_id):
        if not (request.user.is_staff or request.user.is_superuser):
            return Response(
                {'error': 'Only admins can unflag collections'},
                status=status.HTTP_403_FORBIDDEN,
            )
        collection = get_object_or_404(Collection, collection_id=collection_id)
        collection.flagged_by = []
        collection.save(update_fields=['flagged_by'])
        serializer = CollectionDetailSerializer(collection)
        return Response(serializer.data)


class CollectionHideView(APIView):
    """
    POST   /api/collections/<collection_id>/hide/  — admin only
    DELETE /api/collections/<collection_id>/hide/  — admin only
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id):
        if not (request.user.is_staff or request.user.is_superuser):
            return Response(
                {'error': 'Only admins can hide collections'},
                status=status.HTTP_403_FORBIDDEN,
            )
        collection = get_object_or_404(Collection, collection_id=collection_id)
        collection.hidden = True
        collection.hidden_by = request.user
        collection.save(update_fields=['hidden', 'hidden_by'])
        serializer = CollectionDetailSerializer(collection)
        return Response(serializer.data)

    def delete(self, request, collection_id):
        if not (request.user.is_staff or request.user.is_superuser):
            return Response(
                {'error': 'Only admins can unhide collections'},
                status=status.HTTP_403_FORBIDDEN,
            )
        collection = get_object_or_404(Collection, collection_id=collection_id)
        collection.hidden = False
        collection.hidden_by = None
        collection.save(update_fields=['hidden', 'hidden_by'])
        serializer = CollectionDetailSerializer(collection)
        return Response(serializer.data)


class SearchHistoryListCreateView(APIView):
    """
    GET /api/collections/<collection_id>/searches/
    List search history for a collection.

    POST /api/collections/<collection_id>/searches/
    Add a search to the collection's history (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_collection(self, collection_id):
        return get_object_or_404(Collection, collection_id=collection_id)

    def get(self, request, collection_id):
        collection = self.get_collection(collection_id)
        searches = collection.search_history.all()
        serializer = SearchHistorySerializer(searches, many=True)
        return Response({
            'searches': serializer.data,
            'count': len(serializer.data),
            'collection_id': collection_id
        })

    def post(self, request, collection_id):
        collection = self.get_collection(collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to add searches to this collection'},
                status=status.HTTP_403_FORBIDDEN
            )
        serializer = SearchHistorySerializer(data=request.data)
        if serializer.is_valid():
            search = serializer.save(
                collection=collection,
                result_count=len(request.data.get('result_references', []))
            )
            return Response(
                SearchHistorySerializer(search).data,
                status=status.HTTP_201_CREATED
            )
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class SearchHistoryDetailView(APIView):
    """
    GET /api/collections/<collection_id>/searches/<search_id>/
    Retrieve a specific search history entry.

    DELETE /api/collections/<collection_id>/searches/<search_id>/
    Delete a search history entry (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_objects(self, collection_id, search_id):
        collection = get_object_or_404(Collection, collection_id=collection_id)
        search = get_object_or_404(SearchHistory, id=search_id, collection=collection)
        return collection, search

    def get(self, request, collection_id, search_id):
        collection, search = self.get_objects(collection_id, search_id)
        return Response(SearchHistorySerializer(search).data)

    def delete(self, request, collection_id, search_id):
        collection, search = self.get_objects(collection_id, search_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to delete this search'},
                status=status.HTTP_403_FORBIDDEN
            )
        search.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class NomenclatureChangeView(APIView):
    """
    POST /api/collections/<collection_id>/nomenclature-changes/
    Record a nomenclature change event in the collection's history.

    Request body:
    {
        "nomenclature": "Amanita muscaria"
    }
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id):
        collection = get_object_or_404(Collection, collection_id=collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to modify this collection'},
                status=status.HTTP_403_FORBIDDEN
            )

        serializer = NomenclatureChangeSerializer(data=request.data)
        if serializer.is_valid():
            event = serializer.save(collection=collection)
            return Response(
                SearchHistorySerializer(event).data,
                status=status.HTTP_201_CREATED
            )
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class ExternalIdentifierListCreateView(APIView):
    """
    GET /api/collections/<collection_id>/identifiers/
    List external identifiers for a collection.

    POST /api/collections/<collection_id>/identifiers/
    Add an external identifier to the collection (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_collection(self, collection_id):
        return get_object_or_404(Collection, collection_id=collection_id)

    def get(self, request, collection_id):
        collection = self.get_collection(collection_id)
        identifiers = collection.external_identifiers.all()
        serializer = ExternalIdentifierSerializer(identifiers, many=True)
        return Response({
            'identifiers': serializer.data,
            'count': len(serializer.data),
            'collection_id': collection_id
        })

    def post(self, request, collection_id):
        collection = self.get_collection(collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to add identifiers to this collection'},
                status=status.HTTP_403_FORBIDDEN
            )
        serializer = ExternalIdentifierCreateSerializer(data=request.data)
        if serializer.is_valid():
            identifier = serializer.save(collection=collection)
            return Response(
                ExternalIdentifierSerializer(identifier).data,
                status=status.HTTP_201_CREATED
            )
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class ExternalIdentifierDetailView(APIView):
    """
    GET /api/collections/<collection_id>/identifiers/<identifier_id>/
    Retrieve a specific external identifier.

    DELETE /api/collections/<collection_id>/identifiers/<identifier_id>/
    Delete an external identifier (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_objects(self, collection_id, identifier_id):
        collection = get_object_or_404(Collection, collection_id=collection_id)
        identifier = get_object_or_404(
            ExternalIdentifier, id=identifier_id, collection=collection
        )
        return collection, identifier

    def get(self, request, collection_id, identifier_id):
        collection, identifier = self.get_objects(collection_id, identifier_id)
        return Response(ExternalIdentifierSerializer(identifier).data)

    def delete(self, request, collection_id, identifier_id):
        collection, identifier = self.get_objects(collection_id, identifier_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to delete this identifier'},
                status=status.HTTP_403_FORBIDDEN
            )
        identifier.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class GuestCollectionImportView(APIView):
    """
    POST /api/collections/import-guest/
    Import a guest collection from localStorage into a real collection.

    This endpoint is called after login/registration to migrate any
    collection data that was stored in the browser while the user
    was not logged in.

    Request body:
    {
        "name": "Collection Name",
        "description": "Working description",
        "notes": "Optional notes",
        "search_history": [
            {
                "prompt": "search text",
                "embedding_name": "embed_name",
                "k": 3,
                "result_references": [...],
                "created_at": "2024-01-01T00:00:00Z"
            }
        ],
        "external_identifiers": [
            {
                "identifier_type_code": "inat",
                "value": "12345",
                "fungarium_code": "",
                "notes": ""
            }
        ]
    }
    """
    permission_classes = [IsAuthenticated]

    def post(self, request):
        data = request.data

        # Validate basic structure
        if not isinstance(data, dict):
            return Response(
                {'error': 'Invalid data format'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Create the collection
        collection = Collection.objects.create(
            owner=request.user,
            name=data.get('name', 'Guest Collection'),
            description=data.get('description', ''),
            notes=data.get('notes', '')
        )

        # Import search history
        search_history = data.get('search_history', [])
        imported_searches = 0
        for search in search_history:
            if not isinstance(search, dict):
                continue
            try:
                SearchHistory.objects.create(
                    collection=collection,
                    prompt=search.get('prompt', ''),
                    embedding_name=search.get('embedding_name', 'unknown'),
                    k=search.get('k', 3),
                    result_references=search.get('result_references', []),
                    result_count=len(search.get('result_references', []))
                )
                imported_searches += 1
            except Exception as e:
                logger.warning(f"Failed to import search history entry: {e}")

        # Import external identifiers
        external_ids = data.get('external_identifiers', [])
        imported_identifiers = 0
        for identifier in external_ids:
            if not isinstance(identifier, dict):
                continue
            try:
                identifier_type_code = identifier.get('identifier_type_code', '')
                if not identifier_type_code:
                    continue

                # Look up identifier type
                try:
                    identifier_type = IdentifierType.objects.get(code=identifier_type_code)
                except IdentifierType.DoesNotExist:
                    logger.warning(f"Unknown identifier type: {identifier_type_code}")
                    continue

                ExternalIdentifier.objects.create(
                    collection=collection,
                    identifier_type=identifier_type,
                    value=identifier.get('value', ''),
                    fungarium_code=identifier.get('fungarium_code', ''),
                    notes=identifier.get('notes', '')
                )
                imported_identifiers += 1
            except Exception as e:
                logger.warning(f"Failed to import external identifier: {e}")

        return Response({
            'success': True,
            'collection_id': collection.collection_id,
            'name': collection.name,
            'imported_searches': imported_searches,
            'imported_identifiers': imported_identifiers
        }, status=status.HTTP_201_CREATED)


# ============================================================================
# Vocabulary Tree Views
# ============================================================================


class VocabTreeView(APIView):
    """
    API endpoint to retrieve vocabulary trees from Redis.

    GET /api/vocab-tree/
    Returns the vocabulary tree named by the user's experiment
    record's redis_keys.menus.

    Query parameters:
        - version: Specific version string (e.g., "2026_01_26_10_30")
        - path: Dot-separated path to get children at a specific location
                (e.g., "pileus.shape" returns children under pileus > shape)
        - depth: Maximum depth to return (default: unlimited)

    Response format:
        {
            "version": "2026_01_26_10_30",
            "created_at": "2026-01-26T10:30:00",
            "tree": { ... },  // Full tree or subtree based on path
            "stats": { ... }  // Tree statistics
        }
    """

    def get(self, request):
        try:
            r = get_redis_client(decode_responses=True)

            version = request.GET.get('version')
            path = request.GET.get('path', '')
            max_depth = request.GET.get('depth')

            # Determine which key to fetch
            if version:
                key = f"skol:ui:menus_{version}"
            else:
                experiment_name, key = experiment_menus_key(request)
                if not key:
                    return _no_menus_key_response(experiment_name)

            # Fetch the tree data
            tree_json = r.get(key)
            if not tree_json:
                return Response(
                    {'error': f'Vocabulary tree not found: {key}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            data = json.loads(tree_json)
            tree = data.get('tree', {})
            stats = data.get('stats', {})

            # Navigate to specific path if requested
            if path:
                path_parts = path.split('.')
                current = tree
                for part in path_parts:
                    part_lower = part.lower()
                    if isinstance(current, dict) and part_lower in current:
                        current = current[part_lower]
                    else:
                        return Response(
                            {'error': f'Path not found: {path}'},
                            status=status.HTTP_404_NOT_FOUND
                        )
                tree = current

            # Limit depth if requested
            if max_depth:
                try:
                    max_depth = int(max_depth)
                    tree = self._limit_depth(tree, max_depth)
                except ValueError:
                    pass

            return Response({
                'version': data.get('version'),
                'created_at': data.get('created_at'),
                'path': path or None,
                'tree': tree,
                'stats': stats
            })

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse vocab tree JSON: {e}")
            return Response(
                {'error': 'Invalid vocabulary tree data'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        except Exception as e:
            logger.error(f"Failed to fetch vocab tree: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    def _limit_depth(self, tree, max_depth, current_depth=0):
        """Recursively limit tree depth."""
        if current_depth >= max_depth:
            if isinstance(tree, dict) and tree:
                return {"...": f"{len(tree)} children"}
            return tree

        if isinstance(tree, dict):
            return {
                k: self._limit_depth(v, max_depth, current_depth + 1)
                for k, v in tree.items()
            }
        return tree


class VocabTreeVersionsView(APIView):
    """
    API endpoint to list available vocabulary tree versions.

    GET /api/vocab-tree/versions/
    Returns list of available versions with their metadata.
    """

    def get(self, request):
        try:
            r = get_redis_client(decode_responses=True)

            # Find all vocab tree keys (scan_iter, not keys, for RedisCluster
            # compatibility — see EmbeddingListView for full rationale,
            # including why count=100000 matters on large keyspaces).
            keys = list(r.scan_iter(match='skol:ui:menus_*', count=100000))

            # Get metadata for each tree.  A key whose value is not a
            # tree object (a leftover pointer) is not a version.
            versions = []
            for key in sorted(keys, reverse=True):  # Newest first
                # A tree's counts hash matches the pattern too; GET on a
                # hash raises WRONGTYPE.
                if key.endswith(VOCAB_COUNTS_SUFFIX):
                    continue
                try:
                    data = json.loads(r.get(key) or '')
                except (json.JSONDecodeError, TypeError,
                        redis.exceptions.ResponseError):
                    continue
                if not isinstance(data, dict) or 'tree' not in data:
                    continue
                versions.append({
                    'key': key,
                    'version': data.get('version'),
                    'created_at': data.get('created_at'),
                    'stats': data.get('stats', {})
                })

            return Response({
                'versions': versions,
                'count': len(versions),
            })

        except Exception as e:
            logger.error(f"Failed to list vocab tree versions: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class VocabTreeChildrenView(APIView):
    """
    API endpoint to get children at a specific path in the vocabulary tree.

    GET /api/vocab-tree/children/
    Returns list of child keys at the specified path.

    Query parameters:
        - path: Dot-separated path (e.g., "pileus.shape")
                If omitted, returns top-level keys.
        - version: Specific version (default: the experiment's tree)

    Children are ordered by descending document support (ties
    alphabetical), read from the tree's ``{<key>}:counts`` hash, and those
    found in fewer documents than the user's ``vocab_min_support``
    (default 2) are left out.  A tree without its counts hash is a 500:
    rebuild it.

    Response format:
        {
            "path": "pileus.shape",
            "children": ["convex", "flat", "umbonate", ...],
            "counts": {"convex": 812, "flat": 301, ...},
            "count": 15,
            "has_grandchildren": {"convex": true, "flat": false, ...}
        }
    """

    def get(self, request):
        try:
            r = get_redis_client(decode_responses=True)

            version = request.GET.get('version')
            path = request.GET.get('path', '')

            # Determine which key to fetch
            if version:
                key = f"skol:ui:menus_{version}"
            else:
                experiment_name, key = experiment_menus_key(request)
                if not key:
                    return _no_menus_key_response(experiment_name)

            # Fetch the tree
            tree_json = r.get(key)
            if not tree_json:
                return Response(
                    {'error': f'Vocabulary tree not found: {key}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            counts_key = vocab_counts_key(key)
            if not r.exists(counts_key):
                message = (f'Vocabulary counts missing: {counts_key}. '
                           f'Rebuild the vocabulary tree.')
                logger.error(message)
                return Response(
                    {'error': message},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )

            data = json.loads(tree_json)
            tree = data.get('tree', {})

            # Navigate to path
            current = tree
            found = []
            if path:
                path_parts = path.split('.')
                for part in path_parts:
                    name = _tree_child(current, part)
                    if name is not None:
                        current = current[name]
                        found.append(name)
                    else:
                        return Response(
                            {'error': f'Path not found: {path}'},
                            status=status.HTTP_404_NOT_FOUND
                        )

            # Get children
            if not isinstance(current, dict):
                return Response({
                    'path': path or None,
                    'children': [],
                    'counts': {},
                    'count': 0,
                    'has_grandchildren': {},
                    'is_leaf': True
                })

            counts = _child_counts(r, counts_key, found, current)
            threshold = vocab_min_support(request)
            children = sorted(
                (c for c in current if counts[(c,)] >= threshold),
                key=lambda c: (-counts[(c,)], c))
            has_grandchildren = {
                child: any(counts[(child, g)] >= threshold
                           for g in (current[child] or {}))
                for child in children
            }

            return Response({
                'path': path or None,
                'children': children,
                'counts': {c: counts[(c,)] for c in children},
                'also': _child_also(r, vocab_also_key(key), found, children),
                'count': len(children),
                'has_grandchildren': has_grandchildren,
                'is_leaf': False
            })

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse vocab tree JSON: {e}")
            return Response(
                {'error': 'Invalid vocabulary tree data'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        except Exception as e:
            logger.error(f"Failed to get vocab tree children: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


def _child_counts(r, counts_key, found, current):
    """Support of each child and grandchild of the node at display path
    ``found``, keyed by the path below it: ``(child,)`` and
    ``(child, grandchild)``.  Read with one HMGET; absent fields are 0."""
    rel = []
    for child, grandchildren in current.items():
        rel.append((child,))
        if isinstance(grandchildren, dict):
            rel.extend((child, g) for g in grandchildren)
    if not rel:
        return {}
    fields = [json.dumps(found + list(p), ensure_ascii=False) for p in rel]
    values = r.hmget(counts_key, fields)
    return {p: int(v) if v is not None else 0 for p, v in zip(rel, values)}


def _child_also(r, also_key, found, children):
    """The synonyms renamed into each child, for those that have any:
    ``{child: [name, ...]}``.  One HMGET; an absent hash is no synonyms."""
    if not children:
        return {}
    fields = [json.dumps(found + [c], ensure_ascii=False) for c in children]
    values = r.hmget(also_key, fields)
    return {c: json.loads(v) for c, v in zip(children, values) if v}


class TextClassifierView(APIView):
    """REST interface for TreatmentsDecisionTreeClassifier (description text features).

    POST /api/classifier/text/
    Body: { treatment_ids: [...], top_n: 30, max_depth: 10, min_df: 1, max_df: 1.0 }
    Response: {
        features: [{name, importance, display_text}, ...],
        metadata: {n_classes, n_features, tree_depth, treatments_count},
        tree_json: {...}
    }
    """

    def post(self, request):
        treatment_ids = request.data.get('treatment_ids', [])
        top_n = request.data.get('top_n', 30)
        max_depth = request.data.get('max_depth', 10)
        min_df = request.data.get('min_df', 1)
        max_df = request.data.get('max_df', 1.0)

        if not treatment_ids or not isinstance(treatment_ids, list):
            return Response(
                {'error': 'treatment_ids must be a non-empty list'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            # Lazy import to avoid loading ML dependencies at startup
            import sys
            skol_root = settings.SKOL_ROOT_PATH
            if skol_root not in sys.path:
                sys.path.insert(0, skol_root)
            from treatments_classifier.treatments_decision_tree import (
                TreatmentsDecisionTreeClassifier)

            # Resolve treatments DB from the active experiment (post-Step-3
            # rename uses ``databases.treatments``, not ``databases.taxa``).
            # Falls back to settings.TREATMENTS_DB_NAME so the endpoint
            # still works without an experiment selected.  Hardcoding
            # ``skol_taxa_dev`` here used to silently 404 every treatment_id
            # against the old v1 DB → "Need at least 2 taxa documents,
            # got 0".  See django/search/views.py:1062 for the matching
            # search-side fix.
            _, exp = get_user_experiment(request)
            default_treatments_db = getattr(
                settings, 'TREATMENTS_DB_NAME', 'skol_treatments_dev',
            )
            classifier_db = resolve_treatments_prose_db(
                exp, default_treatments_db,
            )
            classifier = TreatmentsDecisionTreeClassifier(
                couchdb_url=settings.COUCHDB_URL,
                database=classifier_db,
                username=settings.COUCHDB_USERNAME,
                password=settings.COUCHDB_PASSWORD,
                max_depth=max_depth,
                min_df=min_df,
                max_df=max_df,
                verbosity=0,
            )

            stats = classifier.fit(treatment_ids=treatment_ids, test_size=0.0)
            importances = classifier.get_feature_importances(top_n=top_n)
            tree_json = classifier.tree_to_json(max_depth=max_depth)

            features = [
                {
                    'name': name,
                    'importance': float(importance),
                    'display_text': name,
                }
                for name, importance in importances
            ]

            return Response({
                'features': features,
                'metadata': {
                    'n_classes': stats['n_classes'],
                    'n_features': stats['n_features'],
                    'tree_depth': stats['tree_depth'],
                    'treatments_count': len(treatment_ids),
                },
                'tree_json': tree_json,
            })

        except ValueError as e:
            logger.warning(f"Text classifier validation error: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
        except Exception as e:
            logger.error(f"Text classifier error: {e}\n{traceback.format_exc()}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class JsonClassifierView(APIView):
    """REST interface for TreatmentsJSONClassifier (structured JSON annotation features).

    POST /api/classifier/json/
    Body: { treatment_ids: [...], top_n: 30, max_depth: 10, min_df: 1, max_df: 1.0 }
    Response: {
        features: [{name, importance, display_text}, ...],
        metadata: {n_classes, n_features, tree_depth, treatments_count},
        tree_json: {...}
    }
    """

    def post(self, request):
        treatment_ids = request.data.get('treatment_ids', [])
        top_n = request.data.get('top_n', 30)
        max_depth = request.data.get('max_depth', 10)
        min_df = request.data.get('min_df', 1)
        max_df = request.data.get('max_df', 1.0)

        if not treatment_ids or not isinstance(treatment_ids, list):
            return Response(
                {'error': 'treatment_ids must be a non-empty list'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            # Lazy import to avoid loading ML dependencies at startup
            import sys
            skol_root = settings.SKOL_ROOT_PATH
            if skol_root not in sys.path:
                sys.path.insert(0, skol_root)
            from treatments_classifier.treatments_json_classifier import TreatmentsJSONClassifier

            # Resolve the per-experiment structured-treatments DB
            # (where bin/treatments_to_json.py writes JSON-annotated
            # docs).  Per-experiment field fallback chain via
            # resolve_treatments_structured_db:
            # treatments_structured → treatments_full → taxa_full
            # → settings.VOCAB_TREE_DB → "skol_treatments_full_dev".
            _, exp = get_user_experiment(request)
            default_full_db = getattr(
                settings, 'VOCAB_TREE_DB', 'skol_treatments_full_dev',
            )
            classifier_db = resolve_treatments_structured_db(
                exp, default_full_db,
            )
            classifier = TreatmentsJSONClassifier(
                couchdb_url=settings.COUCHDB_URL,
                database=classifier_db,
                username=settings.COUCHDB_USERNAME,
                password=settings.COUCHDB_PASSWORD,
                max_depth=max_depth,
                min_df=min_df,
                max_df=max_df,
                verbosity=0,
            )

            stats = classifier.fit(treatment_ids=treatment_ids, test_size=0.0)
            importances = classifier.get_feature_importances(top_n=top_n)
            tree_json = classifier.tree_to_json(max_depth=max_depth)

            features = [
                {
                    'name': name,
                    'importance': float(importance),
                    # Convert key=value to "key value" with _ replaced by spaces
                    'display_text': name.replace('=', ' ').replace('_', ' '),
                }
                for name, importance in importances
            ]

            return Response({
                'features': features,
                'metadata': {
                    'n_classes': stats['n_classes'],
                    'n_features': stats['n_features'],
                    'tree_depth': stats['tree_depth'],
                    'treatments_count': len(treatment_ids),
                },
                'tree_json': tree_json,
            })

        except ValueError as e:
            logger.warning(f"JSON classifier validation error: {e}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
        except Exception as e:
            logger.error(f"JSON classifier error: {e}\n{traceback.format_exc()}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


def parse_span(span):
    """
    Parse a span that may be stored as either a dict or an array.

    Array format (from Spark StructType serialization):
      [paragraph_number, start_line, end_line, start_char, end_char,
       pdf_page, pdf_label, empirical_page]

    Returns a dict with named fields.
    """
    if isinstance(span, dict):
        return span
    elif isinstance(span, (list, tuple)) and len(span) >= 5:
        return {
            'paragraph_number': span[0],
            'start_line': span[1],
            'end_line': span[2],
            'start_char': span[3],
            'end_char': span[4],
            'pdf_page': span[5] if len(span) > 5 else None,
            'pdf_label': span[6] if len(span) > 6 else None,
            'empirical_page': span[7] if len(span) > 7 else None,
        }
    else:
        # Unknown format, return empty dict
        return {}


def _collect_ann_db_candidates(
    taxa_doc, ingest_db, treatments_db, auth, couchdb_url,
):
    """Build the priority-ordered list of databases to probe for the .ann
    attachment that underlies a taxa document's spans.

    Order:
      1. ``taxa_doc['annotations_db']`` if the extractor recorded it.
      2. ``ingest_db`` — legacy behaviour from the pre-experiment era when
         .ann attachments lived next to the source text.
      3. ``databases.annotations`` on the skol_experiments document whose
         ``databases.treatments`` equals ``treatments_db``.  This is how the
         taxpub_v1 family of experiments stores .ann files in a separate
         ``skol_exp_*_ann`` database, while the treatments DB only holds
         the structured per-treatment records.

    Duplicates are removed while preserving first-seen order.  A failed
    experiment lookup is swallowed and we fall back to the legacy
    candidates — the caller will report a clear "not found" error if all
    probes 404.
    """
    candidates = []

    def _add(name):
        if name and name not in candidates:
            candidates.append(name)

    _add(taxa_doc.get('annotations_db'))
    _add(ingest_db)

    try:
        find_url = f"{couchdb_url}/skol_experiments/_find"
        resp = requests.post(
            find_url,
            json={
                'selector': {'databases.treatments': treatments_db},
                'limit': 1,
            },
            auth=auth,
            timeout=10,
        )
        if resp.status_code == 200:
            for doc in resp.json().get('docs') or []:
                _add((doc.get('databases') or {}).get('annotations'))
    except requests.exceptions.RequestException:
        pass

    return candidates


# ---------------------------------------------------------------------------
# Result-splitting tools (docs/plans/result-splitting-features.md, F2):
# Structured Splits and Text Splits.  Scoring is F1's
# (treatments_classifier/result_splits.py).
# ---------------------------------------------------------------------------

SPLITS_DEFAULT_TOP_N = 30


def _fetch_result_docs(db_name, ids):
    """The documents with these ids from ``db_name``, in one
    ``_all_docs`` request, in the order given; ids not found are left
    out."""
    auth = HTTPBasicAuth(settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD)
    url = f"{settings.COUCHDB_URL}/{db_name}/_all_docs?include_docs=true"
    resp = requests.post(url, json={'keys': list(ids)}, auth=auth, timeout=30)
    resp.raise_for_status()
    return [row['doc'] for row in resp.json().get('rows', [])
            if isinstance(row.get('doc'), dict)]


def _splits_request(request):
    """``(treatment_ids, top_n)`` from the body, or a 400 Response."""
    treatment_ids = request.data.get('treatment_ids')
    if not treatment_ids or not isinstance(treatment_ids, list):
        return None, Response(
            {'error': 'treatment_ids must be a non-empty list'},
            status=status.HTTP_400_BAD_REQUEST)
    top_n = request.data.get('top_n', SPLITS_DEFAULT_TOP_N)
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        return None, Response(
            {'error': 'top_n must be a positive integer'},
            status=status.HTTP_400_BAD_REQUEST)
    return (treatment_ids, top_n), None


def _skol_path():
    """Put the repo root on the path for the scoring modules."""
    import sys
    if settings.SKOL_ROOT_PATH not in sys.path:
        sys.path.insert(0, settings.SKOL_ROOT_PATH)


class StructuredSplitsView(APIView):
    """POST /api/features/structured/ — how each part, attribute and
    value of the results' structured descriptions splits them.

    Body: ``{treatment_ids: [...], top_n: 30}``.  Each result's
    ``json_canonical`` is used when it is fresh against the experiment's
    ``vocab_canonical`` pin, else its ``json_annotated``.  Response: F1's
    ``{n_results, parts}`` plus ``canonical_version`` (the pin),
    ``n_missing`` (ids not found) and ``n_fallback``.
    """

    def post(self, request):
        parsed, error = _splits_request(request)
        if error is not None:
            return error
        treatment_ids, top_n = parsed
        try:
            _skol_path()
            from treatments_classifier.result_splits import score_structured
            from treatments_to_structured.vocab_canonical import (
                is_fresh, parse_annotated)

            _, exp = get_user_experiment(request)
            db_name = resolve_treatments_structured_db(
                exp, getattr(settings, 'VOCAB_TREE_DB',
                             'skol_treatments_full_dev'))
            pin = (exp or {}).get('vocab_canonical') or None
            docs = _fetch_result_docs(db_name, treatment_ids)
            structures = []
            fallback = 0
            for doc in docs:
                if pin and is_fresh(doc, pin) and isinstance(
                        doc.get('json_canonical'), dict):
                    structures.append(doc['json_canonical'])
                else:
                    fallback += 1
                    structures.append(parse_annotated(doc) or {})
            result = score_structured(structures, top_n=top_n)
            result.update({
                'canonical_version': pin,
                'n_missing': len(treatment_ids) - len(docs),
                'n_fallback': fallback,
            })
            return Response(result)
        except Exception as e:
            logger.error(f"Structured splits error: {e}\n"
                         f"{traceback.format_exc()}")
            return Response({'error': str(e)},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class TextSplitsView(APIView):
    """POST /api/features/text/ — how each word and word pair of the
    results' descriptions splits them.

    Body: ``{treatment_ids: [...], top_n: 30}``.  Response: F1's
    ``{n_results, features}`` plus ``n_missing`` (ids not found).
    """

    def post(self, request):
        parsed, error = _splits_request(request)
        if error is not None:
            return error
        treatment_ids, top_n = parsed
        try:
            _skol_path()
            from treatments_classifier.result_splits import score_text

            _, exp = get_user_experiment(request)
            db_name = resolve_treatments_prose_db(
                exp, getattr(settings, 'TREATMENTS_DB_NAME',
                             'skol_treatments_dev'))
            docs = _fetch_result_docs(db_name, treatment_ids)
            result = score_text(
                [str(doc.get('description') or '') for doc in docs],
                top_n=top_n)
            result['n_missing'] = len(treatment_ids) - len(docs)
            return Response(result)
        except Exception as e:
            logger.error(f"Text splits error: {e}\n{traceback.format_exc()}")
            return Response({'error': str(e)},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)

class SourceContextView(APIView):
    """
    Retrieve windowed source text with highlight markers for the Source Context Viewer.

    Shows all spans for a field in a single window, from the start of the first span
    to the end of the last span, with all spans highlighted.

    GET /api/treatments/<treatment_id>/context/
    Query params:
      - field: section name — one of: nomenclature, description, diagnosis,
               etymology, distribution, materials_examined, type_designation,
               biology, notes, figure_caption  (default: 'description')
      - context_chars: characters of context before/after span range (default: 500)
      - treatments_db: database name (default: 'skol_taxa_dev')

    Response:
      {
        "source_text": "...text with <mark>highlighted</mark> regions...",
        "total_spans": 2,
        "pdf_page": 35,
        "pdf_label": "35",
        "empirical_page": "127"
      }
    """

    def get(self, request, treatment_id):
        collection_id = request.GET.get('collection_id')
        collection = None
        if collection_id:
            try:
                collection = Collection.objects.get(collection_id=collection_id)
            except Collection.DoesNotExist:
                pass
        UsageEvent.objects.create(
            user=request.user if request.user.is_authenticated else None,
            collection=collection,
            event_type='source_context_viewed',
            payload={'treatment_id': treatment_id},
        )
        try:
            # Parse query parameters
            field = request.GET.get('field', 'description')
            context_chars = int(request.GET.get('context_chars', 500))

            # Resolve taxa DB from user's experiment via the canonical
            # ``databases.treatments_prose`` field (see the resolver
            # above for the post-2026-06-10 cleanup rationale).
            treatments_db = request.GET.get('treatments_db')
            if not treatments_db:
                _, exp = get_user_experiment(request)
                treatments_db = resolve_treatments_prose_db(
                    exp, 'skol_treatments_dev',
                )

            _VALID_FIELDS = frozenset({
                'nomenclature', 'description', 'diagnosis', 'etymology',
                'distribution', 'materials_examined', 'type_designation',
                'biology', 'notes', 'figure_caption',
            })
            if field not in _VALID_FIELDS:
                return Response(
                    {'error': (
                        f'Invalid field: {field}. Must be one of: '
                        + ', '.join(sorted(_VALID_FIELDS))
                    )},
                    status=status.HTTP_400_BAD_REQUEST
                )

            # Build CouchDB URL
            couchdb_url = settings.COUCHDB_URL
            auth = HTTPBasicAuth(settings.COUCHDB_USERNAME, settings.COUCHDB_PASSWORD)

            # Fetch the taxa document
            taxa_url = f"{couchdb_url}/{treatments_db}/{treatment_id}"
            taxa_response = requests.get(taxa_url, auth=auth, timeout=30)

            # Check migration mapping for old->new ID
            if taxa_response.status_code == 404:
                new_id = _resolve_migrated_taxa_id(treatment_id, auth)
                if new_id:
                    taxa_url = f"{couchdb_url}/{treatments_db}/{new_id}"
                    taxa_response = requests.get(taxa_url, auth=auth, timeout=30)
                    if taxa_response.status_code == 200:
                        treatment_id = new_id

            if taxa_response.status_code == 404:
                return Response(
                    {'error': f'Taxa document not found: {treatment_id}'},
                    status=status.HTTP_404_NOT_FOUND
                )

            taxa_response.raise_for_status()
            taxa_doc = taxa_response.json()

            # Get spans for the requested field
            spans_key = f'{field}_spans'
            raw_spans = taxa_doc.get(spans_key, [])

            if not raw_spans:
                return Response(
                    {'error': f'No {field} spans found in taxa document'},
                    status=status.HTTP_404_NOT_FOUND
                )

            # Parse all spans
            spans = [parse_span(s) for s in raw_spans]

            # Get ingest information
            ingest = taxa_doc.get('ingest') or {}
            ingest_db = ingest.get('db_name') or 'skol_dev'
            ingest_doc_id = ingest.get('_id')

            if not ingest_doc_id:
                return Response(
                    {'error': 'Taxa document does not have ingest._id information'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            # .ann files may live in several databases depending on when
            # the taxa doc was extracted and which experiment owns it.
            # _collect_ann_db_candidates() returns the probe order:
            # explicit annotations_db on the doc → ingest_db (legacy) →
            # the experiment's databases.annotations.
            #
            # New code should prefer span_resolver.resolve_span(), which
            # is stricter: it requires annotations_db and refuses to fall
            # back to ingest.db_name, and it verifies the span's `head`
            # fingerprint.  This view keeps the probe order because it
            # must serve older taxa docs that predate annotations_db,
            # which the stricter resolver rejects by design.  See
            # docs/couchdbs.md, "Where span offsets point".
            ann_db_candidates = _collect_ann_db_candidates(
                taxa_doc=taxa_doc,
                ingest_db=ingest_db,
                treatments_db=treatments_db,
                auth=auth,
                couchdb_url=couchdb_url,
            )

            stored_attachment = taxa_doc.get('attachment_name')
            attachment_names = [stored_attachment] if stored_attachment else []
            for fallback in ('article.pdf.ann', 'article.txt.ann'):
                if fallback not in attachment_names:
                    attachment_names.append(fallback)

            text_response = None
            attachment_name = None
            for candidate_db in ann_db_candidates:
                for ann_name in attachment_names:
                    attachment_url = (
                        f"{couchdb_url}/{candidate_db}"
                        f"/{ingest_doc_id}/{ann_name}"
                    )
                    text_response = requests.get(
                        attachment_url, auth=auth, timeout=60
                    )
                    if text_response.status_code == 200:
                        attachment_name = ann_name
                        break
                if attachment_name is not None:
                    break

            if attachment_name is None:
                probed = ', '.join(ann_db_candidates) or '<none>'
                return Response(
                    {
                        'error': (
                            f'No .ann file found for document'
                            f' {ingest_doc_id} in any of: {probed}'
                        )
                    },
                    status=status.HTTP_404_NOT_FOUND
                )

            text_response.raise_for_status()
            article_text = text_response.text

            # Find the overall range: from start of first span to end of last span
            first_span_start = min(s.get('start_char', 0) for s in spans)
            last_span_end = max(s.get('end_char', len(article_text)) for s in spans)

            # Calculate window boundaries with context
            window_start = max(0, first_span_start - context_chars)
            window_end = min(len(article_text), last_span_end + context_chars)

            # Extract the window text
            window_text = article_text[window_start:window_end]

            # Build list of highlight regions (relative to window)
            # Sort spans by start_char to process in order
            sorted_spans = sorted(spans, key=lambda s: s.get('start_char', 0))

            # Insert highlight markers for all spans
            # Work backwards to avoid offset issues when inserting tags
            highlights = []
            for span in sorted_spans:
                start = span.get('start_char', 0) - window_start
                end = span.get('end_char', 0) - window_start
                # Clamp to window boundaries
                start = max(0, min(start, len(window_text)))
                end = max(0, min(end, len(window_text)))
                if start < end:
                    highlights.append((start, end))

            # Merge overlapping highlights
            merged_highlights = []
            for start, end in highlights:
                if merged_highlights and start <= merged_highlights[-1][1]:
                    # Overlapping or adjacent - merge
                    merged_highlights[-1] = (
                        merged_highlights[-1][0],
                        max(end, merged_highlights[-1][1]))
                else:
                    merged_highlights.append((start, end))

            # Insert <mark> tags working backwards to preserve offsets
            mark_open = f'<mark class="section-{field}">'
            highlighted_text = window_text
            for start, end in reversed(merged_highlights):
                highlighted_text = (
                    highlighted_text[:start]
                    + mark_open
                    + highlighted_text[start:end]
                    + '</mark>'
                    + highlighted_text[end:]
                )

            # Get metadata from first span (for page info)
            first_span = spans[0]

            return Response({
                'source_text': highlighted_text,
                'total_spans': len(spans),
                'pdf_page': first_span.get('pdf_page'),
                'pdf_label': first_span.get('pdf_label'),
                'empirical_page': first_span.get('empirical_page'),
            })

        except requests.exceptions.RequestException as e:
            logger.error(f"CouchDB request failed for taxa {treatment_id} context: {e}")
            return Response(
                {'error': f'Failed to fetch context: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        except Exception as e:
            logger.error(f"Source context error: {e}\n{traceback.format_exc()}")
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class UserSettingsView(APIView):
    """
    GET/PUT user settings for search and embargo preferences.

    GET /api/user-settings/
    Returns the user's settings or creates defaults if none exist.
    Includes ``default_project_slugs`` list (format: ``username/slug``).

    PUT /api/user-settings/
    Updates user settings (partial update supported).
    To update default projects include ``default_project_slugs`` as a list
    of ``username/slug`` strings.  Invalid or unknown slugs are silently
    ignored so that a deleted project does not break the save.
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        """Get user settings."""
        from .models import UserSettings
        from .serializers import UserSettingsWithProjectsSerializer

        settings, _ = UserSettings.objects.get_or_create(user=request.user)
        serializer = UserSettingsWithProjectsSerializer(settings)
        return Response(serializer.data)

    def put(self, request):
        """Update user settings, including optional default_project_slugs."""
        from .models import UserSettings, Project
        from .serializers import UserSettingsWithProjectsSerializer

        settings, _ = UserSettings.objects.get_or_create(user=request.user)

        # Handle default_project_slugs separately (M2M, not a model field).
        slugs = request.data.pop('default_project_slugs', None)

        serializer = UserSettingsWithProjectsSerializer(
            settings, data=request.data, partial=True
        )
        if not serializer.is_valid():
            return Response(
                serializer.errors, status=status.HTTP_400_BAD_REQUEST
            )
        serializer.save()

        if slugs is not None:
            projects = []
            for ns in slugs:
                parts = str(ns).split('/', 1)
                if len(parts) == 2:
                    try:
                        p = Project.objects.get(
                            creator__username=parts[0], slug=parts[1]
                        )
                        projects.append(p)
                    except Project.DoesNotExist:
                        pass
            settings.default_projects.set(projects)

        return Response(
            UserSettingsWithProjectsSerializer(settings).data
        )


# ============================================================================
# Comment/Discussion Views
# ============================================================================

class CommentListCreateView(APIView):
    """
    GET  /api/collections/<collection_id>/comments/
    POST /api/collections/<collection_id>/comments/
    """
    permission_classes = [IsAuthenticated]

    def get(self, request, collection_id):
        from .models import Collection
        from . import comment_service

        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )
        is_admin = request.user.is_staff or request.user.is_superuser
        is_owner = collection.owner_id == request.user.id

        comments = comment_service.get_comments_for_collection(
            collection_id, include_hidden=(is_admin or is_owner)
        )

        # Sanitize deleted comments
        for c in comments:
            if c.get('deleted'):
                c['body'] = '[deleted]'
                c['author'] = {
                    'user_id': None,
                    'username': '[deleted]',
                }
                c['nomenclature'] = ''
                c['edit_history'] = []

        return Response({
            'comments': comments,
            'count': len(comments),
            'collection_id': collection_id,
            'current_user_id': request.user.id,
            'is_owner': is_owner,
            'is_admin': is_admin,
        })

    def post(self, request, collection_id):
        from .models import Collection
        from . import comment_service

        get_object_or_404(Collection, collection_id=collection_id)

        body = request.data.get('body', '').strip()
        if not body:
            return Response(
                {'error': 'Comment body is required'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        nomenclature = request.data.get('nomenclature', '')
        parent_path = request.data.get('parent_path', '')

        comment = comment_service.create_comment(
            collection_id=collection_id,
            user_id=request.user.id,
            username=request.user.username,
            body=body,
            nomenclature=nomenclature,
            parent_path=parent_path,
        )

        return Response(comment, status=status.HTTP_201_CREATED)


class CommentCountView(APIView):
    """
    GET /api/collections/<collection_id>/comments/count/

    Lightweight endpoint for badge display. No auth required.
    """

    def get(self, request, collection_id):
        from . import comment_service

        count = comment_service.get_comment_count(collection_id)
        return Response({
            'count': count,
            'collection_id': collection_id,
        })


class CommentDetailView(APIView):
    """
    PUT    /api/collections/<collection_id>/comments/<comment_id>/
    DELETE /api/collections/<collection_id>/comments/<comment_id>/
    """
    permission_classes = [IsAuthenticated]

    def put(self, request, collection_id, comment_id):
        from . import comment_service

        comment = comment_service.get_comment(comment_id)

        if comment.get('author', {}).get('user_id') != request.user.id:
            return Response(
                {'error': 'Only the author can edit this comment'},
                status=status.HTTP_403_FORBIDDEN,
            )

        body = request.data.get('body', '').strip()
        if not body:
            return Response(
                {'error': 'Comment body is required'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        nomenclature = request.data.get('nomenclature', '')

        try:
            updated = comment_service.update_comment(
                comment_id, request.user.id, body, nomenclature
            )
        except ValueError as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        return Response(updated)

    def delete(self, request, collection_id, comment_id):
        from .models import Collection
        from . import comment_service

        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )
        comment = comment_service.get_comment(comment_id)

        is_author = (
            comment.get('author', {}).get('user_id') == request.user.id
        )
        is_admin = request.user.is_staff or request.user.is_superuser
        is_owner = collection.owner_id == request.user.id

        if not (is_author or is_admin or is_owner):
            return Response(
                {'error': 'Permission denied'},
                status=status.HTTP_403_FORBIDDEN,
            )

        result = comment_service.soft_delete_comment(
            comment_id, request.user.id
        )
        return Response(result)


class CommentFlagView(APIView):
    """
    POST   /api/collections/<collection_id>/comments/<comment_id>/flag/
    DELETE /api/collections/<collection_id>/comments/<comment_id>/flag/
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id, comment_id):
        from . import comment_service

        result = comment_service.flag_comment(
            comment_id, request.user.id
        )
        return Response(result)

    def delete(self, request, collection_id, comment_id):
        from . import comment_service
        from .models import Collection

        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )
        is_admin = request.user.is_staff or request.user.is_superuser
        is_owner = collection.owner_id == request.user.id
        if not (is_admin or is_owner):
            return Response(
                {'error': 'Permission denied'},
                status=status.HTTP_403_FORBIDDEN,
            )

        result = comment_service.unflag_comment(comment_id)
        return Response(result)


class CommentHideView(APIView):
    """
    POST   /api/collections/<cid>/comments/<comment_id>/hide/
    DELETE /api/collections/<cid>/comments/<comment_id>/hide/
    """
    permission_classes = [IsAuthenticated]

    def _check_permission(self, request, collection_id):
        from .models import Collection
        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )
        is_admin = request.user.is_staff or request.user.is_superuser
        is_owner = collection.owner_id == request.user.id
        if not (is_admin or is_owner):
            return None
        return collection

    def post(self, request, collection_id, comment_id):
        from . import comment_service

        if not self._check_permission(request, collection_id):
            return Response(
                {'error': 'Permission denied'},
                status=status.HTTP_403_FORBIDDEN,
            )

        result = comment_service.hide_comment(
            comment_id, request.user.id
        )
        return Response(result)

    def delete(self, request, collection_id, comment_id):
        from . import comment_service

        if not self._check_permission(request, collection_id):
            return Response(
                {'error': 'Permission denied'},
                status=status.HTTP_403_FORBIDDEN,
            )

        result = comment_service.unhide_comment(
            comment_id, request.user.id
        )
        return Response(result)


class CommentCopyNomenclatureView(APIView):
    """
    POST /api/collections/<cid>/comments/<comment_id>/copy-nomenclature/

    Copy a comment's nomenclature to the collection's master field.
    Owner only.
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id, comment_id):
        from .models import Collection, SearchHistory
        from . import comment_service
        from .couchdb_sync import sync_collection_to_couchdb

        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )

        if collection.owner_id != request.user.id:
            return Response(
                {'error': 'Only collection owner can copy nomenclature'},
                status=status.HTTP_403_FORBIDDEN,
            )

        comment = comment_service.get_comment(comment_id)
        nomenclature = comment.get('nomenclature', '')

        if not nomenclature:
            return Response(
                {'error': 'Comment has no nomenclature'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        collection.nomenclature = nomenclature
        collection.save()

        sync_collection_to_couchdb(collection_id)

        SearchHistory.objects.create(
            collection=collection,
            event_type='nomenclature_change',
            nomenclature=nomenclature,
        )

        return Response({
            'nomenclature': nomenclature,
            'collection_id': collection_id,
        })


# ============================================================================
# Data Export
# ============================================================================


class ExportMyDataView(APIView):
    """
    GET /api/export-my-data/
    Download all user data as a ZIP file.
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        UsageEvent.objects.create(
            user=request.user,
            event_type='user_data_exported',
            payload={},
        )
        zip_buffer = export_user_data(request.user)
        response = HttpResponse(
            zip_buffer.getvalue(), content_type='application/zip'
        )
        response['Content-Disposition'] = (
            f'attachment; filename="skol-export-{request.user.username}.zip"'
        )
        return response


# ============================================================================
# Measurement Set Views
# ============================================================================

class MeasurementSetListCreateView(APIView):
    """
    GET /api/collections/<collection_id>/measurements/
    List all measurement sets for a collection.

    POST /api/collections/<collection_id>/measurements/
    Create a new measurement set (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_collection(self, collection_id):
        return get_object_or_404(Collection, collection_id=collection_id)

    def get(self, request, collection_id):
        collection = self.get_collection(collection_id)
        measurement_sets = collection.measurement_sets.all()
        serializer = MeasurementSetSerializer(measurement_sets, many=True)
        return Response({
            'measurement_sets': serializer.data,
            'count': len(serializer.data),
            'collection_id': collection_id
        })

    def post(self, request, collection_id):
        collection = self.get_collection(collection_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to add measurements to this collection'},
                status=status.HTTP_403_FORBIDDEN
            )
        serializer = MeasurementSetSerializer(data=request.data)
        if serializer.is_valid():
            try:
                measurement_set = serializer.save(collection=collection)
            except Exception as e:
                if 'unique' in str(e).lower():
                    return Response(
                        {'error': (
                            f'A measurement set for '
                            f'"{request.data.get("feature", "spores")}" '
                            f'already exists in this collection')},
                        status=status.HTTP_409_CONFLICT
                    )
                raise
            return Response(
                MeasurementSetSerializer(measurement_set).data,
                status=status.HTTP_201_CREATED
            )
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class MeasurementSetDetailView(APIView):
    """
    GET /api/collections/<collection_id>/measurements/<measurement_id>/
    Retrieve a specific measurement set.

    PUT /api/collections/<collection_id>/measurements/<measurement_id>/
    Update a measurement set (owner only).

    DELETE /api/collections/<collection_id>/measurements/<measurement_id>/
    Delete a measurement set (owner only).
    """
    permission_classes = [IsAuthenticated]

    def get_objects(self, collection_id, measurement_id):
        collection = get_object_or_404(Collection, collection_id=collection_id)
        measurement_set = get_object_or_404(
            MeasurementSet, id=measurement_id, collection=collection
        )
        return collection, measurement_set

    def get(self, request, collection_id, measurement_id):
        _, measurement_set = self.get_objects(collection_id, measurement_id)
        return Response(MeasurementSetSerializer(measurement_set).data)

    def put(self, request, collection_id, measurement_id):
        collection, measurement_set = self.get_objects(collection_id, measurement_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to update this measurement set'},
                status=status.HTTP_403_FORBIDDEN
            )
        serializer = MeasurementSetSerializer(
            measurement_set, data=request.data, partial=True
        )
        if serializer.is_valid():
            serializer.save()
            return Response(serializer.data)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    def delete(self, request, collection_id, measurement_id):
        collection, measurement_set = self.get_objects(collection_id, measurement_id)
        if collection.owner != request.user:
            return Response(
                {'error': 'You do not have permission to delete this measurement set'},
                status=status.HTTP_403_FORBIDDEN
            )
        measurement_set.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class MeasurementUnitListView(APIView):
    """
    GET /api/measurement-units/
    List all available measurement units (admin-configured).
    """
    permission_classes = [IsAuthenticated]

    def get(self, request):
        units = MeasurementUnit.objects.values_list(
            'symbol', flat=True
        )
        return Response({'units': list(units)})


class PostInatCommentView(APIView):
    """
    POST /api/collections/<collection_id>/post-inat-comment/

    Post the collection's description (and nomenclature if present
    and not "Unknown") as a comment on the linked iNaturalist
    observation.

    Requires the user to have an iNaturalist social account connected
    with the ``write`` scope.
    """

    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id: int) -> Response:
        import requests as http_requests
        from allauth.socialaccount.models import (
            SocialAccount, SocialToken,
        )

        collection = get_object_or_404(
            Collection, collection_id=collection_id
        )
        if collection.owner != request.user:
            return Response(
                {'error': 'Only the collection owner can post comments'},
                status=status.HTTP_403_FORBIDDEN,
            )

        # Find the iNaturalist identifier on this collection
        inat_identifier = collection.external_identifiers.filter(
            identifier_type__code='inat'
        ).first()
        if not inat_identifier:
            return Response(
                {'error': 'No iNaturalist identifier on this collection'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        observation_id = inat_identifier.value

        # Build comment body from description only
        description = (collection.description or '').strip()
        if not description:
            return Response(
                {'error': 'Collection has no description to post'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        nomenclature = (collection.nomenclature or '').strip()
        if nomenclature.lower() == 'unknown':
            nomenclature = ''

        # Get the user's iNaturalist OAuth token
        try:
            social_account = SocialAccount.objects.get(
                user=request.user, provider='inaturalist'
            )
        except SocialAccount.DoesNotExist:
            return Response(
                {'error': 'No iNaturalist account connected'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        social_token = SocialToken.objects.filter(
            account=social_account
        ).first()
        if not social_token:
            return Response(
                {'error': 'No iNaturalist token found; '
                 'try reconnecting your iNaturalist account'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Exchange OAuth token for a JWT API token
        try:
            jwt_resp = http_requests.get(
                'https://www.inaturalist.org/users/api_token',
                headers={
                    'Authorization': f'Bearer {social_token.token}',
                },
                timeout=15,
            )
            jwt_resp.raise_for_status()
            api_token = jwt_resp.json()['api_token']
        except (http_requests.RequestException, KeyError) as exc:
            logger.error('Failed to get iNat API token: %s', exc)
            return Response(
                {'error': 'Failed to authenticate with iNaturalist; '
                 'try reconnecting your account'},
                status=status.HTTP_502_BAD_GATEWAY,
            )

        inat_headers = {
            'Authorization': api_token,
            'Content-Type': 'application/json',
        }

        # If nomenclature is present, look up taxon and post a
        # single identification with the description as the "body"
        # (the "Tell us why..." field).  Otherwise fall back to a
        # plain comment.
        if nomenclature:
            try:
                taxon_resp = http_requests.get(
                    'https://api.inaturalist.org/v1/taxa/autocomplete',
                    params={'q': nomenclature, 'per_page': 1},
                    timeout=15,
                )
                taxon_resp.raise_for_status()
                taxon_results = taxon_resp.json().get('results', [])
            except http_requests.RequestException as exc:
                logger.warning(
                    'Taxon lookup failed for "%s": %s',
                    nomenclature, exc,
                )
                taxon_results = []

            if taxon_results:
                taxon_id = taxon_results[0]['id']
                taxon_name = taxon_results[0].get(
                    'name', nomenclature
                )
                try:
                    id_resp = http_requests.post(
                        'https://api.inaturalist.org/v1/identifications',
                        json={
                            'identification': {
                                'observation_id': int(observation_id),
                                'taxon_id': taxon_id,
                                'body': description,
                            },
                        },
                        headers=inat_headers,
                        timeout=15,
                    )
                    id_resp.raise_for_status()
                    return Response({
                        'message':
                            'Identification posted to iNaturalist',
                        'observation_id': observation_id,
                        'identification': {
                            'taxon_id': taxon_id,
                            'taxon_name': taxon_name,
                        },
                    })
                except http_requests.RequestException as exc:
                    logger.error(
                        'Failed to post iNat identification for '
                        '"%s" on obs %s: %s',
                        nomenclature, observation_id, exc,
                    )
                    error_detail = ''
                    if (hasattr(exc, 'response')
                            and exc.response is not None):
                        error_detail = exc.response.text[:200]
                    return Response(
                        {'error': 'Identification failed: '
                         f'{error_detail or exc}'},
                        status=status.HTTP_502_BAD_GATEWAY,
                    )
            else:
                # Taxon not found — fall through to post as comment
                logger.info(
                    'No taxon found for "%s"; posting as comment',
                    nomenclature,
                )

        # Post as a plain comment (no nomenclature, or taxon not found)
        try:
            comment_resp = http_requests.post(
                'https://api.inaturalist.org/v1/comments',
                json={
                    'comment': {
                        'parent_type': 'Observation',
                        'parent_id': int(observation_id),
                        'body': description,
                    },
                },
                headers=inat_headers,
                timeout=15,
            )
            comment_resp.raise_for_status()
        except http_requests.RequestException as exc:
            logger.error(
                'Failed to post iNat comment on obs %s: %s',
                observation_id, exc,
            )
            error_detail = ''
            if hasattr(exc, 'response') and exc.response is not None:
                error_detail = exc.response.text[:200]
            return Response(
                {'error': f'iNaturalist API error: {error_detail or exc}'},
                status=status.HTTP_502_BAD_GATEWAY,
            )

        result: dict = {
            'message': 'Comment posted to iNaturalist',
            'observation_id': observation_id,
        }
        if nomenclature:
            result['identification'] = {
                'warning': f'No taxon found for "{nomenclature}"; '
                'posted as comment instead',
            }
        return Response(result)


# ============================================================================
# Project Views
# ============================================================================

class ProjectListCreateView(APIView):
    """
    GET  /api/projects/          — list all projects (public, supports ?q=)
    POST /api/projects/          — create a new project (auth required)
    """

    def get_permissions(self):
        if self.request.method == 'POST':
            return [IsAuthenticated()]
        return [AllowAny()]

    def get(self, request):
        from .models import Project
        from .serializers import ProjectSerializer

        qs = Project.objects.select_related('creator').all()
        q = request.query_params.get('q', '').strip()
        if q:
            qs = qs.filter(
                models.Q(name__icontains=q) |
                models.Q(creator__username__icontains=q)
            )
        collection_id = request.query_params.get('collection_id', '').strip()
        if collection_id:
            from .models import CollectionProject
            project_ids = CollectionProject.objects.filter(
                collection__collection_id=collection_id
            ).values_list('project_id', flat=True)
            qs = qs.filter(id__in=project_ids)
        serializer = ProjectSerializer(qs, many=True)
        return Response({
            'projects': serializer.data,
            'count': qs.count(),
        })

    def post(self, request):
        from .serializers import ProjectCreateSerializer, ProjectSerializer

        serializer = ProjectCreateSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                serializer.errors, status=status.HTTP_400_BAD_REQUEST
            )
        project = serializer.save(creator=request.user)
        return Response(
            ProjectSerializer(project).data,
            status=status.HTTP_201_CREATED,
        )


class ProjectDetailView(APIView):
    """
    GET   /api/projects/<username>/<slug>/
          Retrieve a project and its current collection memberships.

    PATCH /api/projects/<username>/<slug>/
          Update mutable text fields (``notes``, ``description``).
          Requires authentication.  Ignores unknown fields.
    """

    def get_permissions(self):
        if self.request.method == 'PATCH':
            return [IsAuthenticated()]
        return [AllowAny()]

    def get(self, request, username, slug):
        from .models import Project
        from .serializers import (
            ProjectSerializer,
            CollectionProjectSerializer,
            ProjectNotesLogSerializer,
        )

        project = get_object_or_404(
            Project.objects.select_related('creator'),
            creator__username=username,
            slug=slug,
        )
        data = ProjectSerializer(project).data
        memberships = project.collection_projects.select_related(
            'collection', 'added_by'
        ).all()
        data['memberships'] = CollectionProjectSerializer(
            memberships, many=True
        ).data
        notes_log = project.notes_log.select_related('changed_by').all()
        data['notes_log'] = ProjectNotesLogSerializer(
            notes_log, many=True
        ).data
        return Response(data)

    def patch(self, request, username, slug):
        import difflib
        from .models import Project, ProjectNotesLog
        from .serializers import ProjectSerializer

        project = get_object_or_404(
            Project.objects.select_related('creator'),
            creator__username=username,
            slug=slug,
        )
        _PATCHABLE = {'notes', 'description'}
        update_fields = list(_PATCHABLE & set(request.data.keys()))
        if not update_fields:
            return Response(ProjectSerializer(project).data)

        # Capture old notes before mutating, to compute diff.
        old_notes: str = project.notes

        for field in update_fields:
            setattr(project, field, request.data[field])
        project.save(update_fields=update_fields)

        # Write audit log entry if notes changed.
        if 'notes' in update_fields:
            new_notes: str = project.notes
            if old_notes != new_notes:
                diff = ''.join(difflib.unified_diff(
                    old_notes.splitlines(keepends=True),
                    new_notes.splitlines(keepends=True),
                    fromfile='notes (before)',
                    tofile='notes (after)',
                ))
                ProjectNotesLog.objects.create(
                    project=project,
                    changed_by=request.user,
                    diff=diff,
                )

        return Response(ProjectSerializer(project).data)


class ProjectCollectionMembershipView(APIView):
    """
    POST   /api/projects/<username>/<slug>/collections/<collection_id>/
           Add a collection to a project.

    DELETE /api/projects/<username>/<slug>/collections/<collection_id>/
           Remove a collection from a project (creates audit log).
    """

    permission_classes = [IsAuthenticated]

    def _get_project(self, username, slug):
        from .models import Project
        return get_object_or_404(
            Project.objects.select_related('creator'),
            creator__username=username,
            slug=slug,
        )

    def post(self, request, username, slug, collection_id):
        from .models import Collection, CollectionProject

        project = self._get_project(username, slug)
        collection = get_object_or_404(Collection, collection_id=collection_id)

        cp, created = CollectionProject.objects.get_or_create(
            collection=collection,
            project=project,
            defaults={'added_by': request.user},
        )
        if created:
            return Response(
                {
                    'detail': 'Collection added to project.',
                    'added_by': request.user.username,
                },
                status=status.HTTP_201_CREATED,
            )
        return Response(
            {'detail': 'Collection is already a member of this project.'},
            status=status.HTTP_200_OK,
        )

    def delete(self, request, username, slug, collection_id):
        from .models import Collection, CollectionProject, CollectionProjectRemoval

        project = self._get_project(username, slug)
        collection = get_object_or_404(Collection, collection_id=collection_id)

        try:
            cp = CollectionProject.objects.get(
                collection=collection, project=project
            )
        except CollectionProject.DoesNotExist:
            return Response(
                {'detail': 'Collection is not a member of this project.'},
                status=status.HTTP_404_NOT_FOUND,
            )

        CollectionProjectRemoval.objects.create(
            collection=collection,
            project=project,
            removed_by=request.user,
            original_added_by=cp.added_by,
            original_added_at=cp.added_at,
        )
        cp.delete()
        return Response(
            {'detail': 'Collection removed from project.'},
            status=status.HTTP_200_OK,
        )


class ProjectExportView(APIView):
    """
    GET /api/projects/<username>/<slug>/export/
    Export a project as a ZIP of JSON files.
    """

    permission_classes = [IsAuthenticated]

    def get(self, request, username, slug):
        from .models import Project
        from .export_service import export_project_data

        project = get_object_or_404(
            Project.objects.select_related('creator'),
            creator__username=username,
            slug=slug,
        )
        UsageEvent.objects.create(
            user=request.user,
            event_type='project_exported',
            payload={'namespaced_slug': f'{username}/{slug}'},
        )
        zip_buffer = export_project_data(project)
        filename = f"skol-project-{username}-{slug}.zip"
        response = HttpResponse(
            zip_buffer.getvalue(), content_type='application/zip'
        )
        response['Content-Disposition'] = (
            f'attachment; filename="{filename}"'
        )
        return response


class DescriptionAddView(APIView):
    """
    POST /api/collections/<collection_id>/description-add/

    Log a description_add UsageEvent when a user clicks "Add to Description"
    in any of the four feature-selection tabs.

    Request body::

        {
            "text":   "<text that was appended to the description>",
            "source": "vocabulary|text-features|json-features|metrics"
        }

    ``source`` defaults to ``"unknown"`` if omitted.
    """

    permission_classes = [IsAuthenticated]

    def post(self, request, collection_id: int):
        collection = get_object_or_404(Collection, collection_id=collection_id)

        text = request.data.get('text')
        if not text:
            return Response(
                {'detail': "'text' is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        source = request.data.get('source', 'unknown')

        UsageEvent.objects.create(
            user=request.user,
            collection=collection,
            event_type='description_add',
            payload={'text': text, 'source': source},
        )
        return Response(status=status.HTTP_201_CREATED)


class ImportView(APIView):
    """
    POST /api/import/

    Accept a SKOL export ZIP and import its contents.  The ZIP type is
    detected automatically:

    * ``project.json`` present → project import
    * ``user.json`` present    → user-data import (not yet supported)
    * Neither                  → 400 Unknown format

    Multipart form field: ``file`` (the ZIP).

    Response (project import)::

        {
            "type": "project",
            "project_name": "My Project",
            "namespaced_slug": "jsmith/my-project",
            "project_url": "/projects/jsmith/my-project/",
            "collections_imported": 3,
            "collections_linked": 1
        }
    """

    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser]

    def post(self, request):
        import io

        uploaded = request.FILES.get('file')
        if not uploaded:
            return Response(
                {'detail': 'No file provided.  Send a ZIP as form field "file".'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        raw = uploaded.read()
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            return Response(
                {'detail': 'Uploaded file is not a valid ZIP archive.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        names = set(zf.namelist())

        if 'project.json' in names:
            return self._import_project(request, zf)

        if 'user.json' in names:
            return Response(
                {'detail': 'User-data exports are not yet importable.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        return Response(
            {
                'detail': (
                    'Unknown export format: ZIP must contain project.json '
                    '(project export) or user.json (user-data export).'
                )
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    # ------------------------------------------------------------------
    # Project import
    # ------------------------------------------------------------------

    def _import_project(self, request, zf: 'zipfile.ZipFile'):
        from django.contrib.auth.models import User as DjangoUser
        from .models import Project, CollectionProject

        project_data = json.loads(zf.read('project.json'))

        # Resolve creator: use original if they exist, else importing user.
        creator_username = project_data.get('creator_username', '')
        try:
            creator = DjangoUser.objects.get(username=creator_username)
        except DjangoUser.DoesNotExist:
            creator = request.user

        # Upsert: if the same creator/slug already exists, update it.
        slug = project_data.get('slug') or Project.generate_slug(
            project_data['name']
        )
        project, _ = Project.objects.update_or_create(
            creator=creator,
            slug=slug,
            defaults={
                'name': project_data['name'],
                'description': project_data.get('description', ''),
                'notes': project_data.get('notes', ''),
            },
        )

        # Import / update collections.
        membership_ids = {
            m['collection_id']
            for m in project_data.get('current_memberships', [])
        }
        created = 0
        updated = 0

        for cid in membership_ids:
            coll, was_created = self._upsert_collection(
                request, zf, cid, creator_username
            )
            if coll is None:
                continue
            if was_created:
                created += 1
            else:
                updated += 1

            CollectionProject.objects.get_or_create(
                collection=coll,
                project=project,
                defaults={'added_by': request.user},
            )

        project_url = (
            f'{request.META.get("SCRIPT_NAME", "")}'
            f'/projects/{creator.username}/{slug}/'
        )
        return Response({
            'type': 'project',
            'project_name': project.name,
            'namespaced_slug': f'{creator.username}/{slug}',
            'project_url': project_url,
            'collections_created': created,
            'collections_updated': updated,
        })

    def _upsert_collection(
        self,
        request,
        zf: 'zipfile.ZipFile',
        collection_id: int,
        original_creator_username: str,
    ):
        """
        Create or update a Collection from the ZIP's collections/<id>.json.

        Returns (collection, created) tuple, or (None, False) if no data found.
        """
        import json
        from django.contrib.auth.models import User as DjangoUser
        from .models import Collection

        path = f'collections/{collection_id}.json'
        if path not in set(zf.namelist()):
            # No ZIP data: try to fetch existing record so it can be linked.
            try:
                return Collection.objects.get(collection_id=collection_id), False
            except Collection.DoesNotExist:
                return None, False

        coll_data = json.loads(zf.read(path))

        # Use original owner if they exist on this instance.
        try:
            owner = DjangoUser.objects.get(username=original_creator_username)
        except DjangoUser.DoesNotExist:
            owner = request.user

        fields = {
            'owner': owner,
            'name': coll_data.get('name', f'Collection {collection_id}'),
            'description': coll_data.get('description', ''),
            'notes': coll_data.get('notes', ''),
            'nomenclature': coll_data.get('nomenclature', ''),
        }
        coll, created = Collection.objects.update_or_create(
            collection_id=collection_id,
            defaults=fields,
        )
        return coll, created
