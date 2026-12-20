#!/usr/bin/env python3
"""
Main entry point for ingesting data into CouchDB.

This module provides a command-line interface for ingesting data from
various sources using different ingestor implementations.

Examples:
    # Ingest from a specific publication
    python ingest.py --publication mycotaxon

    # Preview what would be ingested without saving
    python ingest.py --publication buller-bhl --dry-run

    # Ingest at most 10 items
    python ingest.py --publication mycotaxon --limit 10

    # Skip items that already exist in the database
    python ingest.py --publication mycotaxon --skip-existing
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.robotparser import RobotFileParser

# Add parent directory to path for direct script execution
if __name__ == '__main__' and __package__ is None:
    parent_dir = str(Path(__file__).resolve().parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    # Also add bin directory for env_config and sibling module imports
    bin_dir = str(Path(__file__).resolve().parent)
    if bin_dir not in sys.path:
        sys.path.insert(0, bin_dir)


from env_config import get_env_config
import couchdb
from skol_share import share_file

# Support both direct execution and module execution
try:
    from .ascomycete_org import AscomyceteOrgIngestor
    from .bhl import BhlIngestor
    from .user_agent import skol_user_agent
    from .static_sources import StaticSourceState
    from .licenses import POLICY_FILE as LICENSE_POLICY_FILE
    from .crossref import CrossrefIngestor
    from .ingenta import IngentaIngestor
    from .internet_archive import InternetArchiveIngestor
    from .local_ingenta import LocalIngentaIngestor
    from .local_mykoweb import LocalMykowebJournalsIngestor
    from .local_mykoweb_literature import LocalMykowebLiteratureIngestor
    from .mdpi import MdpiIngestor
    from .medwin_publishers import MedwinPublishersIngestor
    from .mycosphere import MycosphereIngestor
    from .naturalis import NaturalisIngestor
    from .openlibrary import OpenLibraryIngestor
    from .pensoft import PensoftIngestor
    from .pmc import PmcIngestor
    from .taylor_francis import TaylorFrancisIngestor
    from .publications import PublicationRegistry
except ImportError:
    from ingestors.ascomycete_org import AscomyceteOrgIngestor
    from ingestors.bhl import BhlIngestor
    from ingestors.user_agent import skol_user_agent
    from ingestors.static_sources import StaticSourceState
    from ingestors.licenses import POLICY_FILE as LICENSE_POLICY_FILE
    from ingestors.crossref import CrossrefIngestor
    from ingestors.ingenta import IngentaIngestor
    from ingestors.internet_archive import InternetArchiveIngestor
    from ingestors.local_ingenta import LocalIngentaIngestor
    from ingestors.local_mykoweb import LocalMykowebJournalsIngestor
    from ingestors.local_mykoweb_literature import LocalMykowebLiteratureIngestor
    from ingestors.mdpi import MdpiIngestor
    from ingestors.medwin_publishers import MedwinPublishersIngestor
    from ingestors.mycosphere import MycosphereIngestor
    from ingestors.naturalis import NaturalisIngestor
    from ingestors.openlibrary import OpenLibraryIngestor
    from ingestors.pensoft import PensoftIngestor
    from ingestors.pmc import PmcIngestor
    from ingestors.taylor_francis import TaylorFrancisIngestor
    from ingestors.publications import PublicationRegistry


# Registry mapping ingestor class names to actual classes
INGESTOR_CLASSES = {
    'BhlIngestor': BhlIngestor,
    'CrossrefIngestor': CrossrefIngestor,
    'IngentaIngestor': IngentaIngestor,
    'InternetArchiveIngestor': InternetArchiveIngestor,
    'LocalIngentaIngestor': LocalIngentaIngestor,
    'LocalMykowebJournalsIngestor': LocalMykowebJournalsIngestor,
    'LocalMykowebLiteratureIngestor': LocalMykowebLiteratureIngestor,
    'MdpiIngestor': MdpiIngestor,
    'MedwinPublishersIngestor': MedwinPublishersIngestor,
    'MycosphereIngestor': MycosphereIngestor,
    'NaturalisIngestor': NaturalisIngestor,
    'AscomyceteOrgIngestor': AscomyceteOrgIngestor,
    'OpenLibraryIngestor': OpenLibraryIngestor,
    'PensoftIngestor': PensoftIngestor,
    'PmcIngestor': PmcIngestor,
    'TaylorFrancisIngestor': TaylorFrancisIngestor,
}


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser.

    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description='Ingest data from web sources into CouchDB',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Verbosity levels:
  0 - Silent (no output)
  1 - Warnings only (robot denials, errors)
  2 - Normal (default: skip and add messages)
  3 - Verbose (includes URLs and separators)

Examples:
  # Ingest from a specific publication source
  %(prog)s --publication mycotaxon
  %(prog)s --publication studies-in-mycology
  %(prog)s --publication ingenta-local

  # Ingest from all predefined sources
  %(prog)s --all

  # Ingest from custom RSS feed
  %(prog)s --source ingenta --rss https://api.ingentaconnect.com/content/mtax/mt?format=rss

  # Ingest from custom local directory
  %(prog)s --source ingenta --local /data/skol/www/www.ingentaconnect.com

  # With credentials from environment variables
  export COUCHDB_URL=http://myserver:5984
  export COUCHDB_DATABASE=mycobank
  export COUCHDB_USER=myuser
  export COUCHDB_PASSWORD=mypass
  %(prog)s --all

  # Silent mode
  %(prog)s --publication mycotaxon --verbosity 0

  # Verbose mode
  %(prog)s --all -v 3

  # Preview without saving (dry run)
  %(prog)s --publication buller-bhl --dry-run

  # Limit number of items
  %(prog)s --publication mycotaxon --limit 10

  # Skip existing documents
  %(prog)s --publication mycotaxon --skip-existing

Work Control Options:
  --dry-run             Preview what would be ingested without saving
  --skip-existing       Skip documents that already exist in CouchDB
  --limit N             Process at most N items

Environment Variables for Work Control:
  DRY_RUN=1             Same as --dry-run
  SKIP_EXISTING=1       Same as --skip-existing
  LIMIT=N               Same as --limit N
        """
    )

    # CouchDB connection arguments
    parser.add_argument(
        '--couchdb-url',
        type=str,
        default=os.environ.get('COUCHDB_URL', 'http://localhost:5984'),
        help='CouchDB server URL (default: $COUCHDB_URL or http://localhost:5984)'
    )
    parser.add_argument(
        '--couchdb-username',
        type=str,
        default=os.environ.get('COUCHDB_USER'),
        help='CouchDB username (default: $COUCHDB_USER)'
    )
    parser.add_argument(
        '--couchdb-password',
        type=str,
        default=os.environ.get('COUCHDB_PASSWORD'),
        help='CouchDB password (default: $COUCHDB_PASSWORD)'
    )
    parser.add_argument(
        '--database',
        type=str,
        default=os.environ.get('COUCHDB_DATABASE', 'skol_dev'),
        help='CouchDB database name (default: $COUCHDB_DATABASE or skol_dev)'
    )

    # Ingestor selection (only required for --rss or --local)
    parser.add_argument(
        '--source',
        type=str,
        choices=['ingenta'],
        help='Data source to ingest from (required with --rss or --local)'
    )

    # Ingestion mode (mutually exclusive)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        '--rss',
        type=str,
        metavar='URL',
        help='RSS feed URL to ingest from'
    )
    mode_group.add_argument(
        '--local',
        type=Path,
        metavar='DIR',
        help='Local directory containing BibTeX files'
    )
    mode_group.add_argument(
        '--publication',
        type=str,
        metavar='KEY',
        choices=PublicationRegistry.list_publications(),
        help=f'Use predefined source: {", ".join(PublicationRegistry.list_publications())}'
    )
    mode_group.add_argument(
        '--static',
        action='store_true',
        help=('Ingest every static source (not expected to grow) that '
              'this database has not finished; see '
              'ingestors/static_sources.py')
    )
    mode_group.add_argument(
        '--all',
        action='store_true',
        help='Ingest from all predefined sources'
    )
    mode_group.add_argument(
        '--list-publications',
        action='store_true',
        help='List all available publication sources and exit'
    )

    # Optional arguments
    parser.add_argument(
        '--user-agent',
        type=str,
        default=None,
        help="User agent string for HTTP requests (default: SKOL's, "
             'from ingestors/user_agent.py)'
    )
    parser.add_argument(
        '--robots-url',
        type=str,
        help='URL to robots.txt (default: source-specific)'
    )
    parser.add_argument(
        '--bibtex-pattern',
        type=str,
        default='format=bib',
        help='Filename pattern for BibTeX files (default: format=bib)'
    )
    parser.add_argument(
        '--status',
        action='store_true',
        help=('With --static: list each static source as done, failed, '
              'pending or changed in this database, and ingest nothing')
    )
    parser.add_argument(
        '--blocked',
        type=bool,
        default=False,
        help="Attempt blocked targets if set."
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=bool(os.environ.get('DRY_RUN')),
        help='Preview what would be ingested without saving (default: $DRY_RUN)'
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        default=bool(os.environ.get('SKIP_EXISTING')),
        help='Skip documents that already exist in CouchDB (default: $SKIP_EXISTING)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=int(os.environ['LIMIT']) if os.environ.get('LIMIT') else None,
        metavar='N',
        help='Process at most N items (default: $LIMIT)'
    )
    parser.add_argument(
        '--doc-id', '--doc-ids',
        type=str,
        default=None,
        dest='doc_ids',
        help='Process only specific document ID(s), comma-separated'
    )
    parser.add_argument(
        '--pmcid', '--pmcids',
        type=str,
        default=None,
        dest='pmcids',
        help='Process only specific PMC ID(s), comma-separated '
             '(e.g. 1234567 or PMC1234567)'
    )
    parser.add_argument(
        '-v', '--verbosity',
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help='Verbosity level (default: 2)'
    )
    parser.add_argument(
        '--download-pdf',
        default=None,
        action=argparse.BooleanOptionalAction,
        help='Download PDFs (default: per-source config). '
             'Use --no-download-pdf to suppress.'
    )
    parser.add_argument(
        '--download-xml',
        default=None,
        action=argparse.BooleanOptionalAction,
        help='Download XML (default: per-source config). '
             'Use --no-download-xml to suppress.'
    )
    parser.add_argument(
        '--recheck-xml',
        action='store_true',
        default=False,
        help='Retry XML download even if previously '
             'marked unavailable.'
    )
    parser.add_argument(
        '--download-text',
        default=None,
        action=argparse.BooleanOptionalAction,
        help='Download plaintext via efetch (default: per-source config). '
             'Use --no-download-text to suppress.'
    )
    parser.add_argument(
        '--recheck-text',
        action='store_true',
        default=False,
        help='Retry plaintext download even if previously '
             'marked unavailable.'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        default=False,
        help='Download again and replace attachments a record already '
             'has.  Only for ingestors that support it (Internet '
             'Archive); not with --all or --skip-existing.'
    )

    return parser


def check_force(config: Dict, force: bool, skip_existing: bool) -> None:
    """Raise ValueError when ``--force`` cannot be honoured for
    ``config``: its ingestor does not support it, or ``--skip-existing``
    asks for the opposite."""
    if not force:
        return
    if skip_existing:
        raise ValueError(
            "--force and --skip-existing ask for opposite things")
    class_name = config.get('ingestor_class')
    ingestor_class = INGESTOR_CLASSES.get(class_name or '')
    if not getattr(ingestor_class, 'SUPPORTS_FORCE', False):
        raise ValueError(
            f"{class_name} does not support --force "
            f"({config.get('name', 'this source')})")


def check_dry_run(config: Dict, dry_run: bool) -> None:
    """Raise ValueError when ``--dry-run`` cannot be honoured for
    ``config``: its ingestor would ignore it and write for real."""
    if not dry_run:
        return
    class_name = config.get('ingestor_class')
    ingestor_class = INGESTOR_CLASSES.get(class_name or '')
    if not getattr(ingestor_class, 'SUPPORTS_DRY_RUN', False):
        raise ValueError(
            f"{class_name} does not support --dry-run; it would write "
            f"for real ({config.get('name', 'this source')})")


def run_ingestion(
    db: couchdb.Database,
    config: Dict,
    user_agent: Optional[str] = None,
    robots_url: Optional[str] = None,
    verbosity: int = 2,
    dry_run: bool = False,
    skip_existing: bool = False,
    limit: Optional[int] = None,
    download_pdf: Optional[bool] = None,
    download_xml: Optional[bool] = None,
    recheck_xml: bool = False,
    download_text: Optional[bool] = None,
    recheck_text: bool = False,
    pmcids: Optional[List[str]] = None,
    force: bool = False,
) -> List[str]:
    """
    Run a single ingestion task.

    Args:
        db: CouchDB database instance
        config: Publication config from PublicationRegistry
        user_agent: User agent string
        robots_url: Custom robots.txt URL
        verbosity: Verbosity level
        dry_run: If True, preview without saving
        skip_existing: If True, skip existing documents
        limit: If set, process at most this many items
        download_pdf: Override PDF download (None = config)
        download_xml: Override XML download (None = config)
        recheck_xml: Retry XML even if marked unavailable
        download_text: Override plaintext download (None = config)
        recheck_text: Retry plaintext even if marked unavailable
        pmcids: If set, process only these source-specific IDs
        force: Download again and replace existing attachments; the
            ingestor must declare ``SUPPORTS_FORCE``
    """
    check_force(config, force, skip_existing)
    check_dry_run(config, dry_run)

    if user_agent is None:
        user_agent = skol_user_agent()

    # Set up robot parser
    source = config.get('source', 'unknown')
    robots_url_final = PublicationRegistry.get_robots_url(source, robots_url)
    if verbosity >= 3:
        print(f"Loading robots.txt from {robots_url_final}")
    robot_parser = RobotFileParser()
    robot_parser.set_url(robots_url_final)
    robot_parser.read()

    # Get the ingestor class
    ingestor_class_name = config.get('ingestor_class')
    if not ingestor_class_name:
        raise ValueError(f"No ingestor_class specified for source '{source}'")

    ingestor_class = INGESTOR_CLASSES.get(ingestor_class_name)
    if not ingestor_class:
        raise ValueError(f"Unknown ingestor class: {ingestor_class_name}")

    # Prepare constructor arguments - pass everything from config plus common params
    # Each ingestor will ignore params it doesn't need via **kwargs
    constructor_args = {
        'db': db,
        'user_agent': user_agent,
        'robot_parser': robot_parser,
        'verbosity': verbosity,
        'dry_run': dry_run,
        'skip_existing': skip_existing,
        'limit': limit,
        # Add all config values (mode, urls, paths, etc.)
        **{k: Path(v) if k in ('root', 'local_path') and isinstance(v, str) else v
           for k, v in config.items()
           if k not in ('name', 'source', 'ingestor_class')},
    }

    # Special handling for local PDF maps (for Mykoweb ingestors)
    if 'local_path_prefix' in config and 'url_prefix' in config:
        constructor_args['local_pdf_map'] = {
            config['url_prefix']: config['local_path_prefix']
        }

    # CLI overrides for download format selection
    if download_pdf is not None:
        constructor_args['download_pdf'] = download_pdf
    if download_xml is not None:
        constructor_args['download_xml'] = download_xml
    if recheck_xml:
        constructor_args['recheck_xml'] = True
    if download_text is not None:
        constructor_args['download_text'] = download_text
    if recheck_text:
        constructor_args['recheck_text'] = True
    if pmcids is not None:
        constructor_args['pmcids'] = pmcids
    if force:
        constructor_args['force'] = True

    # Create and run the ingestor
    ingestor = ingestor_class(**constructor_args)

    # Perform ingestion using polymorphic ingest() method
    ingestor.ingest()
    return list(getattr(ingestor, 'failures', []))


def run_static(
    state: Any,
    sources: Dict[str, Dict[str, Any]],
    run_one: Callable[[str, Dict[str, Any]], List[str]],
    verbosity: int = 2,
    dry_run: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> int:
    """
    Run each static source ``state`` (a ``StaticSourceState``) does not
    have as done, recording each outcome as it finishes.

    Each outcome is saved as soon as its source finishes, so an
    interrupted sweep keeps what it finished.  A source that raises is
    a failure, not the end of the sweep.  A dry run records nothing.

    Returns the number of sources that ended with failures.
    """
    pending = state.pending(sources)
    if verbosity >= 2:
        print(f"{len(pending)} of {len(sources)} static sources pending")
    failed = 0
    for key in pending:
        config = sources[key]
        try:
            failures = list(run_one(key, config))
        except Exception as e:
            failures = [_scrub(f"{key}: {type(e).__name__}: {e}")]
        if failures:
            failed += 1
            if verbosity >= 1:
                print(f"{key}: {len(failures)} failure(s)")
        if dry_run:
            continue
        state.record(key, config, failures, now())
        state.save()
    return failed


# Environment variable names whose values must never reach a log or the
# _local/static-sources record (an exception message can carry a URL
# with an API key in it).
_SECRET_SUFFIXES = ('_KEY', '_PASSWORD', '_TOKEN', '_SECRET')


def _scrub(text: str) -> str:
    """Replace the value of any secret-looking environment variable."""
    for name, value in os.environ.items():
        if value and len(value) >= 6 and name.endswith(_SECRET_SUFFIXES):
            text = text.replace(value, f'<{name}>')
    return text


def print_static_status(rows: List[Dict[str, Any]]) -> None:
    """One line per static source, then its failures indented."""
    for row in rows:
        print(f"{row['key']:40} {row['status']:8} {row['when'] or '-'}")
        for failure in row['failures']:
            print(f"    {failure}")


def static_context() -> Dict[str, Any]:
    """What a static source's "done" depends on besides its registry
    entry: the shipped licence policy, so approving a licence retries
    every static source."""
    path = share_file(LICENSE_POLICY_FILE)
    with open(path, encoding='utf-8') as handle:
        return {'license_policy': json.load(handle)}


def static_sweep(db: couchdb.Database, args: argparse.Namespace,
                 env_config: Dict[str, Any]) -> int:
    """``--static``: sweep (or with ``--status``, report) the static
    sources for ``db``.  Exit code 1 if any source failed."""
    sources = PublicationRegistry.static_sources()
    state = StaticSourceState(db, context=static_context())
    if args.status:
        print_static_status(state.rows(sources))
        return 0
    dry_run = bool(env_config.get('dry_run', False))

    def run_one(key: str, config: Dict[str, Any]) -> List[str]:
        if args.verbosity >= 2:
            print(f"\n{'=' * 60}")
            print(f"Processing: {config['name']} ({key})")
            print(f"{'=' * 60}")
        return run_ingestion(
            db=db,
            config=config,
            user_agent=args.user_agent,
            robots_url=args.robots_url,
            verbosity=args.verbosity,
            dry_run=dry_run,
            skip_existing=env_config.get('skip_existing', False),
            limit=env_config.get('limit'),
        )

    failed = run_static(state, sources, run_one,
                        verbosity=args.verbosity, dry_run=dry_run)
    return 1 if failed else 0


def list_publications() -> None:
    """Print a table of all available publication sources."""
    print("\nAvailable publication Sources:")
    print("=" * 80)
    print(f"{'B':<2} {'Key':<25} {'Name':<30} {'Type':<10} {'Details':<15}")
    print("-" * 80)

    for key, config in PublicationRegistry.get_all().items():
        source_type = config.get('mode', 'WEB').upper()
        if config.get('mode') == 'rss':
            details = config['rss_url'].split('/')[-1][:15]
        elif config.get('mode') == 'api':
            details = f"ISSN {config.get('issn', 'N/A')}"
        elif config.get('mode') == 'local':
            details = "Local files"
        else:
            details = "Web scraping"
        blocked = "*" if config.get('blocked', False) else " "
        print(f"{blocked:<2} {key:<25} {config['name']:<30} {source_type:<10} {details:<15}")

    print("=" * 80)
    print(f"\nTotal: {len(PublicationRegistry.get_all())} publication sources")
    print("\nUsage:")
    print("  Single publication:  ./main.py --publication <key>")
    print("  All publications:    ./main.py --all")
    print()


def main() -> int:
    """
    Main entry point for the ingestor CLI.

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    env_config = get_env_config()
    parser = create_parser()
    args = parser.parse_args()

    # Handle --list-publications
    if args.list_publications:
        list_publications()
        return 0

    if args.status and not args.static:
        parser.error("--status applies to --static only")

    # Validate --source is provided when needed
    if (args.rss or args.local) and not args.source:
        parser.error("--source is required when using --rss or --local")

    if args.publication:
        chosen = PublicationRegistry.get(args.publication)
    elif args.rss:
        chosen = {'ingestor_class': 'IngentaIngestor'}
    elif args.local:
        chosen = {'ingestor_class': 'LocalIngentaIngestor'}
    else:
        chosen = None

    if args.force:
        if args.all:
            parser.error("--force cannot be used with --all: most "
                         "ingestors do not support it (Trello #503)")
        if chosen is not None:
            try:
                check_force(chosen, True,
                            bool(env_config.get('skip_existing', False)))
            except ValueError as exc:
                parser.error(str(exc))

    if env_config.get('dry_run', False):
        if args.all:
            parser.error("--dry-run cannot be used with --all: most "
                         "ingestors would write for real (Trello "
                         "hHH7ODMS)")
        if chosen is not None:
            try:
                check_dry_run(chosen, True)
            except ValueError as exc:
                parser.error(str(exc))

    # Parse --pmcid into pmcids (strip optional PMC prefix)
    pmcids = None
    if args.pmcids:
        pmcids = [
            pmcid.removeprefix('PMC')
            for pmcid in args.pmcids.split(',')
        ]

    try:
        # Connect to CouchDB
        if args.verbosity >= 2:
            print(f"Connecting to CouchDB at {args.couchdb_url}...")

        # Create server connection with credentials if provided
        if args.couchdb_username and args.couchdb_password:
            couch = couchdb.Server(args.couchdb_url)
            couch.resource.credentials = (args.couchdb_username, args.couchdb_password)
            if args.verbosity >= 3:
                print(f"Using credentials for user: {args.couchdb_username}")
        else:
            couch = couchdb.Server(args.couchdb_url)

        db = couch[args.database]
        if args.verbosity >= 2:
            print(f"Using database: {args.database}")

        # Handle different ingestion modes
        if args.static:
            return static_sweep(db, args, env_config)
        if args.all:
            # Ingest from all predefined sources
            all_sources = PublicationRegistry.get_all()
            if args.verbosity >= 2:
                print(f"Ingesting from all {len(all_sources)} predefined sources...")
            for key, config in all_sources.items():
                # Skip blocked sources unless we are asked not to.
                if config.get('blocked', False):
                    if not args.blocked:
                        print(f"\nSkipping blocked {key}.")
                        continue

                if args.verbosity >= 2:
                    print(f"\n{'=' * 60}")
                    print(f"Processing: {config['name']} ({key})")
                    print(f"{'=' * 60}")

                run_ingestion(
                    db=db,
                    config=config,
                    user_agent=args.user_agent,
                    robots_url=args.robots_url,
                    verbosity=args.verbosity,
                    dry_run=env_config.get('dry_run', False),
                    skip_existing=env_config.get(
                        'skip_existing', False
                    ),
                    limit=env_config.get('limit'),
                    download_pdf=args.download_pdf,
                    download_xml=args.download_xml,
                    recheck_xml=args.recheck_xml,
                    download_text=args.download_text,
                    recheck_text=args.recheck_text,
                    pmcids=pmcids,
                    force=args.force,
                )
        elif args.publication:
            # Use predefined source
            config = PublicationRegistry.get(args.publication)
            if config is None:
                print(f"Error: Unknown publication '{args.publication}'", file=sys.stderr)
                return 1

            # Warn on blocked sources unless we are asked not to.
            if config.get('blocked', False):
                if not args.blocked:
                    print(f"\nWarning blocked {args.publication}.")

            if args.verbosity >= 2:
                print(f"Using publication: {config['name']}")

            run_ingestion(
                db=db,
                config=config,
                user_agent=args.user_agent,
                robots_url=args.robots_url,
                verbosity=args.verbosity,
                dry_run=env_config.get('dry_run', False),
                skip_existing=env_config.get(
                    'skip_existing', False
                ),
                limit=env_config.get('limit'),
                download_pdf=args.download_pdf,
                download_xml=args.download_xml,
                recheck_xml=args.recheck_xml,
                download_text=args.download_text,
                recheck_text=args.recheck_text,
                pmcids=pmcids,
                force=args.force,
            )
        elif args.rss:
            # Direct RSS mode - construct config dict
            config = {
                'source': args.source,
                'ingestor_class': 'IngentaIngestor',
                'mode': 'rss',
                'rss_url': args.rss,
                'bibtex_pattern': args.bibtex_pattern,
            }
            run_ingestion(
                db=db,
                config=config,
                user_agent=args.user_agent,
                robots_url=args.robots_url,
                verbosity=args.verbosity,
                dry_run=env_config.get('dry_run', False),
                skip_existing=env_config.get(
                    'skip_existing', False
                ),
                limit=env_config.get('limit'),
                download_pdf=args.download_pdf,
                download_xml=args.download_xml,
                recheck_xml=args.recheck_xml,
                download_text=args.download_text,
                recheck_text=args.recheck_text,
                pmcids=pmcids,
                force=args.force,
            )
        elif args.local:
            # Direct local mode - construct config dict
            config = {
                'source': args.source,
                'ingestor_class': 'LocalIngentaIngestor',
                'mode': 'local',
                'local_path': str(args.local),
                'root': str(args.local),
                'bibtex_pattern': args.bibtex_pattern,
            }
            run_ingestion(
                db=db,
                config=config,
                user_agent=args.user_agent,
                robots_url=args.robots_url,
                verbosity=args.verbosity,
                dry_run=env_config.get('dry_run', False),
                skip_existing=env_config.get(
                    'skip_existing', False
                ),
                limit=env_config.get('limit'),
                download_pdf=args.download_pdf,
                download_xml=args.download_xml,
                recheck_xml=args.recheck_xml,
                download_text=args.download_text,
                recheck_text=args.recheck_text,
                pmcids=pmcids,
                force=args.force,
            )

        if args.verbosity >= 2:
            print("\nIngestion complete!")

        return 0

    except couchdb.http.ResourceNotFound:
        print(f"Error: Database '{args.database}' not found", file=sys.stderr)
        return 1
    except couchdb.http.Unauthorized:
        print("Error: Unauthorized access to CouchDB", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbosity >= 1:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
