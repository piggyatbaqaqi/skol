# Plazi coverage of SKOL's corpus

How many of the ingest database's articles Plazi's TreatmentBank holds,
from the `plazi` stamps written by `bin/backfill_plazi_uuids.py`.  The
analysis is in `docs/plans/gg-xml-target.md` §2.4 (GG-0, Trello MFjszHCN).

| File | Database | Produced by |
|---|---|---|
| `2026-12-14-skol_dev.json` | production `skol_dev`, read-only | a one-off scratch script, the predecessor of `bin/plazi_coverage_report.py` |

Lookup states: `hit` (Plazi holds treatments), `none`, `failed`,
`not_checked` (a DOI but no completed lookup), `no_doi`.
`by_proxy_route` separates documents with TaxPub XML, which reach
Plazi automatically through Pensoft.  `plazi_uuids` counts treatments
per journal, with `__all__` the total.

Caveat for the 2026-12-14 file: `by_decade` reads only `year`, so its
`?` holds the PMC documents (whose ingestor records no year) and
documents that carry only `publication_date`.
