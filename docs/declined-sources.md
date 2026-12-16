# Declined sources

Publishers and sites SKOL has investigated and decided not to ingest
from, with the evidence, so a later attempt starts from what was
learned rather than repeating it.  Each entry says what would have to
change for the decision to be revisited.

## Elsevier / ScienceDirect (operator, 2026-12-12)

**Decision:** abandoned as a source.  Elsevier's "open access" is not
usable open access for SKOL: even CC BY articles cannot be fetched by a
non-commercial project without institutional ScienceDirect
entitlement.  Trello card #272 (Fungal Genetics and Biology) prompted
the investigation.

Affected journals include Fungal Genetics and Biology (ISSN
1087-1845), Fungal Biology, Fungal Ecology, Mycological Research, and
Medical Mycology Case Reports.  Not Elsevier, despite claims seen
elsewhere: Fungal Diversity (Springer), Persoonia (Naturalis).

What was found, probing from puchpuchobs:

- **Licences** (Crossref, Fungal Genetics and Biology, 3051 works):
  146 approved (CC BY 132, CC BY-NC 10, CC BY-NC-SA 4); 107 CC BY-NC-ND
  (rejected); 156 under the Elsevier open-access user licence
  (rejected, see `docs/approved-licenses.md`); the rest subscription
  only (Elsevier TDM licence and STM policy ids, which grant no reuse).
- **ScienceDirect web**: `science/article/pii/<PII>/pdfft` returns 403
  to a script.
- **Elsevier Article Retrieval API** (`api.elsevier.com/content/article`,
  the text-mining link Crossref gives for every work):
  - without a key: 200, metadata only (`coredata`, including
    `openaccessUserLicense`), no body, no PDF;
  - with a key registered through a syr.edu account
    (`ELSEVIER_API_KEY` in `~/.skol_env`): every ScienceDirect endpoint
    — article full text, PDF, even metadata, and ScienceDirect search
    (GET and PUT) — returns 403 `AUTHENTICATION_ERROR` "Requestor
    configuration settings insufficient for access to this resource",
    over IPv4 and IPv6.  The same key works for Scopus search (200,
    20000/week quota).  Likely cause: ScienceDirect access needs a
    request from the institution's IP range or an institutional token
    (`X-ELS-Insttoken`); not confirmed.
- **PMC** covers only part of it: 48 of the 146 approved Fungal
  Genetics and Biology articles are in the PMC open-access subset.

**Still allowed:** Elsevier-published articles that reach SKOL through
another source under an approved licence, e.g. PMC's open-access copy
(`medical-mycology-case-reports` is ingested by `PmcIngestor`).

**To revisit:** an insttoken or text-mining entitlement from SU
Libraries or apisupport@elsevier.com, or a successful test from the SU
VPN.  The intended design was a generic `ElsevierIngestor`: discover by
ISSN through Crossref, accept only when both the Crossref licence and
Elsevier's `openaccessUserLicense` classify as approved under
`LicensePolicy`, fetch the PDF (`Accept: application/pdf`) and full-text
XML (`view=FULL`) with `X-ELS-APIKey`, and pace by the `X-RateLimit-*`
headers.  Verify the PDF endpoint returns `%PDF` before writing it.
