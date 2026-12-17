# How SKOL's ingestors treat the sites they read

SKOL (Synoptic Key of Life, https://synoptickeyof.life) is a
non-commercial, free-access project that builds a key to fungal
taxonomy from published descriptions.  To do that it reads journal
articles from publishers, aggregators and digital libraries.  This page
says what the software does to keep that reading light, identifiable
and within each site's stated rules.

## Short version (for email)

> SKOL's harvester identifies itself in every request
> (`SKOL/1.0 (synoptickeyof.life scraper; +https://synoptickeyof.life;
> mailto:piggy@synoptickeyof.life)`), reads and obeys robots.txt
> (including Crawl-delay), and makes one request at a time per site,
> with a randomised pause of one to five seconds between requests so
> its traffic does not fall into lockstep with other clients.  It honours
> HTTP 429 and its Retry-After / RateLimit-Reset headers, backs off
> exponentially on 429, 503 and 504 and recovers only gradually, and
> stops contacting a site for the rest of the run after a 403.  Runs are
> scheduled (weekly for most journals, off-peak for NCBI) and fetch only
> articles we do not already hold.  We are glad to adjust any of this
> for a site, and we ask permission where a site's terms require it.

## The details

### 1. We say who we are

Every request carries the same User-Agent
(`ingestors/user_agent.py`):

    SKOL/1.0 (synoptickeyof.life scraper; +https://synoptickeyof.life; mailto:piggy@synoptickeyof.life)

It names the project, links to its site and gives a contact address,
so an operator who sees our traffic can tell who we are and reach a
person.  The `mailto:` also places us in services' "polite pools" where
they offer one (Crossref, for example).  The software refuses to build
a User-Agent with a malformed contact address.

### 2. We obey robots.txt

Before a run, the ingestor reads the source's robots.txt and checks
every page, PDF and citation link against it before fetching
(`ingestors/ingestor.py`).  The HTTP client checks again per domain
for every request it makes, including domains we reach by following
links (`pypaperretriever.HttpClient`, used through
`ingestors/rate_limited_client.py`).  A disallowed URL is never
requested.

Where a site's robots.txt or terms of use forbid what we would need,
we do not work around it: we drop the source, or write and ask.  For
example, we stopped pursuing J-STAGE because its robots.txt disallows
PDFs to all robots (recorded on Trello card
[98rENSwq](https://trello.com/c/98rENSwq), with other sources we ruled
out).

### 3. We go slowly, and not in step with anyone else

* **One request at a time.**  Ingestors are single-threaded; there is
  no parallel fetching from a site.
* **A pause between requests to the same site,** drawn at random from
  a range: 1 to 5 seconds by default, wider for some sources
  (`ingestors/publications.py`).  The randomness matters: a fixed
  interval can line up with other clients' fixed intervals or a site's
  own periodic work and produce bursts; a random one spreads our
  requests out.
* **robots.txt `Crawl-delay` wins** if it asks for more than our range.
* **Per-site clocks.**  The pause is tracked per domain, so fetching
  from one site never shortens the pause owed to another.
* **Service-specific limits.**  For NCBI E-utilities we stay under
  their published limits (at most 3 requests a second without an API
  key, 10 with one) and run PMC jobs after 9 pm US Eastern, as NCBI
  asks of bulk users.

### 4. We listen when a site says "slow down" or "go away"

| Response | What we do |
|---|---|
| **429 Too Many Requests** | Wait for as long as the server says, from `Retry-After` (seconds or an HTTP date), else `RateLimit-Reset` / `X-RateLimit-Reset`; if none is given, wait 60 seconds and raise our backoff.  Retry at most 3 times.  Waits are capped at 5 minutes. |
| **503 Service Unavailable, 504 Gateway Timeout** | Treat as overload: exponential backoff, at most 3 retries (504 is never retried for a POST). |
| **403 Forbidden** | Stop requesting anything from that site for the rest of the run.  (doi.org itself is never suppressed: a 403 reached through a DOI
link comes from the publisher it redirects to, and must not block our
lookups of other publishers' DOIs.) |
| **robots.txt disallow** | Never requested (we record it internally as "451, chose not to fetch"). |

**Exponential backoff, linear recovery.**  Each 429 (without
headers), 503 or 504 doubles the minimum pause for that site, from 1
second up to 5 minutes.  Each successful response then takes only
1 second off it.  So a site that showed strain is visited slowly for a
good while afterwards, rather than at full speed the moment it answers
once.  Rate-limit errors that surface as exceptions rather than status
codes get the same treatment, starting at 60 seconds.

### 5. We fetch little, and rarely

* **Scheduled, not continuous.**  Each journal has one slot a week
  (Sundays, one source per hour); NCBI sources run nightly after 9 pm
  Eastern; static collections are read once.  See `debian/skol.cron`.
* **Only what is new.**  An ingestor skips any article we already hold
  with its full text, so a weekly run normally fetches only the latest
  articles.
* **Metadata first.**  Where a publisher offers an API or feed
  (Crossref, RSS, PMC's OAI service and JATS), we use it instead of crawling
  HTML.

### 6. We respect licences and ask permission

* For sources that carry rights statements (PMC, the Biodiversity
  Heritage Library, Open Library), each item's licence is checked
  against an approved list before ingestion (`ingestors/licenses.py`,
  `docs/approved-licenses.md`).  Extending this to every ingestor is
  planned.
* Where a site's terms require permission, we ask, and keep the reply
  on file (`docs/permissions/`).

### 7. Known gaps

To be complete: the clients for the Global Names services
(`ingestors/gnfinder_client.py`, `ingestors/gnparser_client.py`) send
their requests directly, with our User-Agent but without the pacing
and backoff above.  They make one request per document, to services
built for that use.

## Contact

Site operators who want us to change how we read their site (a slower
pace, different hours, a different endpoint, or to stop) can write to
the address in our User-Agent.
