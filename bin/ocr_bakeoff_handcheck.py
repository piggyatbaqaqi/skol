#!/usr/bin/env python3
"""
Score OCR tools' output on the scan hand-check set against its
reference transcriptions.

Trello E6-1a-2h3 (O72bWYQp), part of E6-1a-2.  The references are
``<set-dir>/refs/<stem>.md``, written to ``docs/ocr_handcheck.md`` and
accepted by the operator's spot-check (2026-12-08).  The tools' output
comes from one or more batch directories written by
``ocr_bakeoff_run.py`` / ``ocr_bakeoff_modal.py``: ``<batch>/<config>/
<stem>.md`` (``.txt`` for the baseline) and, for tools that crop
figures, ``<stem>.figures.json``.

What is compared ("Automatic measures" in docs/ocr_handcheck.md):

* Markup is removed (``*``, ``**``, ``***``, ``_``, HTML tags, ``#``,
  table pipes, the ``\\*`` escape), superscripts and subscripts are
  flattened, dot runs become one leader mark ``…``, whitespace before
  punctuation goes, hyphenated line ends are closed up, and the printed
  substitutes x/⇌ for × and u for µ count as the character they stand
  for.
* The reference's prefixed lines (``{{head}}``, ``{{folio}}``,
  ``{{foot}}``, ``{{note}}``, ``{{caption}}``) are set aside, and so is
  each output line that matches one of their blocks; ``{{extra}}`` lines
  are ignored both ways.  What is left is the body.
* Measures, per document and pooled per group and over all documents:
  character and word error rates of the body; reference lines dropped
  and output lines invented; Latin names (found in the reference by
  gnfinder) read exactly; special characters kept; emphasis recall and
  precision, word by word, initials ignored; captions and footnotes
  read; running heads, folios and feet kept (unscored);
  the structure grades from ``grades/<stem>.json``; and, unscored, the
  tool's figure count beside the reference's caption blocks.

Only documents every configuration has output for are compared; the
rest are listed as excluded.

Usage::

    ocr_bakeoff_handcheck.py --set-dir /data/skol/ocr-bakeoff/scans30 \\
        /data/skol/ocr-bakeoff/scans30/runs/20261209T100000
    ocr_bakeoff_handcheck.py --set-dir ... BATCH ... --format json
"""

import argparse
import html
import json
import re
import string
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import (Any, Callable, Dict, Iterable, List, Optional, Sequence,
                    Set, Tuple)

from rapidfuzz.distance import Indel, Levenshtein

from env_config import common_parser, get_env_config
from ocr_bakeoff_figures import figure_count
from ocr_bakeoff_run import CONFIGS

# Structure-rubric items, in table order.
STRUCTURE_ITEMS: Tuple[str, ...] = (
    'headings', 'apparatus', 'captions', 'tables', 'keys', 'emphasis',
    'spaced_words', 'reading_order')

# Line prefixes of the reference (docs/ocr_handcheck.md, "Line prefixes").
APPARATUS_PREFIXES: Tuple[str, ...] = (
    'head', 'folio', 'foot', 'note', 'caption')
EXTRA_PREFIX = 'extra'
# How each apparatus prefix is scored: captions and footnotes are
# content, read or not; running heads, folios and feet are reported as
# kept, unscored, since the structure rubric lets a tool drop them.
APPARATUS_KINDS: Dict[str, str] = {
    'caption': 'captions', 'note': 'notes',
    'head': 'heads', 'folio': 'heads', 'foot': 'heads'}

# Below this share of its words aligned, a reference line is dropped
# and an output line is invented.
ALIGNED_SHARE = 0.5
# Output lines shorter than this many words are never counted invented.
MIN_INVENTED_WORDS = 3
# An output line this similar to an apparatus block is set aside.
APPARATUS_SIMILARITY = 0.8

Finder = Callable[[str], List[str]]

# Printed substitutes, and the characters NFKC leaves for µ.
_CANON = str.maketrans({'×': 'x', '⇌': 'x', 'µ': 'u', 'μ': 'u'})
# Special characters counted as kept (besides letters with diacritics).
_SPECIAL = set('×µ±°')
_SPECIAL_LETTERS = set('øØæÆœŒßđĐłŁ')
# Stripped from both ends of a word before comparing.
_WORD_PUNCT = string.punctuation + '„“”‘’‚«»…·¹²³'
# A backslash-escaped punctuation character is held as a private-use
# character while markup is parsed, then put back.
_ESCAPE_BASE = 0xE000
_ESCAPED = re.compile('\\\\([' + re.escape(string.punctuation) + '])')
_LITERAL_STAR = chr(_ESCAPE_BASE + ord('*'))
_EM_OPEN = '\x01'
_EM_CLOSE = '\x02'

_PREFIX = re.compile(r'^\{\{(\w+)\}\} ?(.*)$')
_COMMENT = re.compile(r'^\s*<!--.*-->\s*$')
_SCRIPT = re.compile(r'[\^_]\{([^}]*)\}')
# A tag starts with a name, / or ! and ends on its own line.
_TAG = re.compile(r'<[A-Za-z/!][^<>\n]*>')
# An HTML character reference: named, decimal or hexadecimal.
_ENTITY = re.compile(
    r'&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);')
_EM_TAG = re.compile(r'<(/?)(?:i|em)>', re.I)
_HEADING = re.compile(r'^\s*#{1,6}\s+')
_SEPARATOR_CELL = re.compile(r'^:?-{2,}:?$')
_LINE_END_HYPHEN = re.compile(r'(\w)-[ \t]*\n\s*(\w)')
_MARKED_HYPHEN = re.compile(r'(\w)-([*_]*)[ \t]*\n[ \t]*([*_]*)(?=\w)')
_DOT_RUN = re.compile(r'\s*(?:\.\s*){3,}')
_ELLIPSIS = re.compile(r'\s*…\s*')
_SPACE_BEFORE_PUNCT = re.compile(r'\s+([,.;:?!)\]»…])')
_INITIAL = re.compile(r'^[A-Z][a-z]?$')


@dataclass(frozen=True)
class Reference:
    """A reference transcription, split up.

    ``body``: the markdown with page comments and prefixed lines
    removed, ``[?]`` dropped and ``[?word]`` read as ``word``; runs of
    blank lines collapsed to one, none at either end.
    ``apparatus``: blocks of consecutive lines with the same prefix
    (prefix removed, lines joined by newlines), in page order.
    ``kinds``: each apparatus block's prefix.
    ``extra``: the ``{{extra}}`` lines, prefix removed.
    ``captions``: the number of ``{{caption}}`` blocks.
    """

    body: str
    apparatus: List[str]
    kinds: List[str]
    extra: List[str]
    captions: int


@dataclass(frozen=True)
class Token:
    """One word: its comparison text (canonical, surrounding
    punctuation stripped), whether it is emphasised, and whether it is
    only an initial (``S.``, ``Th.``)."""

    text: str
    emph: bool
    initial: bool


def strip_markup(text: str) -> str:
    """``text`` without markdown and HTML markup; line breaks kept.
    A backslash before punctuation makes it a plain character."""
    text = _hold_escapes(text)
    text = _SCRIPT.sub(lambda m: m.group(1).replace('*', _LITERAL_STAR),
                       text)
    text = _unescape_entities(_TAG.sub('', text))
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'(?<![\w])_+(?=\S)|(?<=\S)_+(?![\w])', '', text)
    lines = [_table_line(_HEADING.sub('', line))
             for line in text.split('\n')]
    kept = [line for line in lines if line is not None]
    return _release_escapes('\n'.join(kept))


def _table_line(line: str) -> Optional[str]:
    """A pipe-table row as its cells joined by spaces; None for a
    separator row; any other line unchanged."""
    if not line.lstrip().startswith('|'):
        return line
    cells = [c.strip() for c in line.strip().strip('|').split('|')]
    if cells and all(_SEPARATOR_CELL.match(c) for c in cells):
        return None
    return ' '.join(c for c in cells if c)


def escape_plain(text: str) -> str:
    """Plain text (a ``.txt`` output) made inert to the markup the other
    functions read: ``*``, ``_``, ``<``, ``&``, ``^{``, and ``#`` or ``|``
    at a line start are kept as characters."""
    text = text.replace('\\', '\\\\')
    text = re.sub(r'([*_<&^])', r'\\\1', text)
    return re.sub(r'(?m)^(\s*)([#|])', r'\1\\\2', text)


def _unescape_entities(text: str) -> str:
    """HTML character references decoded; a decoded ASCII punctuation
    character is held as an escape, so ``&lt;i&gt;`` stays text."""
    def decode(m: 're.Match[str]') -> str:
        char = html.unescape(m.group(0))
        if len(char) == 1 and char in string.punctuation:
            return chr(_ESCAPE_BASE + ord(char))
        return char
    return _ENTITY.sub(decode, text)


def _hold_escapes(text: str) -> str:
    return _ESCAPED.sub(lambda m: chr(_ESCAPE_BASE + ord(m.group(1))),
                        text)


def _release_escapes(text: str) -> str:
    return ''.join(chr(ord(c) - _ESCAPE_BASE)
                   if _ESCAPE_BASE <= ord(c) < _ESCAPE_BASE + 128 else c
                   for c in text)


def canonical(text: str) -> str:
    """Comparison form of markup-free text (see the module docstring)."""
    text = ''.join(c for c in unicodedata.normalize('NFKC', text)
                   if unicodedata.category(c) != 'Cf')
    text = text.translate(_CANON)
    text = _LINE_END_HYPHEN.sub(r'\1\2', text)
    text = _DOT_RUN.sub('…', text)
    text = _ELLIPSIS.sub('…', text)
    text = _SPACE_BEFORE_PUNCT.sub(r'\1', text)
    return ' '.join(text.split())


def parse_reference(markdown: str) -> Reference:
    """Split a reference transcription into body, apparatus and extra."""
    body: List[str] = []
    blocks: List[Tuple[str, List[str]]] = []
    extra: List[str] = []
    current: Optional[Tuple[str, List[str]]] = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            blocks.append(current)
            current = None

    for line in markdown.split('\n'):
        if _COMMENT.match(line):
            flush()
            continue
        match = _PREFIX.match(line)
        if match is None:
            flush()
            body.append(line.rstrip())
            continue
        prefix, rest = match.group(1), match.group(2)
        if prefix == EXTRA_PREFIX:
            flush()
            extra.append(rest)
        elif current is not None and current[0] == prefix:
            current[1].append(rest)
        else:
            flush()
            current = (prefix, [rest])
    flush()
    text = '\n'.join(body)
    text = re.sub(r'\[\?\]\s?', '', text)
    text = re.sub(r'\[\?([^\]]+)\]', r'\1', text)
    text = re.sub(r'\n[ \t]*(?:\n[ \t]*)+', '\n\n', text).strip('\n')
    return Reference(
        body=text,
        apparatus=['\n'.join(lines) for _, lines in blocks],
        kinds=[prefix for prefix, _ in blocks],
        extra=extra,
        captions=sum(1 for prefix, _ in blocks if prefix == 'caption'),
    )


def tokens(markdown: str) -> List[Token]:
    """The words of ``markdown`` with their emphasis.  An emphasis run
    may cross line breaks; a blank line ends it."""
    text = _hold_escapes(markdown)
    text = _SCRIPT.sub(lambda m: m.group(1).replace('*', _LITERAL_STAR),
                       text)
    text = _EM_TAG.sub(lambda m: _EM_CLOSE if m.group(1) else _EM_OPEN,
                       text)
    text = _unescape_entities(_TAG.sub('', text))
    text = _MARKED_HYPHEN.sub(r'\1\2\3', text)
    chars: List[Tuple[str, bool]] = []
    star = html = under = False
    for line in text.split('\n'):
        line = _table_line(_HEADING.sub('', line)) or ''
        if not line.strip():
            star = html = under = False
            chars.append((' ', False))
            continue
        i = 0
        while i < len(line):
            c = line[i]
            if c == '*':
                j = i
                while j < len(line) and line[j] == '*':
                    j += 1
                if j - i in (1, 3):
                    star = not star
                i = j
                continue
            if c == _EM_OPEN or c == _EM_CLOSE:
                html = c == _EM_OPEN
            elif c == '_' and not (i > 0 and line[i - 1].isalnum()
                                   and i + 1 < len(line)
                                   and line[i + 1].isalnum()):
                under = not under
            else:
                chars.append((c, star or html or under))
            i += 1
        chars.append((' ', False))
    result: List[Token] = []
    word: List[Tuple[str, bool]] = []
    for c, emph in chars + [(' ', False)]:
        if not c.isspace():
            word.append((c, emph))
            continue
        if word:
            token = _token(word)
            if token is not None:
                result.append(token)
            word = []
    return result


def _token(word: List[Tuple[str, bool]]) -> Optional[Token]:
    raw = _release_escapes(''.join(c for c, _ in word))
    text = _word_text(raw)
    if not text:
        return None
    emph = any(e for c, e in word if c.isalnum())
    initial = (bool(_INITIAL.match(text))
               and raw.rstrip(_WORD_PUNCT.replace('.', '')).endswith('.'))
    return Token(text, emph, initial)


def _word_text(word: str) -> str:
    """A word's comparison form: canonical, surrounding punctuation
    stripped."""
    return canonical(word).strip(_WORD_PUNCT)


def set_aside(output: str,
              reference: Reference) -> Tuple[List[str], Dict[str, int]]:
    """The output's body lines (raw, non-blank), and counts: for each
    kind in ``APPARATUS_KINDS`` the reference's blocks of that kind and
    ``<kind>_found`` (those some output line was set aside against);
    and ``extra_found``."""
    blocks = [canonical(strip_markup(b)) for b in reference.apparatus]
    extras = [canonical(strip_markup(e)) for e in reference.extra]
    body: List[str] = []
    found: Set[int] = set()
    extra_found: Set[int] = set()
    for line in output.split('\n'):
        if not line.strip():
            continue
        text = canonical(strip_markup(line))
        if not text:
            continue
        hit = _best_block(text, extras)
        if hit is not None:
            extra_found.add(hit)
            continue
        hit = _best_block(text, blocks)
        if hit is not None:
            found.add(hit)
            continue
        body.append(line)
    counts: Dict[str, int] = {}
    for kind in dict.fromkeys(APPARATUS_KINDS.values()):
        mine = [i for i, prefix in enumerate(reference.kinds)
                if APPARATUS_KINDS[prefix] == kind]
        counts[kind] = len(mine)
        counts[f'{kind}_found'] = len(found.intersection(mine))
    counts['extra_found'] = len(extra_found)
    return body, counts


def _best_block(text: str, blocks: Sequence[str]) -> Optional[int]:
    """The index of the block ``text`` belongs to, or None: the most
    similar block at least APPARATUS_SIMILARITY alike, else one that
    contains ``text`` as whole words (three or more words, or digits)."""
    best: Optional[int] = None
    best_score = APPARATUS_SIMILARITY
    for index, block in enumerate(blocks):
        score = Indel.normalized_similarity(text, block)
        if score >= best_score:
            best, best_score = index, score
    if best is not None:
        return best
    if len(text.split()) < 3 and not text.isdigit():
        return None
    pattern = re.compile(r'(?<!\w)' + re.escape(text) + r'(?!\w)')
    for index, block in enumerate(blocks):
        if pattern.search(block):
            return index
    return None


def error_rates(reference: str, output: str) -> Dict[str, int]:
    """Edit distances: ``chars``/``char_edits`` and
    ``words``/``word_edits``, over the canonical texts."""
    ref = canonical(strip_markup(reference))
    out = canonical(strip_markup(output))
    ref_words, out_words = ref.split(), out.split()
    return {'chars': len(ref), 'char_edits': Levenshtein.distance(ref, out),
            'words': len(ref_words),
            'word_edits': Levenshtein.distance(ref_words, out_words)}


def line_coverage(reference_lines: Sequence[str],
                  output_lines: Sequence[str]) -> Dict[str, int]:
    """``reference_lines``/``dropped`` and ``output_lines``/``invented``
    from a word alignment of the two texts."""
    ref = _line_words(reference_lines)
    out = _line_words(output_lines)
    ref_flat = [w for words in ref for w in words]
    out_flat = [w for words in out for w in words]
    ref_aligned = [False] * len(ref_flat)
    out_aligned = [False] * len(out_flat)
    matcher = SequenceMatcher(None, ref_flat, out_flat, autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            ref_aligned[a + k] = True
            out_aligned[b + k] = True
    ref_shares = _shares(ref, ref_aligned)
    out_shares = _shares(out, out_aligned)
    counted = [share for words, share in zip(out, out_shares)
               if len(words) >= MIN_INVENTED_WORDS]
    measured = [share for words, share in zip(ref, ref_shares) if words]
    return {
        'reference_lines': len(measured),
        'dropped': sum(1 for share in measured if share < ALIGNED_SHARE),
        'output_lines': len(counted),
        'invented': sum(1 for share in counted if share < ALIGNED_SHARE),
    }


def _line_words(lines: Sequence[str]) -> List[List[str]]:
    """Each line's comparison words; a word hyphenated at a line end is
    joined to its rest and counted on the first line."""
    words = [canonical(strip_markup(line)).split() for line in lines]
    for i in range(len(words) - 1):
        if (words[i] and words[i][-1].endswith('-') and words[i + 1]
                and words[i][-1][-2:-1].isalnum()):
            words[i][-1] = words[i][-1][:-1] + words[i + 1].pop(0)
    return [[w for w in (_word_text(w) for w in line) if w]
            for line in words]


def _shares(lines: List[List[str]], aligned: List[bool]) -> List[float]:
    """Each line's share of aligned words (1.0 for an empty line)."""
    shares: List[float] = []
    k = 0
    for words in lines:
        n = len(words)
        shares.append(sum(aligned[k:k + n]) / n if n else 1.0)
        k += n
    return shares


def reference_names(body: str, finder: Finder) -> List[str]:
    """The names ``finder`` reports in the canonical body text, one
    entry per occurrence."""
    return finder(canonical(strip_markup(body)))


def names_found(names: Sequence[str], output: str) -> Dict[str, int]:
    """How many of the name occurrences the output has, read exactly
    (whole words, after canonical())."""
    text = canonical(strip_markup(output))
    found = 0
    for name, count in Counter(canonical(n) for n in names).items():
        pattern = r'(?<!\w)' + re.escape(name) + r'(?!\w)'
        found += min(count, len(re.findall(pattern, text)))
    return {'names': len(names), 'found': found}


def special_chars(reference: str, output: str) -> Dict[str, int]:
    """µ × ± ° and letters with diacritics: how many the reference has
    and how many of them the output kept."""
    ref = _special_counter(reference)
    out = _special_counter(output)
    return {'reference': sum(ref.values()),
            'found': sum(min(n, out[c]) for c, n in ref.items())}


def _special_counter(text: str) -> 'Counter[str]':
    text = unicodedata.normalize('NFC', strip_markup(text)).replace(
        'μ', 'µ')
    return Counter(c for c in text if c in _SPECIAL
                   or c in _SPECIAL_LETTERS
                   or (c.isalpha()
                       and len(unicodedata.normalize('NFD', c)) > 1))


def emphasis_scores(reference: Sequence[Token],
                    output: Sequence[Token]) -> Dict[str, int]:
    """``reference`` and ``output`` emphasised words (initials not
    counted) and ``found``: aligned words emphasised in both."""
    matcher = SequenceMatcher(None, [t.text for t in reference],
                              [t.text for t in output], autojunk=False)
    found = 0
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            ref, out = reference[a + k], output[b + k]
            if ref.emph and out.emph and not ref.initial:
                found += 1
    return {
        'reference': sum(1 for t in reference if t.emph and not t.initial),
        'output': sum(1 for t in output if t.emph and not t.initial),
        'found': found,
    }


def structure_sums(grades: Optional[Dict[str, Any]],
                   tool: str) -> Dict[str, List[float]]:
    """Per item, [sum of grades, pages graded] for ``tool``; ``n/a``
    pages are left out."""
    pages = (((grades or {}).get('structure') or {}).get('tools')
             or {}).get(tool) or {}
    sums: Dict[str, List[float]] = {}
    for items in pages.values():
        for item, grade in items.items():
            if isinstance(grade, bool) or not isinstance(grade,
                                                         (int, float)):
                continue
            entry = sums.setdefault(item, [0.0, 0])
            entry[0] += grade
            entry[1] += 1
    return sums


def score_document(reference_md: str, output: str, names: Sequence[str],
                   figures: Optional[int],
                   grades: Optional[Dict[str, Any]],
                   tool: str) -> Dict[str, Any]:
    """Every measure for one tool on one document."""
    reference = parse_reference(reference_md)
    body_lines, apparatus = set_aside(output, reference)
    body = '\n'.join(body_lines)
    return {
        'errors': error_rates(reference.body, body),
        'lines': line_coverage(
            [line for line in reference.body.split('\n') if line.strip()],
            body_lines),
        'names': names_found(names, body),
        'special': special_chars(reference.body, body),
        'emphasis': emphasis_scores(tokens(reference.body), tokens(body)),
        'apparatus': apparatus,
        'structure': structure_sums(grades, tool),
        'figures': {'reference': reference.captions, 'output': figures},
    }


def pool(docs: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Measures pooled over documents: numerators summed over
    denominators summed; None where the denominator is 0."""
    def total(group: str, key: str) -> float:
        return float(sum(doc[group][key] for doc in docs))

    def ratio(numerator: float, denominator: float) -> Optional[float]:
        return numerator / denominator if denominator else None

    pooled: Dict[str, Optional[float]] = {
        'cer': ratio(total('errors', 'char_edits'), total('errors', 'chars')),
        'wer': ratio(total('errors', 'word_edits'), total('errors', 'words')),
        'dropped': ratio(total('lines', 'dropped'),
                         total('lines', 'reference_lines')),
        'invented': ratio(total('lines', 'invented'),
                          total('lines', 'output_lines')),
        'names': ratio(total('names', 'found'), total('names', 'names')),
        'special': ratio(total('special', 'found'),
                         total('special', 'reference')),
        'emphasis_recall': ratio(total('emphasis', 'found'),
                                 total('emphasis', 'reference')),
        'emphasis_precision': ratio(total('emphasis', 'found'),
                                    total('emphasis', 'output')),
        'captions': ratio(total('apparatus', 'captions_found'),
                          total('apparatus', 'captions')),
        'notes': ratio(total('apparatus', 'notes_found'),
                       total('apparatus', 'notes')),
        'heads_kept': ratio(total('apparatus', 'heads_found'),
                            total('apparatus', 'heads')),
    }
    for item in STRUCTURE_ITEMS:
        sums = [doc['structure'].get(item, [0.0, 0]) for doc in docs]
        pooled[f'structure.{item}'] = ratio(sum(s[0] for s in sums),
                                            sum(s[1] for s in sums))
    pooled['figures_reference'] = int(total('figures', 'reference'))
    outputs = [doc['figures']['output'] for doc in docs
               if doc['figures']['output'] is not None]
    pooled['figures_output'] = sum(outputs) if outputs else None
    return pooled


def summarize(scores: Dict[str, Dict[str, Dict[str, Any]]],
              groups: Dict[str, str]) -> Dict[str, Any]:
    """``scores[config][stem]`` pooled over all shared documents and
    per group; ``excluded`` lists documents some config lacks."""
    configs = _order(list(scores))
    stems = [set(scores[c]) for c in configs]
    shared = sorted(set.intersection(*stems)) if stems else []
    excluded = sorted(set.union(*stems) - set(shared)) if stems else []
    by_group: Dict[str, List[str]] = {}
    for stem in shared:
        by_group.setdefault(groups.get(stem, ''), []).append(stem)
    return {
        'documents': len(shared),
        'excluded': excluded,
        'all': {c: pool([scores[c][s] for s in shared]) for c in configs},
        'groups': {g: {c: pool([scores[c][s] for s in by_group[g]])
                       for c in configs}
                   for g in sorted(by_group)},
    }


def _order(configs: Iterable[str]) -> List[str]:
    configs = list(configs)
    known = [c for c in CONFIGS if c in configs]
    return known + sorted(c for c in configs if c not in CONFIGS)


# (key, label) for every row of the markdown tables, in order.
MEASURES: List[Tuple[str, str]] = [
    ('cer', 'CER'),
    ('wer', 'WER'),
    ('dropped', 'Lines dropped'),
    ('invented', 'Lines invented'),
    ('names', 'Latin names read exactly'),
    ('special', 'Special characters kept'),
    ('emphasis_recall', 'Emphasis recall'),
    ('emphasis_precision', 'Emphasis precision'),
    ('captions', 'Captions read'),
    ('notes', 'Footnotes read'),
] + [(f'structure.{item}', f'Structure: {item.replace("_", " ")}')
     for item in STRUCTURE_ITEMS] + [
    ('heads_kept', 'Running heads and folios kept (unscored)'),
    ('figures_output', 'Figures cropped (unscored)'),
    ('figures_reference', 'Caption blocks in references'),
]


def render_markdown(summary: Dict[str, Any]) -> str:
    """The summary as markdown tables, all documents first."""
    out: List[str] = [f"Documents compared: {summary['documents']}"]
    if summary['excluded']:
        out.append('Excluded (missing for some tool): '
                   + ', '.join(summary['excluded']))
    sections = [('All documents', summary['all'])] + [
        (group, results) for group, results in summary['groups'].items()]
    for title, results in sections:
        configs = list(results)
        out += ['', f'## {title}', '',
                '| Measure | ' + ' | '.join(configs) + ' |',
                '|---|' + '---|' * len(configs)]
        for key, label in MEASURES:
            cells = [_cell(results[c].get(key)) for c in configs]
            out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def _cell(value: Optional[float]) -> str:
    if value is None:
        return '–'
    if isinstance(value, int):
        return str(value)
    return f'{value:.3f}'


def find_output(config_dir: Path, stem: str) -> Optional[Path]:
    """``<stem>.md``, else ``<stem>.txt``, else None."""
    for suffix in ('.md', '.txt'):
        path = config_dir / f'{stem}{suffix}'
        if path.is_file():
            return path
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Score OCR output on the scan hand-check set',
        parents=[common_parser()])
    parser.add_argument('batches', nargs='+', type=Path,
                        help='batch directories from ocr_bakeoff_run.py')
    parser.add_argument('--set-dir', type=Path, required=True,
                        help='the scan set (manifest.json, refs/, grades/)')
    parser.add_argument('--format', choices=('markdown', 'json'),
                        default='markdown',
                        help='output format (default: markdown)')
    return parser


def main(argv: Optional[List[str]] = None,
         finder: Optional[Finder] = None) -> int:
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    if finder is None:
        finder = _gnfinder(str(config['gnfinder_url']))

    set_dir: Path = args.set_dir
    manifest = json.loads((set_dir / 'manifest.json').read_text(
        encoding='utf-8'))
    groups = {d['stem']: str(d.get('group', ''))
              for d in manifest['documents']}
    references: Dict[str, str] = {}
    for stem in groups:
        path = set_dir / 'refs' / f'{stem}.md'
        if path.is_file():
            references[stem] = path.read_text(encoding='utf-8')
    names: Dict[str, List[str]] = {}
    grades: Dict[str, Optional[Dict[str, Any]]] = {}

    scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for batch in args.batches:
        for config_dir in sorted(p for p in batch.iterdir() if p.is_dir()):
            tool = config_dir.name
            for stem, reference in references.items():
                output_path = find_output(config_dir, stem)
                if output_path is None:
                    continue
                output = output_path.read_text(encoding='utf-8')
                if output_path.suffix == '.txt':
                    output = escape_plain(output)
                if stem in scores.get(tool, {}):
                    print(f'error: {tool}: {stem} scored twice',
                          file=sys.stderr)
                    return 2
                if stem not in names:
                    names[stem] = reference_names(
                        parse_reference(reference).body, finder)
                    grades[stem] = _read_grades(set_dir, stem)
                scores.setdefault(tool, {})[stem] = score_document(
                    reference, output,
                    names[stem], figure_count(config_dir, stem),
                    grades[stem], tool)

    summary = summarize(scores, groups)
    if args.format == 'json':
        print(json.dumps(summary, indent=1, ensure_ascii=False))
    else:
        print(render_markdown(summary), end='')
    return 0


def _read_grades(set_dir: Path, stem: str) -> Optional[Dict[str, Any]]:
    path = set_dir / 'grades' / f'{stem}.json'
    if not path.is_file():
        return None
    data: Dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return data


def _gnfinder(url: str) -> Finder:
    """A finder backed by the gnfinder service at ``url``."""
    from ingestors.gnfinder_client import find_names

    def finder(text: str) -> List[str]:
        return [span.verbatim for span in find_names(text, gnfinder_url=url)]
    return finder


if __name__ == '__main__':
    sys.exit(main())
