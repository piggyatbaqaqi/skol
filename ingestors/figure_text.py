"""
Text read from inside a figure, split off the caption below it.

OCR of a figure page reads the picture too: axis labels, panel letters,
tree tips, or noise ("QUQO", "| | [A () ()").  In the hand files that
text usually sits at the top of the ``Figure-caption`` span, ahead of
the line where the caption proper opens ("Fig. 3. Spores ...").  This
module finds that line and moves everything above it into a span of
its own, tagged ``Figure-text``, so a person reviews only the new
spans instead of every caption in every file.

A line opens the caption when it starts with a capitalised figure word
(the opener of ``ingestors.caption_text``) and the text above it holds
no figure reference.  That keeps wrapped caption and citation text
where it is: "... shown in⏎figure 13, Diaporthe ..." (lower case),
"... (1995)⏎pl. 9b ..." (lower case) and "... Fig. 29. Fracchiaea.⏎FIG.
30. ..." (a reference above).

Splitting is idempotent: a split caption opens with its figure word, so
a second pass finds nothing to do.
"""

from __future__ import annotations

import dataclasses
import re
from typing import List, Optional, Tuple

# The caption opener, shared so the two passes agree on figure words.
from ingestors.caption_text import _OPENER
from ingestors.yedda_tags import parse_yedda_blocks

# The tag the split-off text gets, and the tag it is split from.
FIGURE_TEXT_TAG = 'Figure-text'
CAPTION_TAG = 'Figure-caption'

# A figure reference anywhere in the text above: the opener, starting
# at a word, as caption lists and icon citations carry them.
_TOKEN = re.compile(r'\S+')


def _opens_caption(line: str) -> bool:
    """Whether ``line`` starts with a capitalised figure word."""
    stripped = line.lstrip()
    return (stripped[:1].isupper()
            and _OPENER.match(stripped) is not None)


def _has_reference(text: str) -> bool:
    """Whether a figure word opens any word of ``text``."""
    return any(_OPENER.match(text, token.start()) is not None
               for token in _TOKEN.finditer(text))


@dataclasses.dataclass(frozen=True)
class FigureTextSpan:
    """A ``Figure-text`` span the pass made: the line it starts on in
    the rewritten file (counting from 1), and its text."""

    line: int
    text: str


def split_caption(text: str) -> Optional[Tuple[str, str]]:
    """``(figure_text, caption)`` when ``text``, the inner text of a
    ``Figure-caption`` span, has figure text above its caption; else
    None.  Blank lines between the two belong to neither."""
    lines = text.split('\n')
    for index in range(1, len(lines)):
        if not _opens_caption(lines[index]):
            continue
        above = '\n'.join(lines[:index]).rstrip()
        if not above.strip() or _has_reference(above):
            return None
        return above, '\n'.join(lines[index:])
    return None


def mark_figure_text(ann: str) -> Tuple[str, List[FigureTextSpan]]:
    """``ann``, a YEDDA file, with figure text split off every
    ``Figure-caption`` span, and the new ``Figure-text`` spans.  The
    rest of the file is unchanged, byte for byte."""
    pieces: List[str] = []
    spans: List[FigureTextSpan] = []
    done = 0
    lines = 1     # the line the rewritten file has reached
    for block in parse_yedda_blocks(ann):
        if block.label != CAPTION_TAG:
            continue
        split = split_caption(block.text)
        if split is None:
            continue
        figure_text, caption = split
        # What lies between the two (the line break and any blank
        # lines) stays as it was, now between the spans.
        gap = block.text[len(figure_text):len(block.text) - len(caption)]
        before = ann[done:block.start]
        lines += before.count('\n')
        spans.append(FigureTextSpan(line=lines, text=figure_text))
        piece = (figure_text + '#' + FIGURE_TEXT_TAG + '*]' + gap
                 + '[@' + caption)
        lines += piece.count('\n')
        pieces += [before, piece]
        done = block.end
    pieces.append(ann[done:])
    return ''.join(pieces), spans
