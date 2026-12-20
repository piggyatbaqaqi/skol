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
from typing import List, Optional, Tuple

# The tag the split-off text gets, and the tag it is split from.
FIGURE_TEXT_TAG = 'Figure-text'
CAPTION_TAG = 'Figure-caption'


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
    raise NotImplementedError


def mark_figure_text(ann: str) -> Tuple[str, List[FigureTextSpan]]:
    """``ann``, a YEDDA file, with figure text split off every
    ``Figure-caption`` span, and the new ``Figure-text`` spans.  The
    rest of the file is unchanged, byte for byte."""
    raise NotImplementedError
