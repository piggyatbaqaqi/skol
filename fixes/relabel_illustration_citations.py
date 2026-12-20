#!/usr/bin/env python3
"""
One-time fix: tag the hand files' illustration citations Nomenclature.

A treatment may cite published illustrations of its taxon ("Icon.: R.
Heim, Fl. Iconogr. Champignons Congo 4 (1955) pl. 14", "Illustrations:
Kauffman, Mycologia 17, pl. 13", "Selected icons. Jamoni, Funghi
Ambiente 47 ...").  The operator ruled (2026-12-20) that such a citation
is part of the taxonomic act, like a figure reference at the end of the
nomenclature, so it is Nomenclature.  The 190 hand files tagged them
five ways (Figure-caption 38, Nomenclature 29, Bibliography 9,
Misc-exposition 5, Notes 1).

This retags every span that opens with an illustration citation and
isn't Nomenclature yet, in every hand file (``--hand-dir``, else
``HAND_DIR``, else ~/lab/skol/skol_ann_merged_processed).  Only the
label changes; the rest of each file is unchanged, byte for byte.  A
dry run unless ``--write``; ``--review PATH`` writes the retagged spans
as a TSV (training id, line, old label, text).  A second run finds
nothing to do.

Prints a JSON report: files read, files changed, spans retagged, the
old labels counted, and whether the files were written.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from env_config import common_parser  # noqa: E402
from import_hand_labels import DEFAULT_HAND_DIR  # noqa: E402

# The tag an illustration citation gets.
NOMENCLATURE = 'Nomenclature'


@dataclasses.dataclass(frozen=True)
class Retag:
    """A span the fix retagged: the line its ``[@`` is on (counting
    from 1), its old label, and its text."""

    line: int
    old: str
    text: str


def is_illustration_citation(text: str) -> bool:
    """Whether a span's text opens with an illustration citation."""
    raise NotImplementedError


def retag_citations(ann: str) -> Tuple[str, List[Retag]]:
    """``ann``, a YEDDA file, with every illustration citation tagged
    Nomenclature, and the spans retagged."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Tag the hand files\' illustration citations '
                    'Nomenclature.  A dry run unless --write.')
    parser.add_argument('--hand-dir', type=Path, default=None,
                        help='the hand files (default: HAND_DIR, else '
                             f'{DEFAULT_HAND_DIR})')
    parser.add_argument('--write', action='store_true',
                        help='rewrite the files (default: report only)')
    parser.add_argument('--review', type=Path, default=None,
                        help='write the retagged spans to this TSV')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the fix; 0 on success."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
