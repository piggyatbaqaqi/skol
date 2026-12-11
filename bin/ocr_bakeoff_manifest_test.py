"""Tests for bin/ocr_bakeoff_manifest.py."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_manifest import Entry, load_manifest  # noqa: E402


def write(tmp_path: Path, documents: List[Dict[str, Any]],
          version: int = 1) -> Path:
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'version': version,
                                'documents': documents}))
    return path


class TestLoadManifest:
    def test_relative_paths_resolve_against_the_manifest(
            self, tmp_path: Path) -> None:
        path = write(tmp_path, [{
            'stem': 'a', 'doc_id': 'd1', 'pdf': 'pdfs/a.pdf',
            'xml': 'pdfs/a.xml', 'text': 'baseline/a.txt', 'scan': False}])
        assert load_manifest(path) == [Entry(
            'a', tmp_path / 'pdfs/a.pdf', tmp_path / 'pdfs/a.xml',
            tmp_path / 'baseline/a.txt', False, 'd1')]

    def test_absolute_paths_and_defaults(self, tmp_path: Path) -> None:
        path = write(tmp_path, [{'stem': 'b', 'pdf': '/x/b.pdf'}])
        assert load_manifest(path) == [Entry('b', Path('/x/b.pdf'))]

    def test_scan_flag(self, tmp_path: Path) -> None:
        path = write(tmp_path, [{'stem': 'c', 'pdf': 'c.pdf',
                                 'scan': True}])
        assert load_manifest(path)[0].scan is True

    def test_scan_set_fields(self, tmp_path: Path) -> None:
        """Written by ocr_bakeoff_scans.py (2026-12-06)."""
        path = write(tmp_path, [{'stem': 's', 'pdf': 's.pdf', 'scan': True,
                                 'group': 'sydowia', 'dpi': 151.2,
                                 'source_pages': [5, 8]}])
        entry = load_manifest(path)[0]
        assert (entry.group, entry.dpi, entry.source_pages) == (
            'sydowia', 151.2, (5, 8))

    def test_scan_set_fields_default_to_none(self, tmp_path: Path) -> None:
        entry = load_manifest(write(tmp_path, [{'stem': 't',
                                                'pdf': 't.pdf'}]))[0]
        assert (entry.group, entry.dpi, entry.source_pages) == (
            None, None, None)

    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    def test_languages(self, tmp_path: Path) -> None:
        """Tesseract language codes for a scan (operator, 2026-12-10)."""
        path = write(tmp_path, [{'stem': 's', 'pdf': 's.pdf', 'scan': True,
                                 'languages': ['deu', 'lat']}])
        assert load_manifest(path)[0].languages == ('deu', 'lat')

    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    def test_languages_default_to_none(self, tmp_path: Path) -> None:
        entry = load_manifest(write(tmp_path, [{'stem': 't',
                                                'pdf': 't.pdf'}]))[0]
        assert entry.languages is None

    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    @pytest.mark.parametrize('languages', ['fra', [], ['fra', 3]])
    def test_languages_must_be_a_list_of_codes(
            self, tmp_path: Path, languages: Any) -> None:
        path = write(tmp_path, [{'stem': 's', 'pdf': 's.pdf',
                                 'languages': languages}])
        with pytest.raises(ValueError):
            load_manifest(path)

    def test_order_is_kept(self, tmp_path: Path) -> None:
        path = write(tmp_path, [{'stem': s, 'pdf': f'{s}.pdf'}
                                for s in ('z', 'a', 'm')])
        assert [e.stem for e in load_manifest(path)] == ['z', 'a', 'm']

    @pytest.mark.parametrize('documents,version', [
        ([{'stem': 'a', 'pdf': 'a.pdf'}], 2),
        ([{'stem': 'a'}], 1),
        ([{'pdf': 'a.pdf'}], 1),
        ([{'stem': 'a', 'pdf': 'a.pdf'}, {'stem': 'a', 'pdf': 'b.pdf'}], 1),
    ])
    def test_rejects(self, tmp_path: Path, documents: List[Dict[str, Any]],
                     version: int) -> None:
        with pytest.raises(ValueError):
            load_manifest(write(tmp_path, documents, version))
