"""Tests for bin/ocr_bakeoff_docling.py.

Docling itself is not installed in skol3.14, so these tests use a fake
converter; ``test_build_converter`` runs only where Docling is
importable (the docling3.14 env).
"""

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_docling import (  # noqa: E402
    build_converter, build_parser, convert_all, main, pipeline_settings)
from ocr_bakeoff_manifest import Entry  # noqa: E402


class FakeDocument:
    def __init__(self, name: str, pages: int) -> None:
        self.name = name
        self.pages = {i + 1: object() for i in range(pages)}
        self.pictures: List[Any] = []

    def export_to_markdown(self) -> str:
        return f'# {self.name}\n'

    def export_to_dict(self) -> Dict[str, Any]:
        return {'name': self.name}


class FakeConverter:
    """Stands in for DocumentConverter; fails on PDFs named bad.pdf."""

    def __init__(self, scan: bool, built: List[bool]) -> None:
        self.scan = scan
        built.append(scan)

    def convert(self, source: Path) -> Any:
        if Path(source).name == 'bad.pdf':
            raise RuntimeError('cannot parse')

        class Result:
            document = FakeDocument(Path(source).stem, 3)
        return Result()


def factory(built: List[bool]) -> Callable[..., FakeConverter]:
    """A converter factory taking ``(scan, languages)``, as
    ``build_converter`` does."""
    def make(scan: bool,
             languages: Optional[Tuple[str, ...]] = None) -> FakeConverter:
        return FakeConverter(scan, built)
    return make


class TestPipelineSettings:
    def test_digital(self) -> None:
        assert pipeline_settings(False) == {
            'do_ocr': True, 'ocr_engine': 'auto',
            'do_table_structure': True,
            'generate_picture_images': True, 'images_scale': 2.0}

    def test_scan_forces_tesseract(self) -> None:
        # Sydowia and Annales Mycologici are largely German and French
        # (operator, 2026-12-02).
        assert pipeline_settings(True) == {
            'do_ocr': True, 'ocr_engine': 'tesseract',
            'languages': ['eng', 'lat', 'fra', 'deu'],
            'force_full_page_ocr': True,
            'do_table_structure': True,
            'generate_picture_images': True, 'images_scale': 2.0}

    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    def test_scan_languages_from_the_manifest(self) -> None:
        settings = pipeline_settings(True, ('deu', 'lat'))
        assert settings['languages'] == ['deu', 'lat']
        assert settings['ocr_engine'] == 'tesseract'

    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    def test_digital_ignores_languages(self) -> None:
        """RapidOCR reads only regions without a text layer."""
        assert pipeline_settings(False, ('deu',)) == pipeline_settings(False)


class TestConvertAll:
    def test_writes_markdown_json_and_timings(self, tmp_path: Path) -> None:
        built: List[bool] = []
        entries = [Entry('a', tmp_path / 'a.pdf'),
                   Entry('b', tmp_path / 'b.pdf', scan=True),
                   Entry('c', tmp_path / 'c.pdf')]
        out = tmp_path / 'out'
        result = convert_all(entries, out,
                             factory(built))
        assert sorted(result) == ['a', 'b', 'c']
        assert result['a']['pages'] == 3
        assert result['a']['seconds'] >= 0
        assert (out / 'a.md').read_text() == '# a\n'
        assert json.loads((out / 'b.docling.json').read_text()) == {
            'name': 'b'}
        # Every converted document gets a figure index, even an empty one.
        assert json.loads((out / 'a.figures.json').read_text()) == []
        # One converter per scan value, built once.
        assert sorted(built) == [False, True]

    def test_one_failure_does_not_stop_the_rest(self,
                                                tmp_path: Path) -> None:
        entries = [Entry('bad', tmp_path / 'bad.pdf'),
                   Entry('ok', tmp_path / 'ok.pdf')]
        result = convert_all(entries, tmp_path,
                             factory([]))
        assert result['bad'] == {'error': 'cannot parse'}
        assert result['ok']['pages'] == 3


class TestConvertAllLanguages:
    @pytest.mark.xfail(strict=True, reason='languages not implemented')
    def test_one_converter_per_scan_and_languages(
            self, tmp_path: Path) -> None:
        built: List[Any] = []

        def make(scan: bool, languages: Optional[Tuple[str, ...]]) -> Any:
            built.append((scan, languages))
            return FakeConverter(scan, [])
        entries = [Entry('a', tmp_path / 'a.pdf'),
                   Entry('b', tmp_path / 'b.pdf', scan=True),
                   Entry('c', tmp_path / 'c.pdf', scan=True,
                         languages=('deu', 'lat')),
                   Entry('d', tmp_path / 'd.pdf', scan=True,
                         languages=('deu', 'lat')),
                   Entry('e', tmp_path / 'e.pdf', scan=True,
                         languages=('fra', 'lat'))]
        result = convert_all(entries, tmp_path / 'out', make)
        assert sorted(result) == ['a', 'b', 'c', 'd', 'e']
        assert sorted(built, key=repr) == sorted(
            [(False, None), (True, None), (True, ('deu', 'lat')),
             (True, ('fra', 'lat'))], key=repr)


class TestCli:
    def test_parser_is_strict(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--manifest', 'm', '--out-dir', 'o',
                                       '--nope'])

    def test_main_writes_timings(self, tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'a.pdf'}]}))
        monkeypatch.setattr('ocr_bakeoff_docling.build_converter',
                            factory([]))
        assert main(['--manifest', str(manifest),
                     '--out-dir', str(tmp_path / 'out')]) == 0
        timings = json.loads((tmp_path / 'out' / 'timings.json').read_text())
        assert timings['a']['pages'] == 3

    def test_main_fails_when_every_document_fails(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'bad', 'pdf': 'bad.pdf'}]}))
        monkeypatch.setattr('ocr_bakeoff_docling.build_converter',
                            factory([]))
        assert main(['--manifest', str(manifest),
                     '--out-dir', str(tmp_path / 'out')]) == 1


class TestVramLimit:
    def _manifest(self, tmp_path: Path) -> Path:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'a.pdf'}]}))
        return manifest

    def test_limit_is_set_before_converting(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        events: List[Any] = []

        def limit(gib: float) -> float:
            events.append(('limit', gib))
            return 0.5
        monkeypatch.setattr('ocr_bakeoff_docling.limit_torch_vram', limit)

        def converter(scan: bool, languages: Optional[Tuple[str, ...]] = None,
                      ) -> FakeConverter:
            events.append('converter')
            return FakeConverter(scan, [])
        monkeypatch.setattr('ocr_bakeoff_docling.build_converter', converter)
        assert main(['--manifest', str(self._manifest(tmp_path)),
                     '--out-dir', str(tmp_path / 'out'),
                     '--vram-limit-gib', '22']) == 0
        assert events == [('limit', 22.0), 'converter']

    def test_no_limit_by_default(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def never(gib: float) -> float:
            raise AssertionError('no limit was asked for')
        monkeypatch.setattr('ocr_bakeoff_docling.limit_torch_vram', never)
        monkeypatch.setattr('ocr_bakeoff_docling.build_converter',
                            factory([]))
        assert main(['--manifest', str(self._manifest(tmp_path)),
                     '--out-dir', str(tmp_path / 'out')]) == 0
        assert build_parser().parse_args(
            ['--manifest', 'm', '--out-dir', 'o']).vram_limit_gib is None


def test_build_converter() -> None:
    pytest.importorskip('docling')
    for scan in (False, True):
        assert hasattr(build_converter(scan), 'convert')


@pytest.mark.xfail(strict=True, reason='languages not implemented')
def test_build_converter_with_languages() -> None:
    pytest.importorskip('docling')
    converter = build_converter(True, ('deu', 'lat'))
    assert hasattr(converter, 'convert')
