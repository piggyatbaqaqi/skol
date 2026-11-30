"""Tests for bin/ocr_bakeoff_granite.py.

The model, the PDF renderer and the DocLang reader are passed in, so
these tests run anywhere; the tests that need docling-core or pypdfium2
run only in the docling3.14 env.
"""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree
from typing import Any, Dict, List

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_figures import Figure  # noqa: E402
from ocr_bakeoff_granite import (  # noqa: E402
    DEFAULT_MODEL, build_parser, convert_all, deserialize, granite_figures,
    granite_settings, join_doclang, main, render_pages)
from ocr_bakeoff_manifest import Entry  # noqa: E402


class FakeBox:
    def __init__(self, left: float, top: float, right: float,
                 bottom: float) -> None:
        self.l, self.t, self.r, self.b = left, top, right, bottom

    def to_top_left_origin(self, page_height: float) -> 'FakeBox':
        return self


class FakeProv:
    def __init__(self, page_no: int, bbox: FakeBox) -> None:
        self.page_no, self.bbox = page_no, bbox


class FakePicture:
    def __init__(self, page_no: int, bbox: FakeBox, caption: str) -> None:
        self.prov = [FakeProv(page_no, bbox)]
        self.caption = caption

    def caption_text(self, doc: Any) -> str:
        return self.caption


class FakeSize:
    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height


class FakePage:
    def __init__(self, width: float, height: float) -> None:
        self.size = FakeSize(width, height)


class FakeDocument:
    """What ``read`` returns: pages and pictures from the DocLang."""

    def __init__(self, doclangs: List[str]) -> None:
        self.doclangs = doclangs
        self.pages = {i + 1: FakePage(512, 512)
                      for i in range(len(doclangs))}
        self.pictures = [FakePicture(2, FakeBox(0, 0, 256, 128), 'Fig. 1')
                         ] if len(doclangs) > 1 else []

    def export_to_markdown(self) -> str:
        return '\n\n'.join(self.doclangs)

    def export_to_dict(self) -> Dict[str, Any]:
        return {'pages': len(self.doclangs)}


def fake_render(pdf: Path) -> List[Any]:
    if pdf.name == 'bad.pdf':
        raise RuntimeError('cannot render')
    pages = 2 if pdf.name.startswith('two') else 1
    return [Image.new('RGB', (1024, 1024), (i, 0, 0)) for i in range(pages)]


def fake_generate(image: Any) -> str:
    return f'<doclang>page {image.getpixel((0, 0))[0]}</doclang>'


class TestSettings:
    def test_defaults(self) -> None:
        assert granite_settings() == {
            'model': DEFAULT_MODEL, 'dpi': 144, 'prompt': '<doclang>',
            'do_sample': False, 'max_new_tokens': 16384}

    def test_model_is_recorded(self) -> None:
        assert granite_settings('ibm-granite/granite-docling-v2-500m')[
            'model'] == 'ibm-granite/granite-docling-v2-500m'


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestJoinDoclang:
    def test_one_root_with_page_breaks(self) -> None:
        joined = join_doclang(['<doclang><text>a</text></doclang>',
                               '<doclang><text>b</text></doclang>'])
        assert joined == ('<doclang><text>a</text><page_break/>'
                          '<text>b</text></doclang>')
        assert ElementTree.fromstring(joined).tag == 'doclang'

    def test_single_page(self) -> None:
        assert join_doclang(['<doclang>x</doclang>']) == '<doclang>x</doclang>'

    def test_no_pages(self) -> None:
        assert join_doclang([]) == '<doclang></doclang>'

    def test_rejects_a_page_without_its_root(self) -> None:
        with pytest.raises(ValueError):
            join_doclang(['<text>truncated'])


class TestGraniteFigures:
    def test_crops_in_page_units(self) -> None:
        page2 = Image.new('RGB', (1024, 1024))
        figures = granite_figures(FakeDocument(['a', 'b']),
                                  [Image.new('RGB', (1024, 1024)), page2])
        assert len(figures) == 1
        figure = figures[0]
        assert (figure.page, figure.bbox, figure.caption) == (
            2, (0, 0, 256, 128), 'Fig. 1')
        # 512-unit page rendered at 1024 px: the crop doubles.
        assert figure.image.size == (512, 256)

    def test_no_pictures(self) -> None:
        assert granite_figures(FakeDocument(['a']),
                               [Image.new('RGB', (8, 8))]) == []


class TestConvertAll:
    @pytest.mark.xfail(strict=True, reason='doclang.xml not written yet')
    def test_writes_outputs(self, tmp_path: Path) -> None:
        entries = [Entry('one', tmp_path / 'one.pdf'),
                   Entry('two', tmp_path / 'two.pdf', scan=True)]
        result = convert_all(entries, tmp_path, fake_generate, fake_render,
                             FakeDocument)
        assert result['one']['pages'] == 1
        assert result['two']['pages'] == 2
        assert result['two']['seconds'] >= 0
        assert (tmp_path / 'two.md').read_text() == (
            '<doclang>page 0</doclang>\n\n<doclang>page 1</doclang>')
        assert (tmp_path / 'two.doclang.xml').read_text() == (
            '<doclang>page 0<page_break/>page 1</doclang>')
        assert not (tmp_path / 'two.doclang.json').exists()
        assert json.loads((tmp_path / 'two.docling.json').read_text()) == {
            'pages': 2}
        assert len(json.loads(
            (tmp_path / 'two.figures.json').read_text())) == 1
        assert json.loads((tmp_path / 'one.figures.json').read_text()) == []

    def test_one_failure_does_not_stop_the_rest(self,
                                                tmp_path: Path) -> None:
        entries = [Entry('bad', tmp_path / 'bad.pdf'),
                   Entry('one', tmp_path / 'one.pdf')]
        result = convert_all(entries, tmp_path, fake_generate, fake_render,
                             FakeDocument)
        assert result['bad'] == {'error': 'cannot render'}
        assert result['one']['pages'] == 1


class TestCli:
    def test_parser(self) -> None:
        args = build_parser().parse_args(['--manifest', 'm',
                                          '--out-dir', 'o'])
        assert args.model == DEFAULT_MODEL
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--manifest', 'm', '--out-dir', 'o',
                                       '--model', 'granite-docling-v2-2b-mlx'])

    def test_main(self, tmp_path: Path,
                  monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'one', 'pdf': 'one.pdf'}]}))
        monkeypatch.setattr('ocr_bakeoff_granite.build_generator',
                            lambda model: fake_generate)
        monkeypatch.setattr('ocr_bakeoff_granite.render_pages', fake_render)
        monkeypatch.setattr('ocr_bakeoff_granite.deserialize', FakeDocument)
        out = tmp_path / 'out'
        assert main(['--manifest', str(manifest), '--out-dir', str(out)]) == 0
        assert json.loads((out / 'timings.json').read_text())['one'][
            'pages'] == 1

    def test_main_fails_when_every_document_fails(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'bad', 'pdf': 'bad.pdf'}]}))
        monkeypatch.setattr('ocr_bakeoff_granite.build_generator',
                            lambda model: fake_generate)
        monkeypatch.setattr('ocr_bakeoff_granite.render_pages', fake_render)
        assert main(['--manifest', str(manifest),
                     '--out-dir', str(tmp_path / 'out')]) == 1


def test_deserialize_numbers_pages() -> None:
    pytest.importorskip('docling_core')
    page = ('<doclang><text><location value="10"/><location value="10"/>'
            '<location value="100"/><location value="20"/>{}</text>'
            '</doclang>')
    document = deserialize([page.format('first'), page.format('second')])
    assert sorted(document.pages) == [1, 2]
    markdown = document.export_to_markdown()
    assert markdown.index('first') < markdown.index('second')


def test_render_pages() -> None:
    pytest.importorskip('pypdfium2')
    pdf = Path('/data/skol/ocr-bakeoff/smoke/pdfs/taxpub_mycokeys2018.pdf')
    if not pdf.is_file():
        pytest.skip('smoke PDF not present')
    pages = render_pages(pdf)
    assert len(pages) == 18
    assert pages[0].mode == 'RGB'
    # The page is 467.7 x 680.3 pt: 935.4 x 1360.6 px at 144 DPI, which
    # pdfium rounds up.
    assert (pages[0].width, pages[0].height) == (936, 1361)


def test_figure_is_shared() -> None:
    assert Figure is __import__('ocr_bakeoff_figures').Figure
