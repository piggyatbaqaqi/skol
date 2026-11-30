"""Tests for bin/ocr_bakeoff_figures.py."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, List

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_figures import (  # noqa: E402
    Figure, crop_box, docling_figures, figure_count, write_figures)


def image(width: int = 4, height: int = 3) -> Any:
    return Image.new('RGB', (width, height), (200, 10, 10))


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestWriteFigures:
    def test_writes_pngs_and_index(self, tmp_path: Path) -> None:
        index = write_figures('doc', tmp_path, [
            Figure(image(), 2, (10.0, 20.0, 110.0, 220.0), 'Figure 1. A.'),
            Figure(image(5, 6), 4)])
        assert [e['file'] for e in index] == [
            'doc.figures/fig001.png', 'doc.figures/fig002.png']
        first = index[0]
        assert first['page'] == 2
        assert first['bbox'] == [10.0, 20.0, 110.0, 220.0]
        assert first['caption'] == 'Figure 1. A.'
        assert (first['width'], first['height']) == (4, 3)
        data = (tmp_path / first['file']).read_bytes()
        assert first['sha256'] == hashlib.sha256(data).hexdigest()
        assert Image.open(tmp_path / first['file']).size == (4, 3)
        assert index[1]['bbox'] is None and index[1]['caption'] == ''
        assert json.loads(
            (tmp_path / 'doc.figures.json').read_text()) == index

    def test_no_figures_writes_an_empty_index(self, tmp_path: Path) -> None:
        assert write_figures('doc', tmp_path, []) == []
        assert json.loads((tmp_path / 'doc.figures.json').read_text()) == []
        assert not (tmp_path / 'doc.figures').exists()


class FakeBox:
    def __init__(self, left: float, top: float, right: float,
                 bottom: float) -> None:
        self.l, self.t, self.r, self.b = left, top, right, bottom

    def to_top_left_origin(self, page_height: float) -> 'FakeBox':
        """The fake's boxes are bottom-left; flip them as Docling does."""
        return FakeBox(self.l, page_height - self.t, self.r,
                       page_height - self.b)


class FakeProv:
    def __init__(self, page_no: int, bbox: FakeBox) -> None:
        self.page_no, self.bbox = page_no, bbox


class FakePicture:
    def __init__(self, img: Any, page_no: int, caption: str) -> None:
        self.img = img
        self.prov = [FakeProv(page_no, FakeBox(10, 700, 110, 500))]
        self.caption = caption

    def get_image(self, doc: Any) -> Any:
        return self.img

    def caption_text(self, doc: Any) -> str:
        return self.caption


class FakeSize:
    height = 800.0


class FakePage:
    size = FakeSize()


class FakeDocument:
    def __init__(self, pictures: List[FakePicture]) -> None:
        self.pictures = pictures
        self.pages = {1: FakePage(), 3: FakePage()}


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestDoclingFigures:
    def test_converts_pictures(self) -> None:
        img = image()
        figures = docling_figures(FakeDocument([
            FakePicture(img, 3, 'Figure 2. B.')]))
        assert figures == [Figure(img, 3, (10, 100, 110, 300),
                                  'Figure 2. B.')]

    def test_skips_pictures_without_an_image(self) -> None:
        assert docling_figures(FakeDocument([
            FakePicture(None, 1, 'x')])) == []


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestCropBox:
    def test_scales_page_units_to_pixels(self) -> None:
        page = Image.new('RGB', (200, 400))
        page.paste((255, 0, 0), (20, 40, 60, 120))
        crop = crop_box(page, (10, 20, 30, 60), (100, 200))
        assert crop.size == (40, 80)
        assert crop.getpixel((0, 0)) == (255, 0, 0)

    def test_clamps_to_the_image(self) -> None:
        page = Image.new('RGB', (100, 100))
        assert crop_box(page, (-5, 90, 120, 130), (100, 100)).size == (
            100, 10)


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestFigureCount:
    def test_counts_the_index(self, tmp_path: Path) -> None:
        write_figures('doc', tmp_path, [Figure(image(), 1)] * 3)
        assert figure_count(tmp_path, 'doc') == 3

    def test_empty_index_is_zero(self, tmp_path: Path) -> None:
        write_figures('doc', tmp_path, [])
        assert figure_count(tmp_path, 'doc') == 0

    def test_no_index_is_none(self, tmp_path: Path) -> None:
        assert figure_count(tmp_path, 'doc') is None


def test_figure_is_importable_without_pillow_use() -> None:
    """Figure is a plain dataclass; the image is opaque to it."""
    assert Figure('not an image', 1).caption == ''


@pytest.fixture(autouse=True)
def _no_cwd_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
