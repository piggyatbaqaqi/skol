"""Tests for bin/ocr_bakeoff_summary.py.

Batches are built in tmp_path in the layout ocr_bakeoff_run.py writes:
``<batch>/batch.json`` and ``<batch>/<config>/{run.json,scores.json}``.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_summary import (  # noqa: E402
    ConfigRun, build_parser, load_batch, main, merge, pages_per_min, pool,
    render_markdown, shared_docs, summarize)

# Skeleton only, until the operator approves these tests.
pytestmark = pytest.mark.xfail(strict=True, raises=NotImplementedError)


def score(sec: tuple = (1, 2), tsec: Optional[tuple] = None,
          taxon: tuple = (0, 4), cells: tuple = (5, 10),
          captions: tuple = (1, 0, 1), reading: tuple = (3, 4, 0.5),
          words: tuple = (0.6, 0.9)) -> Dict[str, Any]:
    """An ocr_bakeoff_score.score result.  Pairs are (found, total);
    ``captions`` is (separate, merged, missing); ``reading`` is
    (found, total, pairwise_order); ``words`` is (precision, recall)."""
    headings = {'sec': {'total': sec[1], 'as_heading': sec[0],
                        'at_block_start': sec[0], 'at_line_start': sec[0]}}
    if tsec is not None:
        headings['treatment-sec'] = {
            'total': tsec[1], 'as_heading': tsec[0],
            'at_block_start': tsec[1], 'at_line_start': tsec[1]}
    return {
        'headings': headings,
        'italics': {'all': {'total': taxon[1] * 2, 'found': taxon[0]},
                    'taxon': {'total': taxon[1], 'found': taxon[0]}},
        'reading_order': {'total': reading[1], 'found': reading[0],
                          'pairwise_order': reading[2]},
        'tables': {'truth_tables': 1, 'output_tables': 1,
                   'cells_total': cells[1], 'cells_found': cells[0]},
        'captions': {'total': sum(captions), 'separate': captions[0],
                     'merged': captions[1], 'missing': captions[2]},
        'words': {'precision': words[0], 'recall': words[1]}}


def write_batch(root: Path, name: str,
                configs: Dict[str, Dict[str, Any]]) -> Path:
    """``configs`` maps a config to {'scores': ..., 'seconds': ...,
    'pages': ...}."""
    batch = root / name
    batch.mkdir(parents=True)
    (batch / 'batch.json').write_text(json.dumps(
        {'configs': list(configs)}))
    (batch / 'modal_done.json').write_text('{"returncode": 0}')
    for config, data in configs.items():
        out = batch / config
        out.mkdir()
        seconds = data.get('seconds')
        pages = data.get('pages', 10)
        (out / 'run.json').write_text(json.dumps({
            'config': config, 'returncode': 0, 'seconds': seconds,
            'pages': pages,
            'pages_per_min': pages / seconds * 60 if seconds else None}))
        (out / 'scores.json').write_text(json.dumps(data['scores']))
    return batch


class TestLoadBatch:

    def test_reads_each_config(self, tmp_path: Path) -> None:
        batch = write_batch(tmp_path, 'a', {
            'baseline': {'scores': {'d1': score()}, 'pages': 7},
            'docling': {'scores': {'d1': score(), 'd2': score()},
                        'seconds': 60.0, 'pages': 7}})
        runs = load_batch(batch)
        assert sorted(runs) == ['baseline', 'docling']
        assert runs['docling'] == ConfigRun(
            'docling', {'d1': score(), 'd2': score()}, 60.0, 7)
        assert runs['baseline'].seconds is None

    def test_ignores_files_and_dirs_without_run_json(
            self, tmp_path: Path) -> None:
        batch = write_batch(tmp_path, 'a', {
            'docling': {'scores': {'d1': score()}, 'seconds': 1.0}})
        (batch / 'stray').mkdir()
        assert list(load_batch(batch)) == ['docling']

    def test_a_config_without_scores_has_none(self, tmp_path: Path) -> None:
        """A tool that wrote no TaxPub-scored output still loads."""
        batch = write_batch(tmp_path, 'a', {
            'granite': {'scores': {}, 'seconds': 1.0}})
        (batch / 'granite' / 'scores.json').unlink()
        assert load_batch(batch)['granite'].scores == {}


class TestMerge:

    def test_same_config_unions_documents_and_adds_time(self) -> None:
        pilot = {'granite': ConfigRun('granite', {'d1': score()}, 60.0, 5)}
        rest = {'granite': ConfigRun('granite', {'d2': score()}, 120.0, 10),
                'docling': ConfigRun('docling', {'d1': score()}, 6.0, 5)}
        merged = merge([pilot, rest])
        assert merged['granite'] == ConfigRun(
            'granite', {'d1': score(), 'd2': score()}, 180.0, 15)
        assert merged['docling'] == rest['docling']

    def test_untimed_stays_untimed(self) -> None:
        one = {'baseline': ConfigRun('baseline', {'d1': score()}, None, 5)}
        two = {'baseline': ConfigRun('baseline', {'d2': score()}, None, 5)}
        assert merge([one, two])['baseline'].seconds is None

    def test_a_document_scored_twice_is_an_error(self) -> None:
        one = {'granite': ConfigRun('granite', {'d1': score()}, 1.0, 5)}
        two = {'granite': ConfigRun('granite', {'d1': score()}, 1.0, 5)}
        with pytest.raises(ValueError, match='d1'):
            merge([one, two])


class TestSharedDocs:

    def test_only_documents_every_config_scored(self) -> None:
        runs = {'docling': ConfigRun('docling', {'d3': {}, 'd1': {},
                                                 'd2': {}}),
                'granite': ConfigRun('granite', {'d2': {}, 'd1': {}})}
        assert shared_docs(runs) == ['d1', 'd2']

    def test_no_runs_no_documents(self) -> None:
        assert shared_docs({}) == []


class TestPool:

    def test_counts_are_pooled_not_averaged(self) -> None:
        """1/2 and 3/8 pool to 4/10 = 0.40, not their mean 0.4375."""
        scores = {'d1': score(sec=(1, 2)), 'd2': score(sec=(3, 8))}
        assert pool(scores, ['d1', 'd2'])['headings.sec.as_heading'] == (
            pytest.approx(0.4))

    def test_only_the_named_documents_count(self) -> None:
        scores = {'d1': score(cells=(5, 10)), 'd2': score(cells=(0, 90))}
        assert pool(scores, ['d1'])['tables.cells'] == pytest.approx(0.5)

    def test_every_measure(self) -> None:
        scores = {'d1': score(sec=(1, 2), tsec=(0, 4), taxon=(1, 4),
                              cells=(5, 10), captions=(2, 1, 1),
                              reading=(3, 4, 0.5), words=(0.6, 0.9)),
                  'd2': score(sec=(2, 2), tsec=(1, 6), taxon=(0, 6),
                              cells=(5, 10), captions=(4, 0, 0),
                              reading=(4, 4, 1.0), words=(0.8, 1.0))}
        pooled = pool(scores, ['d1', 'd2'])
        assert pooled == pytest.approx({
            'headings.sec.as_heading': 3 / 4,
            'headings.sec.at_block_start': 3 / 4,
            'headings.treatment-sec.as_heading': 1 / 10,
            'headings.treatment-sec.at_block_start': 10 / 10,
            'italics.all': 1 / 20,
            'italics.taxon': 1 / 10,
            'reading_order.found': 7 / 8,
            'reading_order.pairwise_order': 0.75,
            'tables.cells': 10 / 20,
            'captions.separate': 6 / 8,
            'captions.merged': 1 / 8,
            'captions.missing': 1 / 8,
            'words.precision': 0.7,
            'words.recall': 0.95})

    def test_a_heading_kind_one_document_lacks(self) -> None:
        """IMA Fungus articles have no treatment-sec headings."""
        scores = {'d1': score(tsec=(1, 4)), 'd2': score()}
        assert pool(scores, ['d1', 'd2'])[
            'headings.treatment-sec.as_heading'] == pytest.approx(0.25)

    def test_nothing_to_measure_is_none(self) -> None:
        scores = {'d1': score(cells=(0, 0))}
        pooled = pool(scores, ['d1'])
        assert pooled['tables.cells'] is None
        assert pooled['headings.treatment-sec.as_heading'] is None

    def test_no_documents_all_none(self) -> None:
        assert set(pool({'d1': score()}, []).values()) == {None}


class TestPagesPerMin:

    def test_rate(self) -> None:
        assert pages_per_min(ConfigRun('granite', {}, 120.0, 10)) == (
            pytest.approx(5.0))

    @pytest.mark.parametrize('seconds', [None, 0.0])
    def test_untimed(self, seconds: Optional[float]) -> None:
        assert pages_per_min(ConfigRun('baseline', {}, seconds, 10)) is None


def two_configs() -> Dict[str, ConfigRun]:
    return {'granite': ConfigRun('granite', {'d1': score(cells=(1, 4))},
                                 600.0, 20),
            'docling': ConfigRun('docling',
                                 {'d1': score(cells=(3, 4)),
                                  'd2': score(cells=(0, 4))}, 6.0, 30)}


class TestSummarize:

    def test_shape(self) -> None:
        summary = summarize(two_configs())
        assert summary['documents'] == ['d1']
        assert sorted(summary['configs']) == ['docling', 'granite']
        docling = summary['configs']['docling']
        assert docling['measures']['tables.cells'] == pytest.approx(0.75)
        assert docling['pages_per_min'] == pytest.approx(300.0)

    def test_json_ready(self) -> None:
        json.dumps(summarize(two_configs()))


class TestRenderMarkdown:

    def lines(self) -> List[str]:
        runs = two_configs()
        runs['baseline'] = ConfigRun('baseline', {'d1': score(cells=(0, 0))},
                                     None, 20)
        return render_markdown(summarize(runs)).splitlines()

    def row(self, start: str) -> List[str]:
        line = next(x for x in self.lines() if x.startswith(f'| {start}'))
        return [c.strip() for c in line.strip('|').split('|')]

    def test_columns_follow_the_runner_order(self) -> None:
        """ocr_bakeoff_run.CONFIGS: baseline, docling, olmocr, granite;
        a configuration that did not run has no column."""
        header = next(x for x in self.lines() if x.startswith('|'))
        cells = [c.strip() for c in header.strip('|').split('|')]
        assert cells[1:] == ['baseline', 'docling', 'granite']

    def test_says_how_many_documents(self) -> None:
        assert any('1 document' in line for line in self.lines()
                   if not line.startswith('|'))

    def test_values_two_places_and_none_as_a_dash(self) -> None:
        assert self.row('Table cells')[1:] == ['–', '0.75', '0.25']

    def test_speed_row(self) -> None:
        assert self.row('Pages/min')[1:] == ['–', '300.0', '2.0']


class TestCli:

    def batches(self, tmp_path: Path) -> List[str]:
        a = write_batch(tmp_path, 'a', {
            'docling': {'scores': {'d1': score(), 'd2': score()},
                        'seconds': 6.0}})
        b = write_batch(tmp_path, 'b', {
            'granite': {'scores': {'d1': score()}, 'seconds': 600.0}})
        return [str(a), str(b)]

    def test_markdown_by_default(self, tmp_path: Path,
                                 capsys: pytest.CaptureFixture) -> None:
        assert main(self.batches(tmp_path)) == 0
        out = capsys.readouterr().out
        assert '| docling' in out or 'docling |' in out
        assert 'granite' in out

    def test_json(self, tmp_path: Path,
                  capsys: pytest.CaptureFixture) -> None:
        assert main([*self.batches(tmp_path), '--format', 'json']) == 0
        assert json.loads(capsys.readouterr().out)['documents'] == ['d1']

    def test_no_shared_documents_is_an_error(
            self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        a = write_batch(tmp_path, 'a', {
            'docling': {'scores': {'d1': score()}, 'seconds': 1.0}})
        b = write_batch(tmp_path, 'b', {
            'granite': {'scores': {'d2': score()}, 'seconds': 1.0}})
        assert main([str(a), str(b)]) == 1
        assert 'no document' in capsys.readouterr().err.lower()

    def test_parsing_is_strict(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([str(tmp_path), '--no-such-flag'])

    def test_needs_a_batch(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([])
