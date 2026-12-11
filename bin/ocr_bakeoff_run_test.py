"""Tests for bin/ocr_bakeoff_run.py.

No tool or GPU is touched: the subprocess runner, the GPU sampler and
the clock are replaced by fakes.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ocr_bakeoff_run  # noqa: E402
from gpu_clock import ClockSummary  # noqa: E402
from ocr_bakeoff_docling import (  # noqa: E402
    TESSERACT_LANGUAGES, pipeline_settings)
from ocr_bakeoff_granite import granite_settings  # noqa: E402
from ocr_bakeoff_manifest import Entry  # noqa: E402
from ocr_bakeoff_run import (  # noqa: E402
    OLMOCR_SETTINGS, batch_dir, build_parser, collect_outputs, main,
    page_count, run_config, score_outputs, sha256, summary_dict,
    tool_command, tool_env)
from vram_limit import vram_fraction  # noqa: E402

BIN = Path(ocr_bakeoff_run.__file__).resolve().parent
REPO = BIN.parent

PARA = ('Hygrocybe is a genus of brightly coloured waxcap mushrooms that '
        'fruit in grassland.')
XML = (f'<article><body><sec><title>Introduction</title><p>{PARA}</p>'
       '</sec></body></article>').encode()


def make_pdf(path: Path, pages: int) -> Path:
    import pymupdf
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path


@pytest.fixture
def entries(tmp_path: Path) -> List[Entry]:
    """Two two-page PDFs; ``a`` has XML and baseline text."""
    (tmp_path / 'a.xml').write_bytes(XML)
    (tmp_path / 'a.txt').write_text('Introduction\n' + PARA + '\n')
    return [Entry('a', make_pdf(tmp_path / 'pdfs' / 'a.pdf', 2),
                  tmp_path / 'a.xml', tmp_path / 'a.txt'),
            Entry('b', make_pdf(tmp_path / 'pdfs' / 'b.pdf', 2),
                  scan=True)]


class FakeSampler:
    """GpuSampler stand-in with a fixed summary."""

    def __init__(self, summary: ClockSummary) -> None:
        self._summary = summary
        self.paths: List[Path] = []

    def __call__(self, path: Path) -> 'FakeSampler':
        self.paths.append(path)
        return self

    def __enter__(self) -> 'FakeSampler':
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def summary(self) -> ClockSummary:
        return self._summary


THROTTLED = ClockSummary(10, 8, 225.0, 225.0, 225.0, 20000.0, 24463.0)
IDLE_ONLY = ClockSummary(10, 0, None, None, None, 15.0, 24463.0)
# An L40S: 30 GB in use is over a 22 GiB limit.
L40S_MIB = 46068.0
L40S_OVER = ClockSummary(10, 8, 2400.0, 2300.0, 2500.0, 30000.0, L40S_MIB)


def clock(*times: float) -> Any:
    ticks: Iterator[float] = iter(times)
    return lambda: next(ticks)


class FakeRun:
    """subprocess.run stand-in that writes Docling-style outputs."""

    def __init__(self, returncode: int = 0,
                 stems: tuple = ('a', 'b'),
                 figures: Optional[Dict[str, int]] = None) -> None:
        self.returncode = returncode
        self.stems = stems
        self.figures = figures or {}
        self.commands: List[List[str]] = []
        self.kwargs: List[Dict[str, Any]] = []

    def __call__(self, cmd: List[str], **kwargs: Any) -> Any:
        self.commands.append(cmd)
        self.kwargs.append(kwargs)
        out = Path(cmd[cmd.index('--out-dir') + 1])
        out.mkdir(parents=True, exist_ok=True)
        for stem in self.stems:
            (out / f'{stem}.md').write_text(f'## Introduction\n\n{PARA}\n')
        for stem, count in self.figures.items():
            (out / f'{stem}.figures.json').write_text(
                json.dumps([{'file': f'fig{i:03d}.png'}
                            for i in range(count)]))

        class Done:
            returncode = self.returncode
        return Done()


class TestBatchDir:
    def test_named_by_start_time(self, tmp_path: Path) -> None:
        started = datetime(2026, 11, 30, 14, 15, 2)
        path = batch_dir(tmp_path / 'runs', started)
        assert path == tmp_path / 'runs' / '20261130T141502'
        assert path.is_dir()

    def test_never_reuses_a_directory(self, tmp_path: Path) -> None:
        started = datetime(2026, 11, 30, 14, 15, 2)
        first = batch_dir(tmp_path, started)
        (first / 'keep').write_text('earlier run')
        second = batch_dir(tmp_path, started)
        third = batch_dir(tmp_path, started)
        assert second.name == '20261130T141502-2'
        assert third.name == '20261130T141502-3'
        assert (first / 'keep').read_text() == 'earlier run'


class TestHelpers:
    def test_page_count(self, tmp_path: Path) -> None:
        assert page_count(make_pdf(tmp_path / 'x.pdf', 3)) == 3

    def test_sha256(self, tmp_path: Path) -> None:
        (tmp_path / 'f').write_bytes(b'abc')
        assert sha256(tmp_path / 'f') == hashlib.sha256(b'abc').hexdigest()

    def test_summary_dict(self) -> None:
        assert summary_dict(THROTTLED) == {
            'samples': 10, 'busy_samples': 8, 'mean_sm_mhz': 225.0,
            'min_sm_mhz': 225.0, 'max_sm_mhz': 225.0,
            'peak_vram_mib': 20000.0, 'vram_total_mib': 24463.0}


class TestToolCommand:
    def test_docling(self, tmp_path: Path, entries: List[Entry]) -> None:
        cmd = tool_command('docling', tmp_path / 'm.json', entries,
                           tmp_path / 'out')
        assert cmd is not None
        assert cmd[:6] == ['conda', 'run', '-n', 'docling3.14',
                           '--no-capture-output', 'python']
        assert cmd[6].endswith('ocr_bakeoff_docling.py')
        assert Path(cmd[6]).is_file()
        assert cmd[7:] == ['--manifest', str(tmp_path / 'm.json'),
                           '--out-dir', str(tmp_path / 'out')]

    def test_olmocr(self, tmp_path: Path, entries: List[Entry]) -> None:
        cmd = tool_command('olmocr', tmp_path / 'm.json', entries,
                           tmp_path / 'out')
        assert cmd == [
            'conda', 'run', '-n', 'olmocr3.13', '--no-capture-output',
            'python', '-m', 'olmocr.pipeline',
            str(tmp_path / 'out' / 'workspace'), '--markdown',
            '--model', OLMOCR_SETTINGS['model'],
            '--gpu-memory-utilization', '0.85',
            '--pdfs', str(entries[0].pdf), str(entries[1].pdf)]

    def test_baseline_runs_nothing(self, tmp_path: Path,
                                   entries: List[Entry]) -> None:
        assert tool_command('baseline', tmp_path / 'm.json', entries,
                            tmp_path / 'out') is None

    def test_unknown_config(self, tmp_path: Path,
                            entries: List[Entry]) -> None:
        with pytest.raises(ValueError):
            tool_command('marker', tmp_path / 'm.json', entries, tmp_path)


class TestToolCommandOnModal:
    """``env_root`` and ``vram_limit_gib``, as the Modal wrapper uses
    them."""

    def test_docling_with_env_root(self, tmp_path: Path,
                                   entries: List[Entry]) -> None:
        cmd = tool_command('docling', tmp_path / 'm.json', entries,
                           tmp_path / 'out', env_root=Path('/opt/envs'))
        assert cmd is not None
        assert cmd[0] == '/opt/envs/docling3.14/bin/python'
        assert cmd[1].endswith('ocr_bakeoff_docling.py')
        assert cmd[2:] == ['--manifest', str(tmp_path / 'm.json'),
                           '--out-dir', str(tmp_path / 'out')]

    def test_olmocr_with_env_root(self, tmp_path: Path,
                                  entries: List[Entry]) -> None:
        cmd = tool_command('olmocr', tmp_path / 'm.json', entries,
                           tmp_path / 'out', env_root=Path('/opt/envs'))
        assert cmd is not None
        assert cmd[:3] == ['/opt/envs/olmocr3.13/bin/python', '-m',
                           'olmocr.pipeline']

    def test_docling_vram_limit(self, tmp_path: Path,
                                entries: List[Entry]) -> None:
        cmd = tool_command('docling', tmp_path / 'm.json', entries,
                           tmp_path / 'out', vram_limit_gib=22.0,
                           total_vram_mib=L40S_MIB)
        assert cmd is not None
        assert cmd[-2:] == ['--vram-limit-gib', '22.0']

    def test_olmocr_vram_limit_is_a_fraction_of_the_gpu(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        cmd = tool_command('olmocr', tmp_path / 'm.json', entries,
                           tmp_path / 'out', vram_limit_gib=22.0,
                           total_vram_mib=L40S_MIB)
        assert cmd is not None
        utilization = cmd[cmd.index('--gpu-memory-utilization') + 1]
        assert float(utilization) == pytest.approx(
            vram_fraction(22.0, L40S_MIB), abs=1e-4)

    def test_limit_without_total_is_an_error(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        with pytest.raises(ValueError):
            tool_command('olmocr', tmp_path / 'm.json', entries,
                         tmp_path / 'out', vram_limit_gib=22.0)


class TestToolEnv:
    """With ``env_root`` the tool's venv is activated: olmOCR starts its
    ``vllm`` server from PATH, which ``conda run`` would have set."""

    @pytest.mark.parametrize('config,env', [('docling', 'docling3.14'),
                                            ('olmocr', 'olmocr3.13')])
    def test_venv_bin_first_on_path(self, config: str, env: str) -> None:
        result = tool_env(config, Path('/opt/envs'),
                          {'PATH': '/usr/bin:/bin', 'HF_HOME': '/cache/hf'})
        assert result is not None
        result.pop('PYTHONPATH', None)  # see TestPythonPath
        assert result == {'PATH': f'/opt/envs/{env}/bin:/usr/bin:/bin',
                          'VIRTUAL_ENV': f'/opt/envs/{env}',
                          'HF_HOME': '/cache/hf'}

    def test_no_path_to_extend(self) -> None:
        result = tool_env('olmocr', Path('/opt/envs'), {})
        assert result is not None
        assert result['PATH'] == '/opt/envs/olmocr3.13/bin'

    def test_defaults_to_os_environ(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('PATH', '/usr/bin')
        result = tool_env('docling', Path('/opt/envs'))
        assert result is not None
        assert result['PATH'] == '/opt/envs/docling3.14/bin:/usr/bin'

    def test_inherit_without_env_root_or_for_baseline(self) -> None:
        assert tool_env('olmocr', None, {'PATH': '/usr/bin'}) is None
        assert tool_env('baseline', Path('/opt/envs'),
                        {'PATH': '/usr/bin'}) is None

    def test_run_config_passes_the_env(self, tmp_path: Path,
                                       entries: List[Entry]) -> None:
        envs: List[Any] = []

        def recording(cmd: List[str], **kwargs: Any) -> Any:
            envs.append(kwargs.get('env'))

            class Done:
                returncode = 0
            return Done()
        run_config('olmocr', tmp_path / 'm.json', entries, tmp_path / 'out',
                   2520.0, run=recording, sampler=FakeSampler(THROTTLED),
                   now=clock(0.0, 60.0), env_root=Path('/opt/envs'))
        (env,) = envs
        assert env['PATH'].startswith('/opt/envs/olmocr3.13/bin:')

    def test_run_config_inherits_without_env_root(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        envs: List[Any] = []

        def recording(cmd: List[str], **kwargs: Any) -> Any:
            envs.append(kwargs.get('env'))

            class Done:
                returncode = 0
            return Done()
        run_config('olmocr', tmp_path / 'm.json', entries, tmp_path / 'out',
                   2520.0, run=recording, sampler=FakeSampler(THROTTLED),
                   now=clock(0.0, 60.0))
        assert envs == [None]


class TestCollectOutputs:
    def test_docling_outputs_are_in_place(self, tmp_path: Path,
                                          entries: List[Entry]) -> None:
        out = tmp_path / 'out'
        out.mkdir()
        (out / 'a.md').write_text('x')
        assert collect_outputs('docling', entries, out) == {
            'a': out / 'a.md'}

    def test_olmocr_markdown_is_copied_out_of_the_workspace(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        out = tmp_path / 'out'
        nested = out / 'workspace' / 'markdown' / 'deep' / 'path'
        nested.mkdir(parents=True)
        (nested / 'b.md').write_text('olm')
        assert collect_outputs('olmocr', entries, out) == {
            'b': out / 'b.md'}
        assert (out / 'b.md').read_text() == 'olm'

    def test_baseline_text_is_copied(self, tmp_path: Path,
                                     entries: List[Entry]) -> None:
        out = tmp_path / 'out'
        result = collect_outputs('baseline', entries, out)
        assert result == {'a': out / 'a.txt'}
        assert (out / 'a.txt').read_text().startswith('Introduction')


class TestRunConfig:
    def test_docling_report(self, tmp_path: Path,
                            entries: List[Entry]) -> None:
        sampler = FakeSampler(THROTTLED)
        fake = FakeRun()
        out = tmp_path / 'out'
        report = run_config('docling', tmp_path / 'm.json', entries, out,
                            2250.0, run=fake, sampler=sampler,
                            now=clock(100.0, 160.0))
        assert len(fake.commands) == 1
        assert sampler.paths == [out / 'gpu.csv']
        assert report['config'] == 'docling'
        # The whole dict also has scan_languages (TestScanLanguages).
        assert report['settings']['digital'] == pipeline_settings(False)
        assert report['settings']['scan'] == pipeline_settings(True)
        assert report['returncode'] == 0
        assert report['seconds'] == 60.0
        assert report['pages'] == 4
        assert report['pages_per_min'] == pytest.approx(4.0)
        assert report['gpu'] == summary_dict(THROTTLED)
        assert report['expected_sm_mhz'] == 2250.0
        assert report['est_pages_per_min'] == pytest.approx(40.0)
        assert report['est_seconds'] == pytest.approx(6.0)
        assert report['outputs'] == {
            'a': sha256(out / 'a.md'), 'b': sha256(out / 'b.md')}
        assert report['missing'] == []
        json.dumps(report)

    def test_olmocr_settings(self, tmp_path: Path,
                             entries: List[Entry]) -> None:
        def no_output(cmd: List[str], **kwargs: Any) -> Any:
            class Done:
                returncode = 0
            return Done()
        report = run_config('olmocr', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=no_output,
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0))
        assert report['settings'] == OLMOCR_SETTINGS
        assert report['missing'] == ['a', 'b']

    def test_no_busy_samples_means_no_estimate(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(IDLE_ONLY),
                            now=clock(0.0, 60.0))
        assert report['est_pages_per_min'] is None
        assert report['est_seconds'] is None
        assert report['gpu']['peak_vram_mib'] == 15.0

    def test_failure_and_missing_output_are_recorded(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0,
                            run=FakeRun(returncode=2, stems=('a',)),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0))
        assert report['returncode'] == 2
        assert report['missing'] == ['b']

    def test_baseline_runs_and_samples_nothing(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        def never(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError('baseline must not run a tool')
        report = run_config('baseline', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=never,
                            sampler=never, now=clock())
        assert report['returncode'] == 0
        assert report['seconds'] is None
        assert report['pages_per_min'] is None
        assert report['gpu'] is None
        assert report['est_pages_per_min'] is None
        assert report['settings'] == {}
        assert list(report['outputs']) == ['a']
        assert report['missing'] == ['b']


class TestRunConfigVramLimit:
    def test_limit_recorded_and_exceeded(self, tmp_path: Path,
                                         entries: List[Entry]) -> None:
        fake = FakeRun()
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2520.0, run=fake,
                            sampler=FakeSampler(L40S_OVER),
                            now=clock(0.0, 60.0), env_root=Path('/opt/envs'),
                            vram_limit_gib=22.0, total_vram_mib=L40S_MIB)
        assert fake.commands[0][0] == '/opt/envs/docling3.14/bin/python'
        assert fake.commands[0][-2:] == ['--vram-limit-gib', '22.0']
        assert report['vram_limit_gib'] == 22.0
        assert report['vram_limit_exceeded'] is True

    def test_olmocr_settings_record_the_utilization(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        def no_output(cmd: List[str], **kwargs: Any) -> Any:
            class Done:
                returncode = 0
            return Done()
        report = run_config('olmocr', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2520.0, run=no_output,
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), vram_limit_gib=22.0,
                            total_vram_mib=L40S_MIB)
        assert report['settings']['gpu_memory_utilization'] == (
            pytest.approx(vram_fraction(22.0, L40S_MIB), abs=1e-4))
        assert report['settings']['model'] == OLMOCR_SETTINGS['model']
        assert report['vram_limit_exceeded'] is False

    def test_no_limit(self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0))
        assert report['vram_limit_gib'] is None
        assert report['vram_limit_exceeded'] is None


class TestScoreOutputs:
    def test_only_documents_with_xml(self, tmp_path: Path,
                                     entries: List[Entry]) -> None:
        md = tmp_path / 'a.md'
        md.write_text(f'## Introduction\n\n{PARA}\n')
        other = tmp_path / 'b.md'
        other.write_text('x')
        scores = score_outputs('docling', entries, {'a': md, 'b': other})
        assert list(scores) == ['a']
        assert scores['a']['headings']['sec']['as_heading'] == 1

    def test_baseline_is_read_as_plain_text(self, tmp_path: Path,
                                            entries: List[Entry]) -> None:
        txt = tmp_path / 'a.txt'
        txt.write_text('## Introduction\n\n' + PARA)
        scores = score_outputs('baseline', entries, {'a': txt})
        # Plain text: '##' is not markup, so no heading block.
        assert scores['a']['headings']['sec']['as_heading'] == 0


class TestCli:
    def test_parser_is_strict(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--manifest', 'm', '--config',
                                       'baseline', '--runs-dir', 'o', '--x'])

    def test_config_choices(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--manifest', 'm', '--config',
                                       'marker', '--runs-dir', 'o'])

    def test_several_configs(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm', '--config', 'baseline', 'docling',
            '--runs-dir', 'o'])
        assert args.config == ['baseline', 'docling']

    def test_main_writes_batch_run_and_scores(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'pdfs/a.pdf', 'xml': 'a.xml',
             'text': 'a.txt'}]}))
        runs = tmp_path / 'runs'
        assert main(['--manifest', str(manifest), '--config', 'baseline',
                     '--runs-dir', str(runs)]) == 0
        (batch,) = list(runs.iterdir())
        info = json.loads((batch / 'batch.json').read_text())
        assert info['manifest'] == str(manifest)
        assert info['configs'] == ['baseline']
        assert info['returncodes'] == {'baseline': 0}
        datetime.fromisoformat(info['started'])
        out = batch / 'baseline'
        run = json.loads((out / 'run.json').read_text())
        assert run['config'] == 'baseline'
        assert run['manifest'] == str(manifest)
        # The baseline needs no clock, so nvidia-smi is not asked.
        assert run['expected_sm_mhz'] is None
        scores = json.loads((out / 'scores.json').read_text())
        assert scores['a']['reading_order']['found'] == 1

    def test_each_invocation_gets_a_new_batch(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'pdfs/a.pdf', 'text': 'a.txt'}]}))
        runs = tmp_path / 'runs'
        for _ in range(2):
            assert main(['--manifest', str(manifest), '--config',
                         'baseline', '--runs-dir', str(runs)]) == 0
        assert len(list(runs.iterdir())) == 2

    def test_main_reports_a_tool_failure(
            self, tmp_path: Path, entries: List[Entry],
            monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'pdfs/a.pdf'}]}))
        seen: List[Optional[float]] = []

        def failed(config: str, manifest: Path, entries: List[Entry],
                   out_dir: Path, expected_sm_mhz: Optional[float],
                   **kwargs: Any) -> Any:
            seen.append(expected_sm_mhz)
            return {'config': config, 'returncode': 3, 'outputs': {},
                    'missing': ['a']}
        monkeypatch.setattr(ocr_bakeoff_run, 'run_config', failed)
        assert main(['--manifest', str(manifest), '--config', 'docling',
                     'olmocr', '--runs-dir', str(tmp_path / 'runs'),
                     '--expected-sm-clock', '2250']) == 1
        # A failed configuration does not stop the next one.
        assert seen == [2250.0, 2250.0]


class TestCliOnModal:
    def test_env_root_and_vram_limit_options(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm', '--config', 'docling', '--runs-dir', 'o',
            '--env-root', '/opt/envs', '--vram-limit-gib', '22'])
        assert args.env_root == Path('/opt/envs')
        assert args.vram_limit_gib == 22.0

    def test_defaults(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm', '--config', 'docling', '--runs-dir', 'o'])
        assert args.env_root is None
        assert args.vram_limit_gib is None

    def test_main_passes_the_limit_and_the_gpu_total(
            self, tmp_path: Path, entries: List[Entry],
            monkeypatch: pytest.MonkeyPatch) -> None:
        manifest = tmp_path / 'm.json'
        manifest.write_text(json.dumps({'version': 1, 'documents': [
            {'stem': 'a', 'pdf': 'pdfs/a.pdf'}]}))
        seen: List[Any] = []

        def recorded(config: str, manifest: Path, entries: List[Entry],
                     out_dir: Path, expected_sm_mhz: Optional[float],
                     **kwargs: Any) -> Any:
            seen.append(kwargs)
            return {'config': config, 'returncode': 0, 'outputs': {},
                    'missing': []}
        monkeypatch.setattr(ocr_bakeoff_run, 'run_config', recorded)
        monkeypatch.setattr(ocr_bakeoff_run, 'total_vram_mib',
                            lambda: L40S_MIB)
        runs = tmp_path / 'runs'
        assert main(['--manifest', str(manifest), '--config', 'olmocr',
                     '--runs-dir', str(runs), '--expected-sm-clock',
                     '2520', '--env-root', '/opt/envs',
                     '--vram-limit-gib', '22']) == 0
        assert seen == [{'env_root': Path('/opt/envs'),
                         'vram_limit_gib': 22.0,
                         'total_vram_mib': L40S_MIB}]
        (batch,) = list(runs.iterdir())
        info = json.loads((batch / 'batch.json').read_text())
        assert info['vram_limit_gib'] == 22.0
        assert info['vram_total_mib'] == L40S_MIB


class TestGranite:
    """Granite Docling V2 as a fourth configuration (Trello JnXFTlbK,
    2026-12-04).  It runs ``bin/ocr_bakeoff_granite.py`` in the Docling
    env, which on Modal already has Transformers and pypdfium2, and
    writes ``<stem>.md`` beside its DocLang like Docling does."""

    def test_command(self, tmp_path: Path, entries: List[Entry]) -> None:
        cmd = tool_command('granite', tmp_path / 'm.json', entries,
                           tmp_path / 'out')
        assert cmd is not None
        assert cmd[:6] == ['conda', 'run', '-n', 'docling3.14',
                           '--no-capture-output', 'python']
        assert cmd[6].endswith('ocr_bakeoff_granite.py')
        assert Path(cmd[6]).is_file()
        assert cmd[7:] == ['--manifest', str(tmp_path / 'm.json'),
                           '--out-dir', str(tmp_path / 'out')]

    def test_command_with_env_root(self, tmp_path: Path,
                                   entries: List[Entry]) -> None:
        cmd = tool_command('granite', tmp_path / 'm.json', entries,
                           tmp_path / 'out', env_root=Path('/opt/envs'))
        assert cmd is not None
        assert cmd[0] == '/opt/envs/docling3.14/bin/python'
        assert cmd[1].endswith('ocr_bakeoff_granite.py')

    def test_no_vram_flag(self, tmp_path: Path,
                          entries: List[Entry]) -> None:
        """The script has no cap; at about 5 GiB it sits far inside the
        22 GiB budget, and run.json still flags a peak over it."""
        capped = tool_command('granite', tmp_path / 'm.json', entries,
                              tmp_path / 'out', vram_limit_gib=22.0,
                              total_vram_mib=46068.0)
        plain = tool_command('granite', tmp_path / 'm.json', entries,
                             tmp_path / 'out')
        assert capped == plain

    def test_runs_in_the_docling_venv(self) -> None:
        result = tool_env('granite', Path('/opt/envs'), {'PATH': '/bin'})
        assert result is not None
        result.pop('PYTHONPATH', None)  # see TestPythonPath
        assert result == {'PATH': '/opt/envs/docling3.14/bin:/bin',
                          'VIRTUAL_ENV': '/opt/envs/docling3.14'}

    def test_report_records_granite_settings(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('granite', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0))
        assert report['config'] == 'granite'
        assert report['settings'] == granite_settings()

    def test_cli_accepts_granite(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm', '--config', 'docling', 'granite',
            '--runs-dir', 'o'])
        assert args.config == ['docling', 'granite']


class TestGraniteOutputs:
    """Passes already: ``collect_outputs`` takes any configuration that
    writes ``<stem>.md`` in place, as Granite does.  Kept as a guard."""

    def test_outputs_are_in_place(self, tmp_path: Path,
                                  entries: List[Entry]) -> None:
        out = tmp_path / 'out'
        out.mkdir()
        (out / 'b.md').write_text('g')
        assert collect_outputs('granite', entries, out) == {
            'b': out / 'b.md'}


XFAIL = pytest.mark.xfail(strict=True, reason='not implemented')


class TestPythonPath:
    """Our own scripts (Docling, Granite) import ``skol_share`` from the
    repo root and modules from ``bin/``; neither is installed in the
    tool envs, so both go first on PYTHONPATH, wherever the runner is
    started from.  Locally, Granite failed with ``No module named
    'skol_share'`` (2026-12-10)."""

    @XFAIL
    @pytest.mark.parametrize('config', ['docling', 'granite'])
    @pytest.mark.parametrize('env_root', [None, Path('/opt/envs')])
    def test_repo_and_bin_first(self, config: str,
                                env_root: Optional[Path]) -> None:
        env = tool_env(config, env_root,
                       {'PATH': '/bin', 'PYTHONPATH': '/elsewhere'})
        assert env is not None
        assert env['PYTHONPATH'].split(os.pathsep) == [
            str(REPO), str(BIN), '/elsewhere']

    @XFAIL
    def test_no_existing_pythonpath(self) -> None:
        env = tool_env('docling', None, {'PATH': '/bin'})
        assert env is not None
        assert env['PYTHONPATH'].split(os.pathsep) == [str(REPO), str(BIN)]
        assert env['PATH'] == '/bin'
        assert 'VIRTUAL_ENV' not in env

    @XFAIL
    def test_defaults_to_os_environ(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('HF_HOME', '/cache/hf')
        env = tool_env('granite', None)
        assert env is not None
        assert env['HF_HOME'] == '/cache/hf'

    def test_others_are_untouched(self) -> None:
        """olmOCR is an installed package; the baseline runs nothing."""
        assert tool_env('olmocr', None, {'PATH': '/bin'}) is None
        assert tool_env('baseline', None, {'PATH': '/bin'}) is None
        olm = tool_env('olmocr', Path('/opt/envs'), {'PATH': '/bin'})
        assert olm is not None
        assert 'PYTHONPATH' not in olm

    @XFAIL
    def test_run_config_passes_it(self, tmp_path: Path,
                                  entries: List[Entry]) -> None:
        fake = FakeRun()
        run_config('granite', tmp_path / 'm.json', entries,
                   tmp_path / 'out', 2000.0, run=fake,
                   sampler=FakeSampler(THROTTLED), now=clock(0.0, 60.0),
                   power=lambda: {})
        (kwargs,) = fake.kwargs
        assert kwargs['env']['PYTHONPATH'].startswith(str(REPO))

    @XFAIL
    @pytest.mark.parametrize('config', ['docling', 'granite'])
    def test_script_starts_from_another_directory(
            self, config: str, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The regression: the tool's own ``--help`` in its conda env,
        from a directory that is neither the repo nor bin/."""
        if shutil.which('conda') is None:
            pytest.skip('no conda')
        envs = subprocess.run(['conda', 'env', 'list'], capture_output=True,
                              text=True).stdout
        if 'docling3.14' not in envs:
            pytest.skip('no docling3.14 env')
        monkeypatch.delenv('PYTHONPATH', raising=False)
        command = tool_command(config, tmp_path / 'm.json', [],
                               tmp_path / 'out')
        assert command is not None
        script = next(i for i, arg in enumerate(command)
                      if arg.endswith('.py'))
        done = subprocess.run(command[:script + 1] + ['--help'],
                              cwd=tmp_path, env=tool_env(config, None),
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]


def no_output(cmd: List[str], **kwargs: Any) -> Any:
    class Done:
        returncode = 0
    return Done()


ON_AC = {'ac_online': True, 'battery_percent': 99,
         'battery_status': 'Not charging', 'rapid_charge': False,
         'platform_profile': 'performance'}


class TestRunReport:
    @XFAIL
    def test_pages_done_and_figures(self, tmp_path: Path,
                                    entries: List[Entry]) -> None:
        report = run_config('granite', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0,
                            run=FakeRun(figures={'a': 3, 'b': 0}),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['pages_done'] == 4
        assert report['pages_per_min'] == pytest.approx(4.0)
        assert report['figures'] == {'a': 3, 'b': 0}

    @XFAIL
    def test_no_figure_index_is_none(self, tmp_path: Path,
                                     entries: List[Entry]) -> None:
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['figures'] == {'a': None, 'b': None}

    @XFAIL
    def test_speed_counts_only_documents_with_output(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        """One of two 2-page documents came out: 2 pages in 60 s."""
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0,
                            run=FakeRun(stems=('a',)),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['pages'] == 4
        assert report['pages_done'] == 2
        assert report['pages_per_min'] == pytest.approx(2.0)
        assert report['est_pages_per_min'] == pytest.approx(20.0)

    @XFAIL
    def test_no_output_means_no_speed(self, tmp_path: Path,
                                      entries: List[Entry]) -> None:
        report = run_config('olmocr', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=no_output,
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['pages_done'] == 0
        assert report['seconds'] == 60.0
        assert report['pages_per_min'] is None
        assert report['est_pages_per_min'] is None

    @XFAIL
    def test_failure_means_no_speed(self, tmp_path: Path,
                                    entries: List[Entry]) -> None:
        """The time a failed run took is kept; a speed from it is not."""
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0,
                            run=FakeRun(returncode=1, stems=('a',)),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['seconds'] == 60.0
        assert report['pages_done'] == 2
        assert report['pages_per_min'] is None
        assert report['est_pages_per_min'] is None
        assert report['est_seconds'] is None

    @XFAIL
    def test_baseline_pages_done(self, tmp_path: Path,
                                 entries: List[Entry]) -> None:
        report = run_config('baseline', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, power=lambda: ON_AC)
        assert report['pages_done'] == 2
        assert report['pages_per_min'] is None
        assert report['figures'] == {'a': None, 'b': None}

    @XFAIL
    def test_power_is_recorded(self, tmp_path: Path,
                               entries: List[Entry]) -> None:
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['power'] == ON_AC

    @XFAIL
    def test_power_defaults_to_this_machine(
            self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('baseline', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0)
        assert set(report['power']) == {
            'ac_online', 'battery_percent', 'battery_status',
            'rapid_charge', 'platform_profile'}
        json.dumps(report)


class TestOlmocrTemperature:
    """0.1 is olmOCR's own default; the runner records it but passes no
    flag, since the PyPI olmOCR on Modal has no --temperature or --seed
    (operator, 2026-12-10).  Runs are not reproducible at any
    temperature, so each configuration is run twice instead."""

    @XFAIL
    def test_recorded(self, tmp_path: Path, entries: List[Entry]) -> None:
        report = run_config('olmocr', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=no_output,
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['settings']['temperature'] == 0.1
        assert 'seed' not in report['settings']

    def test_not_passed(self, tmp_path: Path,
                        entries: List[Entry]) -> None:
        command = tool_command('olmocr', tmp_path / 'm.json', entries,
                               tmp_path / 'out')
        assert command is not None
        assert '--temperature' not in command
        assert '--seed' not in command


class TestScanLanguages:
    """Docling's settings record the Tesseract languages of each scan:
    the manifest's ``languages``, or TESSERACT_LANGUAGES."""

    @XFAIL
    def test_recorded(self, tmp_path: Path) -> None:
        entries = [Entry('a', make_pdf(tmp_path / 'a.pdf', 1)),
                   Entry('b', make_pdf(tmp_path / 'b.pdf', 1), scan=True),
                   Entry('c', make_pdf(tmp_path / 'c.pdf', 1), scan=True,
                         languages=('deu', 'lat'))]
        report = run_config('docling', tmp_path / 'm.json', entries,
                            tmp_path / 'out', 2250.0, run=FakeRun(),
                            sampler=FakeSampler(THROTTLED),
                            now=clock(0.0, 60.0), power=lambda: ON_AC)
        assert report['settings']['scan_languages'] == {
            'b': list(TESSERACT_LANGUAGES), 'c': ['deu', 'lat']}
