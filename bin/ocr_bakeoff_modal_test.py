"""Tests for bin/ocr_bakeoff_modal.py.

Nothing reaches Modal: the ``modal`` package is replaced by
``FakeModal``, which records how the image, Volumes and app are built
and serves a Volume from a dict.
"""

import io
import json
import shlex
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_manifest import Entry, load_manifest  # noqa: E402
from ocr_bakeoff_modal import (  # noqa: E402
    APT_PACKAGES, CACHE_MOUNT, DATA_MOUNT, DEFAULT_CPU, DEFAULT_GPU,
    DEFAULT_TIMEOUT_MINUTES, DEFAULT_VRAM_LIMIT_GIB, DONE_FILE,
    DRIVER_PYTHON, ENV_ROOT, ENVS, REMOTE_REPO, EnvSpec, build_app,
    build_image, build_parser, download_tree, env_commands, fetch_finished,
    main, new_batches, remote_run, runner_argv, upload, upload_plan)

REPO = Path(__file__).resolve().parent.parent
FILE, DIRECTORY = 1, 2  # modal.volume.FileEntryType values


class FakeImage:
    """Records each builder call; every call returns the image."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Tuple[Any, ...], Dict[str, Any]]] = []

    def __getattr__(self, method: str) -> Callable[..., 'FakeImage']:
        def record(*args: Any, **kwargs: Any) -> 'FakeImage':
            self.calls.append((method, args, kwargs))
            return self
        return record

    def named(self, method: str) -> List[Tuple[Tuple[Any, ...],
                                               Dict[str, Any]]]:
        return [(a, k) for m, a, k in self.calls if m == method]


class FakeEntry:
    def __init__(self, path: str, type: int) -> None:
        self.path = path
        self.type = type


class FakeBatch:
    def __init__(self, volume: 'FakeVolume') -> None:
        self.volume = volume

    def put_file(self, local: Any, remote: str) -> None:
        self.volume.files[remote.lstrip('/')] = Path(local).read_bytes()


class FakeVolume:
    """A Volume as a dict of path (relative to its root) -> bytes."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.files: Dict[str, bytes] = {}
        self.forced: List[bool] = []
        self.commits = 0

    @contextmanager
    def batch_upload(self, force: bool = False) -> Iterator[FakeBatch]:
        self.forced.append(force)
        yield FakeBatch(self)

    def listdir(self, path: str, recursive: bool = False) -> List[FakeEntry]:
        """Recursive: every file below ``path`` and ``path`` itself as a
        directory.  Otherwise ``path``'s children, files and
        directories, each once."""
        prefix = path.strip('/') + '/'
        if recursive:
            entries = [FakeEntry(p, FILE) for p in self.files
                       if p.startswith(prefix)]
            return entries + [FakeEntry(prefix.rstrip('/'), DIRECTORY)]
        children: Dict[str, int] = {}
        for p in self.files:
            if p.startswith(prefix):
                first, _, rest = p[len(prefix):].partition('/')
                children[prefix + first] = DIRECTORY if rest else FILE
        return [FakeEntry(p, t) for p, t in sorted(children.items())]

    def read_file_into_fileobj(self, path: str, fileobj: Any) -> int:
        data = self.files[path.lstrip('/')]
        fileobj.write(data)
        return len(data)

    def commit(self) -> None:
        self.commits += 1


class FakeCall:
    """A spawned call (modal.FunctionCall)."""
    object_id = 'fc-test'

    def __init__(self, result: Optional[Dict[str, Any]]) -> None:
        self.result = result

    def get(self, timeout: Optional[float] = None) -> Any:
        return self.result


class FakeFunction:
    def __init__(self, fn: Callable[..., Any], options: Dict[str, Any],
                 result: Optional[Dict[str, Any]]) -> None:
        self.fn = fn
        self.options = options
        self.result = result
        self.calls: List[Tuple[Any, ...]] = []
        self.spawned = 0

    def remote(self, *args: Any) -> Any:
        self.calls.append(args)
        return self.result

    def spawn(self, *args: Any) -> FakeCall:
        self.calls.append(args)
        self.spawned += 1
        return FakeCall(self.result)


class FakeApp:
    def __init__(self, name: str, modal: 'FakeModal',
                 **kwargs: Any) -> None:
        self.name = name
        self.kwargs = kwargs
        self.modal = modal
        self.functions: List[FakeFunction] = []
        self.running = False
        self.detach: List[bool] = []

    def function(self, **options: Any) -> Callable[..., FakeFunction]:
        def decorate(fn: Callable[..., Any]) -> FakeFunction:
            wrapped = FakeFunction(fn, options, self.modal.remote_result)
            self.functions.append(wrapped)
            return wrapped
        return decorate

    @contextmanager
    def run(self, detach: bool = False) -> Iterator['FakeApp']:
        self.detach.append(detach)
        self.running = True
        yield self
        self.running = False


class FakeModal:
    """Stands in for the ``modal`` package."""

    def __init__(self, remote_result: Optional[Dict[str, Any]] = None
                 ) -> None:
        self.remote_result = remote_result
        self.images: List[FakeImage] = []
        self.volumes: Dict[str, FakeVolume] = {}
        self.created: List[Tuple[str, bool]] = []
        self.apps: List[FakeApp] = []
        modal = self

        class Image:
            @staticmethod
            def debian_slim(**kwargs: Any) -> FakeImage:
                image = FakeImage()
                image.calls.append(('debian_slim', (), kwargs))
                modal.images.append(image)
                return image

        class Volume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False
                          ) -> FakeVolume:
                modal.created.append((name, create_if_missing))
                return modal.volumes.setdefault(name, FakeVolume(name))

        self.Image = Image
        self.Volume = Volume

    def App(self, name: str, **kwargs: Any) -> FakeApp:
        app = FakeApp(name, self, **kwargs)
        self.apps.append(app)
        return app

    @contextmanager
    def enable_output(self) -> Iterator[None]:
        yield


def write_manifest(base: Path) -> Path:
    """A manifest with one document carrying PDF, XML and text."""
    (base / 'pdfs').mkdir(parents=True)
    (base / 'pdfs' / 'a.pdf').write_bytes(b'%PDF a')
    (base / 'pdfs' / 'a.xml').write_bytes(b'<article/>')
    (base / 'baseline').mkdir()
    (base / 'baseline' / 'a.txt').write_text('text')
    (base / 'pdfs' / 'b.pdf').write_bytes(b'%PDF b')
    manifest = base / 'manifest.json'
    manifest.write_text(json.dumps({'version': 1, 'documents': [
        {'stem': 'a', 'pdf': 'pdfs/a.pdf', 'xml': 'pdfs/a.xml',
         'text': 'baseline/a.txt'},
        {'stem': 'b', 'pdf': 'pdfs/b.pdf', 'scan': True}]}))
    return manifest


class TestEnvCommands:
    def test_one_venv_per_tool_with_its_python(self) -> None:
        commands = env_commands([
            EnvSpec('docling3.14', '3.14', ('docling', 'tesserocr')),
            EnvSpec('olmocr3.13', '3.13', ('olmocr[gpu]',),
                    ('https://example.org/whl',))])
        words = [shlex.split(c) for c in commands]
        assert words[0] == ['uv', 'venv', '--python', '3.14',
                            f'{ENV_ROOT}/docling3.14']
        assert words[1] == ['uv', 'pip', 'install', '--python',
                            f'{ENV_ROOT}/docling3.14/bin/python',
                            'docling', 'tesserocr']
        assert words[2] == ['uv', 'venv', '--python', '3.13',
                            f'{ENV_ROOT}/olmocr3.13']
        assert words[3] == ['uv', 'pip', 'install', '--python',
                            f'{ENV_ROOT}/olmocr3.13/bin/python',
                            '--extra-index-url', 'https://example.org/whl',
                            'olmocr[gpu]']

    def test_default_envs_match_the_runner(self) -> None:
        names = [env.name for env in ENVS]
        assert names == ['docling3.14', 'olmocr3.13']
        packages = {env.name: env.packages for env in ENVS}
        assert any(p.startswith('docling>=')
                   for p in packages['docling3.14'])
        assert any(p.startswith('olmocr[gpu]>=')
                   for p in packages['olmocr3.13'])
        assert len(env_commands()) == 2 * len(ENVS)


class TestBuildImage:
    def test_layers(self) -> None:
        modal = FakeModal()
        image = build_image(modal, REPO)
        assert image is modal.images[0]
        assert image.calls[0] == ('debian_slim', (),
                                  {'python_version': DRIVER_PYTHON})
        (apt_args, _), = image.named('apt_install')
        assert set(APT_PACKAGES) <= set(apt_args)
        assert 'tesseract-ocr-lat' in apt_args
        (pip_args, _), = image.named('pip_install')
        assert 'pymupdf' in pip_args and 'uv' in pip_args
        (run_args, _), = image.named('run_commands')
        assert list(run_args) == env_commands()

    def test_tesseract_has_every_docling_language(self) -> None:
        from ocr_bakeoff_docling import TESSERACT_LANGUAGES
        assert {'fra', 'deu'} <= set(TESSERACT_LANGUAGES)
        for language in TESSERACT_LANGUAGES:
            assert f'tesseract-ocr-{language}' in APT_PACKAGES

    def test_caches_and_pythonpath(self) -> None:
        image = build_image(FakeModal(), REPO)
        (env_args, _), = image.named('env')
        env = env_args[0]
        assert env['HF_HOME'].startswith(CACHE_MOUNT + '/')
        assert env['VLLM_CACHE_ROOT'].startswith(CACHE_MOUNT + '/')
        assert env['PYTHONPATH'].split(':') == [REMOTE_REPO,
                                                f'{REMOTE_REPO}/bin']

    def test_source_is_added_last_without_tests(self) -> None:
        image = build_image(FakeModal(), REPO)
        methods = [m for m, _, _ in image.calls]
        first_local = min(i for i, m in enumerate(methods)
                          if m.startswith('add_local'))
        assert all(m.startswith('add_local') for m in methods[first_local:])
        dirs = {Path(a[0]).name: (a[1], k)
                for a, k in image.named('add_local_dir')}
        assert dirs['bin'][0] == f'{REMOTE_REPO}/bin'
        assert '*_test.py' in dirs['bin'][1]['ignore']
        assert dirs['treatments_to_structured'][0] == (
            f'{REMOTE_REPO}/treatments_to_structured')
        files = {Path(a[0]).name: a[1] for a, _ in
                 image.named('add_local_file')}
        assert files == {'skol_share.py': f'{REMOTE_REPO}/skol_share.py'}
        for local, _ in image.named('add_local_dir'):
            assert Path(local[0]).is_dir()


class TestUpload:
    def test_plan_keeps_the_manifest_layout(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        plan = upload_plan(manifest, load_manifest(manifest))
        assert [rel for _, rel in plan] == [
            'manifest.json', 'pdfs/a.pdf', 'pdfs/a.xml', 'baseline/a.txt',
            'pdfs/b.pdf']
        assert all(local.is_file() for local, _ in plan)

    def test_plan_rejects_a_file_outside_the_manifest_dir(
            self, tmp_path: Path) -> None:
        manifest = tmp_path / 'smoke' / 'manifest.json'
        manifest.parent.mkdir()
        manifest.write_text('{}')
        outside = Entry('x', tmp_path / 'elsewhere' / 'x.pdf')
        with pytest.raises(ValueError):
            upload_plan(manifest, [outside])

    def test_upload_puts_files_under_inputs_name(self,
                                                 tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        volume = FakeVolume('data')
        plan = upload_plan(manifest, load_manifest(manifest))
        assert upload(volume, plan, 'smoke') == 5
        assert volume.forced == [True]
        assert volume.files['inputs/smoke/pdfs/a.pdf'] == b'%PDF a'
        assert sorted(volume.files) == sorted(
            f'inputs/smoke/{rel}' for _, rel in plan)


class TestRunnerArgv:
    def test_with_limit_and_clock(self) -> None:
        assert runner_argv('smoke', 'manifest.json', ['docling', 'olmocr'],
                           22.0, 2520.0) == [
            '--manifest', f'{DATA_MOUNT}/inputs/smoke/manifest.json',
            '--config', 'docling', 'olmocr',
            '--runs-dir', f'{DATA_MOUNT}/runs/smoke',
            '--env-root', ENV_ROOT,
            '--vram-limit-gib', '22.0',
            '--expected-sm-clock', '2520.0']

    @pytest.mark.parametrize('limit', [None, 0.0])
    def test_no_limit_no_clock(self, limit: Optional[float]) -> None:
        argv = runner_argv('smoke', 'm.json', ['baseline'], limit, None)
        assert '--vram-limit-gib' not in argv
        assert '--expected-sm-clock' not in argv


class TestRemoteRun:
    def test_new_batches(self) -> None:
        assert new_batches({'20261201T100000'},
                           {'20261201T100000', '20261202T090000-2',
                            '20261202T090000'}) == [
            '20261202T090000', '20261202T090000-2']

    def test_runs_the_runner_and_reports_new_batches(
            self, tmp_path: Path) -> None:
        runs = tmp_path / 'runs'
        (runs / 'old').mkdir(parents=True)
        commands: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> Any:
            commands.append(cmd)
            (runs / '20261202T090000').mkdir()

            class Done:
                returncode = 1
            return Done()
        result = remote_run(['--config', 'docling'], str(runs),
                            run=fake_run, python='/usr/bin/python3')
        assert commands == [['/usr/bin/python3',
                             f'{REMOTE_REPO}/bin/ocr_bakeoff_run.py',
                             '--config', 'docling']]
        assert result == {'returncode': 1, 'batches': ['20261202T090000']}

    def test_runs_dir_need_not_exist_yet(self, tmp_path: Path) -> None:
        def fake_run(cmd: List[str], **kwargs: Any) -> Any:
            class Done:
                returncode = 0
            return Done()
        assert remote_run([], str(tmp_path / 'none'), run=fake_run,
                          python='p') == {'returncode': 0, 'batches': []}


class TestBuildApp:
    def test_function_options(self) -> None:
        modal = FakeModal()
        data, cache = FakeVolume('data'), FakeVolume('cache')
        image = FakeImage()
        app, function = build_app(modal, image, data, cache, 'L40S', 90)
        assert app is modal.apps[0]
        assert app.name == 'skol-ocr-bakeoff'
        assert function is app.functions[0]
        options = function.options
        assert options['gpu'] == 'L40S'
        assert options['timeout'] == 90 * 60
        assert options['image'] is image or app.kwargs.get('image') is image
        assert options['volumes'] == {DATA_MOUNT: data, CACHE_MOUNT: cache}
        assert options['serialized'] is True

    def test_function_runs_and_commits(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Any] = []

        def fake_remote_run(argv: List[str], runs_dir: str,
                            **kwargs: Any) -> Any:
            seen.append((argv, runs_dir))
            return {'returncode': 0, 'batches': ['b']}
        monkeypatch.setattr('ocr_bakeoff_modal.remote_run', fake_remote_run)
        data, cache = FakeVolume('data'), FakeVolume('cache')
        _, function = build_app(FakeModal(), FakeImage(), data, cache,
                                'L40S', 90)
        assert function.fn(['--x'], '/data/runs/s') == {
            'returncode': 0, 'batches': ['b']}
        assert seen == [(['--x'], '/data/runs/s')]
        assert (data.commits, cache.commits) == (1, 1)


class TestDownloadTree:
    def test_mirrors_the_prefix(self, tmp_path: Path) -> None:
        volume = FakeVolume('data')
        volume.files = {'runs/s/B/batch.json': b'{}',
                        'runs/s/B/docling/a.md': b'# a',
                        'runs/s/C/other': b'not this batch'}
        paths = download_tree(volume, 'runs/s/B', tmp_path / 'B')
        assert sorted(paths) == [tmp_path / 'B' / 'batch.json',
                                 tmp_path / 'B' / 'docling' / 'a.md']
        assert (tmp_path / 'B' / 'docling' / 'a.md').read_bytes() == b'# a'
        assert not (tmp_path / 'B' / 'other').exists()

    def test_rejects_escaping_paths(self, tmp_path: Path) -> None:
        volume = FakeVolume('data')
        volume.files = {'runs/s/B/../../../evil': b'x'}
        with pytest.raises(ValueError):
            download_tree(volume, 'runs/s/B', tmp_path / 'B')


class TestCli:
    def test_defaults(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm.json', '--config', 'docling', '--runs-dir', 'r'])
        assert args.gpu == DEFAULT_GPU == 'L40S'
        assert args.vram_limit_gib == DEFAULT_VRAM_LIMIT_GIB == 22.0
        assert args.timeout_minutes == DEFAULT_TIMEOUT_MINUTES
        assert args.name is None
        assert args.expected_sm_clock is None

    def test_parser_is_strict(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([
                '--manifest', 'm', '--config', 'docling', '--runs-dir', 'r',
                '--nope'])

    def test_config_choices(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([
                '--manifest', 'm', '--config', 'marker', '--runs-dir', 'r'])

    def test_main_uploads_runs_and_downloads(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal(remote_result={'returncode': 0,
                                         'batches': ['20261202T090000']})
        data = modal.Volume.from_name('skol-ocr-bakeoff')
        data.files['runs/smoke/20261202T090000/batch.json'] = b'{"ok": 1}'
        data.files[f'runs/smoke/20261202T090000/{DONE_FILE}'] = (
            b'{"returncode": 0}')
        runs = tmp_path / 'runs'
        assert main(['--manifest', str(manifest), '--config', 'docling',
                     'olmocr', '--runs-dir', str(runs)], modal=modal) == 0
        assert 'inputs/smoke/pdfs/b.pdf' in data.files
        assert ('skol-ocr-bakeoff', True) in modal.created
        assert ('skol-ocr-bakeoff-cache', True) in modal.created
        (app,) = modal.apps
        (function,) = app.functions
        assert function.options['gpu'] == 'L40S'
        ((argv, runs_dir),) = function.calls
        assert argv == runner_argv('smoke', 'manifest.json',
                                   ['docling', 'olmocr'], 22.0, None)
        assert runs_dir == f'{DATA_MOUNT}/runs/smoke'
        assert (runs / '20261202T090000' / 'batch.json').read_text() == (
            '{"ok": 1}')

    def test_main_options_and_failure(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal(remote_result={'returncode': 1, 'batches': []})
        assert main(['--manifest', str(manifest), '--config', 'olmocr',
                     '--runs-dir', str(tmp_path / 'runs'), '--name', 'try2',
                     '--gpu', 'H100', '--vram-limit-gib', '0',
                     '--expected-sm-clock', '1980',
                     '--timeout-minutes', '30'], modal=modal) == 1
        (function,) = modal.apps[0].functions
        assert function.options['gpu'] == 'H100'
        assert function.options['timeout'] == 30 * 60
        ((argv, runs_dir),) = function.calls
        assert argv == runner_argv('try2', 'manifest.json', ['olmocr'],
                                   None, 1980.0)
        assert runs_dir == f'{DATA_MOUNT}/runs/try2'
        assert 'inputs/try2/manifest.json' in (
            modal.volumes['skol-ocr-bakeoff'].files)


def done(returncode: int) -> bytes:
    return json.dumps({'returncode': returncode}).encode()


class TestCpu:
    """The container reserves CPU cores for Tesseract, and the tools are
    told how many (OMP_NUM_THREADS)."""

    @pytest.mark.xfail(strict=True, reason='--cpu not implemented yet')
    def test_default(self) -> None:
        args = build_parser().parse_args([
            '--manifest', 'm.json', '--config', 'docling', '--runs-dir', 'r'])
        assert args.cpu == DEFAULT_CPU == 8.0

    @pytest.mark.xfail(strict=True, reason='cpu not reserved yet')
    def test_function_reserves_cpu(self) -> None:
        _, function = build_app(FakeModal(), FakeImage(), FakeVolume('d'),
                                FakeVolume('c'), 'L40S', 90, cpu=6.0)
        assert function.options['cpu'] == 6.0

    @pytest.mark.xfail(strict=True, reason='threads not passed on yet')
    def test_function_passes_threads(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Any] = []

        def fake_remote_run(argv: List[str], runs_dir: str,
                            threads: Optional[int] = None) -> Any:
            seen.append(threads)
            return {'returncode': 0, 'batches': []}
        monkeypatch.setattr('ocr_bakeoff_modal.remote_run', fake_remote_run)
        _, function = build_app(FakeModal(), FakeImage(), FakeVolume('d'),
                                FakeVolume('c'), 'L40S', 90, cpu=6.5)
        function.fn([], '/data/runs/s')
        assert seen == [6]

    @pytest.mark.xfail(strict=True, reason='OMP_NUM_THREADS not set yet')
    def test_remote_run_sets_omp_threads(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('HF_HOME', '/cache/huggingface')
        envs: List[Optional[Dict[str, str]]] = []

        def fake_run(cmd: List[str], env: Optional[Dict[str, str]] = None,
                     **kwargs: Any) -> Any:
            envs.append(env)

            class Done:
                returncode = 0
            return Done()
        remote_run([], str(tmp_path), threads=8, run=fake_run, python='p')
        (env,) = envs
        assert env is not None
        assert env['OMP_NUM_THREADS'] == '8'
        assert env['HF_HOME'] == '/cache/huggingface'

    def test_remote_run_without_threads_keeps_the_environment(
            self, tmp_path: Path) -> None:
        kwargs_seen: List[Dict[str, Any]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> Any:
            kwargs_seen.append(kwargs)

            class Done:
                returncode = 0
            return Done()
        remote_run([], str(tmp_path), run=fake_run, python='p')
        # No env given: the runner inherits the container's.
        assert kwargs_seen[0].get('env') is None

    @pytest.mark.xfail(strict=True, reason='--cpu not implemented yet')
    def test_main_passes_cpu(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal(remote_result={'returncode': 0, 'batches': []})
        main(['--manifest', str(manifest), '--config', 'docling',
              '--runs-dir', str(tmp_path / 'runs'), '--cpu', '4'],
             modal=modal)
        (function,) = modal.apps[0].functions
        assert function.options['cpu'] == 4.0


class TestDetached:
    """The app runs detached, so it outlives a dropped connection, and a
    finished batch can be fetched later with --fetch."""

    @pytest.mark.xfail(strict=True, reason='done marker not written yet')
    def test_remote_run_marks_each_new_batch_done(
            self, tmp_path: Path) -> None:
        runs = tmp_path / 'runs'
        (runs / 'old').mkdir(parents=True)

        def fake_run(cmd: List[str], **kwargs: Any) -> Any:
            (runs / 'B1').mkdir()
            (runs / 'B2').mkdir()

            class Done:
                returncode = 3
            return Done()
        remote_run([], str(runs), run=fake_run, python='p')
        for batch in ('B1', 'B2'):
            assert json.loads((runs / batch / DONE_FILE).read_text()) == {
                'returncode': 3}
        assert not (runs / 'old' / DONE_FILE).exists()

    @pytest.mark.xfail(strict=True, reason='fetch_finished not written yet')
    def test_fetch_finished(self, tmp_path: Path) -> None:
        volume = FakeVolume('data')
        volume.files = {
            # finished, not local yet
            'runs/s/A/batch.json': b'{}',
            f'runs/s/A/{DONE_FILE}': done(0),
            'runs/s/A/docling/a.md': b'# a',
            # finished, already local
            'runs/s/B/batch.json': b'{}',
            f'runs/s/B/{DONE_FILE}': done(0),
            # running, or stopped before it finished
            'runs/s/C/batch.json': b'{}',
            # another run's batch
            f'runs/t/D/{DONE_FILE}': done(0),
        }
        runs = tmp_path / 'runs'
        (runs / 'B').mkdir(parents=True)
        (runs / 'B' / DONE_FILE).write_bytes(done(0))
        assert fetch_finished(volume, 's', runs) == {
            'downloaded': ['A'], 'present': ['B'], 'unfinished': ['C']}
        assert (runs / 'A' / 'docling' / 'a.md').read_bytes() == b'# a'
        assert (runs / 'A' / DONE_FILE).exists()
        assert not (runs / 'C').exists()
        assert not (runs / 'D').exists()

    @pytest.mark.xfail(strict=True, reason='fetch_finished not written yet')
    def test_fetch_finished_with_nothing_on_the_volume(
            self, tmp_path: Path) -> None:
        assert fetch_finished(FakeVolume('data'), 's', tmp_path) == {
            'downloaded': [], 'present': [], 'unfinished': []}

    @pytest.mark.xfail(strict=True, reason='detached run not implemented')
    def test_main_detaches_and_spawns_by_default(
            self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal(remote_result={'returncode': 0, 'batches': ['A']})
        data = modal.Volume.from_name('skol-ocr-bakeoff')
        data.files[f'runs/smoke/A/{DONE_FILE}'] = done(0)
        runs = tmp_path / 'runs'
        assert main(['--manifest', str(manifest), '--config', 'docling',
                     '--runs-dir', str(runs)], modal=modal) == 0
        (app,) = modal.apps
        assert app.detach == [True]
        assert app.functions[0].spawned == 1
        assert (runs / 'A' / DONE_FILE).exists()

    @pytest.mark.xfail(strict=True, reason='--no-detach not implemented')
    def test_main_no_detach(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal(remote_result={'returncode': 0, 'batches': []})
        main(['--manifest', str(manifest), '--config', 'docling',
              '--runs-dir', str(tmp_path / 'runs'), '--no-detach'],
             modal=modal)
        assert modal.apps[0].detach == [False]

    @pytest.mark.xfail(strict=True, reason='--fetch not implemented')
    def test_main_fetch_only_downloads(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal()
        data = modal.Volume.from_name('skol-ocr-bakeoff')
        data.files = {f'runs/smoke/A/{DONE_FILE}': done(0),
                      'runs/smoke/A/batch.json': b'{}',
                      'runs/smoke/C/batch.json': b'{}'}
        runs = tmp_path / 'runs'
        assert main(['--manifest', str(manifest), '--runs-dir', str(runs),
                     '--fetch'], modal=modal) == 0
        assert modal.apps == []
        assert not any(p.startswith('inputs/') for p in data.files)
        assert (runs / 'A' / 'batch.json').exists()
        assert not (runs / 'C').exists()

    @pytest.mark.xfail(strict=True, reason='--fetch not implemented')
    def test_main_fetch_fails_when_a_fetched_batch_failed(
            self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        modal = FakeModal()
        data = modal.Volume.from_name('skol-ocr-bakeoff')
        data.files = {f'runs/smoke/A/{DONE_FILE}': done(2)}
        assert main(['--manifest', str(manifest), '--runs-dir',
                     str(tmp_path / 'runs'), '--fetch'], modal=modal) == 1

    def test_config_is_required_without_fetch(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path / 'smoke')
        with pytest.raises(SystemExit):
            main(['--manifest', str(manifest), '--runs-dir',
                  str(tmp_path / 'runs')], modal=FakeModal())


def test_fake_volume_lists_children() -> None:
    volume = FakeVolume('v')
    volume.files = {'runs/s/A/x': b'', 'runs/s/A/y/z': b'', 'runs/s/f': b''}
    assert [(e.path, e.type) for e in volume.listdir('runs/s')] == [
        ('runs/s/A', DIRECTORY), ('runs/s/f', FILE)]


def test_fake_volume_reads_into_a_file_object() -> None:
    """The fake serves files the way download_tree will ask for them."""
    volume = FakeVolume('v')
    volume.files['a/b'] = b'xyz'
    buffer = io.BytesIO()
    assert volume.read_file_into_fileobj('a/b', buffer) == 3
    assert buffer.getvalue() == b'xyz'
