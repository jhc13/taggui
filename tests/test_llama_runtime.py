"""
The managed llama.cpp runtime (`llama_runtime.py`, repo root) and the pin
tool (`tools/update_pin.py`): build-number parsing, the version check,
the release-asset regex selection, variant and platform detection, the
pin file, SHA-256 verification, archive extraction (flatten and merge),
marker idempotency, binary resolution and the install flow. No network
and no real binaries — the API response, the subprocess runs and the
downloads are stubbed. The asset names are the real ones from the
pinned release and double as the selection fixtures.
"""
import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pytest

import llama_runtime

REPO_ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    'tools_update_pin', REPO_ROOT / 'tools' / 'update_pin.py')
update_pin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(update_pin)

# The x64 assets of the pinned b13171 release (plus the arm64 CUDA ones
# and the macOS tarballs, to prove the regex selection excludes/includes
# them; the macOS sizes are the release's real ones).
REAL_ASSETS = [
    {'name': 'llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz', 'size': 230000000},
    {'name': 'cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz',
     'size': 590000000},
    {'name': 'llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz', 'size': 240000000},
    {'name': 'cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz',
     'size': 440000000},
    {'name': 'llama-b13171-bin-ubuntu-vulkan-x64.tar.gz', 'size': 30000000},
    {'name': 'llama-b13171-bin-ubuntu-x64.tar.gz', 'size': 20000000},
    {'name': 'llama-b13171-bin-win-cuda-12.4-x64.zip', 'size': 230000000},
    {'name': 'cudart-llama-bin-win-cuda-12.4-x64.zip', 'size': 390000000},
    {'name': 'llama-b13171-bin-win-cuda-13.5-x64.zip', 'size': 240000000},
    {'name': 'cudart-llama-bin-win-cuda-13.5-x64.zip', 'size': 430000000},
    {'name': 'llama-b13171-bin-win-vulkan-x64.zip', 'size': 30000000},
    {'name': 'llama-b13171-bin-win-cpu-x64.zip', 'size': 20000000},
    {'name': 'llama-b13171-bin-ubuntu-cuda-13.5-arm64.tar.gz', 'size': 230000000},
    {'name': 'llama-b13171-bin-win-cuda-13.5-arm64.zip', 'size': 240000000},
    {'name': 'llama-b13171-bin-macos-arm64.tar.gz', 'size': 17281988},
    {'name': 'llama-b13171-bin-macos-x64.tar.gz', 'size': 12864698},
]

CPU_ASSET_NAME = 'llama-b13171-bin-ubuntu-x64.tar.gz'
CPU_ASSET_URL = ('https://github.com/ggml-org/llama.cpp/releases/download/'
                 f'b13171/{CPU_ASSET_NAME}')


# --- Helpers ----------------------------------------------------------------------


def _fake_run(result):
    """A `subprocess.run` stand-in returning the canned result."""
    def run(command, **kwargs):
        return result
    return run


class _FakeResponse:
    """A `urlopen` stand-in: chunked reads plus a Content-Length."""

    def __init__(self, chunks, length=None):
        self._chunks = list(chunks)
        self.length = length

    def read(self, size):
        if not self._chunks:
            return b''
        return self._chunks.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_tar_gz(path: Path, members: list[dict]) -> None:
    """A tar.gz whose members are `{'name', 'data'}` or symlink dicts
    (`{'name', 'type': 'symlink', 'linkname'}`)."""
    with tarfile.open(path, 'w:gz') as tar_handle:
        for member in members:
            info = tarfile.TarInfo(member['name'])
            if member.get('type') == 'symlink':
                info.type = tarfile.SYMTYPE
                info.linkname = member['linkname']
                info.size = 0
                tar_handle.addfile(info)
            else:
                data = member.get('data', b'')
                info.size = len(data)
                tar_handle.addfile(info, io.BytesIO(data))


def _pin_with_cpu_hash(tmp_path: Path, sha256: str | None) -> Path:
    """A pin file whose cpu/linux combo carries the given hash."""
    pin = {'build': 'b13171', 'variants': {'cpu': {'linux-x64': [
        {'name': CPU_ASSET_NAME, 'sha256': sha256}]}}}
    pin_path = tmp_path / 'pin.json'
    pin_path.write_text(json.dumps(pin), encoding='utf-8')
    return pin_path


# --- Build numbers and the version check -------------------------------------------


@pytest.mark.parametrize('text, expected', [
    ('version: 1.1.1-dev (build 13171, commit 88405c1af)', 13171),
    ('version: 1.1.1-dev (build 13171, commit 88405c1af)\n'
     'built with GNU 13.3.0 for Linux x86_64', 13171),
    ('b13171', 13171),
    ('no numbers at all', None),
])
def test_parse_build_number(text, expected):
    assert llama_runtime.parse_build_number(text) == expected


def test_check_version_returns_the_build_number(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=['llama-server', '--version'], returncode=0,
        stdout='version: 1.1.1-dev (build 13171, commit 88405c1af)\n',
        stderr='')
    monkeypatch.setattr(llama_runtime.subprocess, 'run', _fake_run(completed))
    assert llama_runtime.check_version(Path('/bin/llama-server')) == 13171


def test_check_version_rejects_an_old_build(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=['llama-server', '--version'], returncode=0,
        stdout='version: 1.1.1-dev (build 13000, commit abc)\n', stderr='')
    monkeypatch.setattr(llama_runtime.subprocess, 'run', _fake_run(completed))
    with pytest.raises(RuntimeError, match='older than the minimum'):
        llama_runtime.check_version(Path('/bin/llama-server'))


def test_check_version_rejects_unparseable_output(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=['llama-server', '--version'], returncode=0,
        stdout='hello\n', stderr='')
    monkeypatch.setattr(llama_runtime.subprocess, 'run', _fake_run(completed))
    with pytest.raises(RuntimeError, match='Could not parse'):
        llama_runtime.check_version(Path('/bin/llama-server'))


def test_check_version_reports_a_failing_binary(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=['llama-server', '--version'], returncode=1,
        stdout='', stderr='boom')
    monkeypatch.setattr(llama_runtime.subprocess, 'run', _fake_run(completed))
    with pytest.raises(RuntimeError, match='exited with 1'):
        llama_runtime.check_version(Path('/bin/llama-server'))


def test_check_version_reports_a_timeout(monkeypatch):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(cmd='llama-server', timeout=30)
    monkeypatch.setattr(llama_runtime.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='timed out'):
        llama_runtime.check_version(Path('/bin/llama-server'))


# --- Variant and platform detection ---------------------------------------------------


def test_select_variant_uses_the_driver_heuristic(monkeypatch):
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu',
                        lambda: {'name': 'NVIDIA GeForce RTX 3090',
                                 'driver_version': '550.54.14'})
    assert llama_runtime.select_variant() == 'cuda12'
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu',
                        lambda: {'name': 'NVIDIA GeForce RTX 5090',
                                 'driver_version': '580.65.08'})
    assert llama_runtime.select_variant() == 'cuda13'


def test_select_variant_without_nvidia_is_vulkan(monkeypatch):
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu', lambda: None)
    assert llama_runtime.select_variant() == 'vulkan'


def test_select_variant_override_and_rejection(monkeypatch):
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu', lambda: None)
    assert llama_runtime.select_variant('cpu') == 'cpu'
    with pytest.raises(RuntimeError, match='Unknown variant'):
        llama_runtime.select_variant('metal')


def test_select_variant_on_macos_is_the_metal_build(monkeypatch):
    # macOS ships a single build (the Metal one) — no GPU probe, no
    # variant choice.
    monkeypatch.setattr(llama_runtime.platform, 'system', lambda: 'Darwin')

    def fail_gpu_probe():
        raise AssertionError('macOS must not probe for an NVIDIA GPU')
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu', fail_gpu_probe)
    assert llama_runtime.select_variant() == llama_runtime.MACOS_VARIANT


@pytest.mark.parametrize('system, machine, expected', [
    ('linux', 'x86_64', 'linux-x64'),
    ('win32', 'AMD64', 'win-x64'),
    ('darwin', 'arm64', 'macos-arm64'),
    ('darwin', 'x86_64', 'macos-x64'),
])
def test_platform_key(monkeypatch, system, machine, expected):
    monkeypatch.setattr(llama_runtime.sys, 'platform', system)
    monkeypatch.setattr(llama_runtime.platform, 'machine', lambda: machine)
    assert llama_runtime.platform_key() == expected


@pytest.mark.parametrize('system, machine', [
    ('linux', 'aarch64'),
    ('darwin', 'riscv64'),
])
def test_platform_key_rejects_other_architectures(monkeypatch, system,
                                                  machine):
    monkeypatch.setattr(llama_runtime.sys, 'platform', system)
    monkeypatch.setattr(llama_runtime.platform, 'machine', lambda: machine)
    with pytest.raises(RuntimeError, match='No managed llama.cpp binaries'):
        llama_runtime.platform_key()


# --- Release-asset selection -----------------------------------------------------------


def test_select_assets_matches_by_regex_in_extraction_order():
    selected = llama_runtime.select_assets(REAL_ASSETS, 'cuda13', 'linux-x64')
    assert [asset['name'] for asset in selected] == [
        'llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz',
        'cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz',
    ]


def test_select_assets_handles_the_build_number_less_win_cudart():
    selected = llama_runtime.select_assets(REAL_ASSETS, 'cuda12', 'win-x64')
    assert [asset['name'] for asset in selected] == [
        'llama-b13171-bin-win-cuda-12.4-x64.zip',
        'cudart-llama-bin-win-cuda-12.4-x64.zip',
    ]


def test_select_assets_covers_every_variant_and_platform():
    for variant in llama_runtime.VARIANTS:
        for platform_name in ('linux-x64', 'win-x64'):
            selected = llama_runtime.select_assets(
                REAL_ASSETS, variant, platform_name)
            assert selected
            for asset in selected:
                assert 'arm64' not in asset['name']


def test_select_assets_matches_the_macos_metal_build():
    selected = llama_runtime.select_assets(REAL_ASSETS, 'metal', 'macos-arm64')
    assert [asset['name'] for asset in selected] == [
        'llama-b13171-bin-macos-arm64.tar.gz']
    selected = llama_runtime.select_assets(REAL_ASSETS, 'metal', 'macos-x64')
    assert [asset['name'] for asset in selected] == [
        'llama-b13171-bin-macos-x64.tar.gz']
    # macOS has no CUDA/vulkan asset patterns — there is no variant
    # choice there (install_binaries refuses an override).
    with pytest.raises(RuntimeError, match='No asset patterns'):
        llama_runtime.select_assets(REAL_ASSETS, 'vulkan', 'macos-arm64')


def test_select_assets_missing_asset_is_a_clear_error():
    without_vulkan = [asset for asset in REAL_ASSETS
                      if 'vulkan' not in asset['name']]
    with pytest.raises(RuntimeError, match='no vulkan asset') as error:
        llama_runtime.select_assets(without_vulkan, 'vulkan', 'linux-x64')
    # The message lists what the release actually carries.
    assert CPU_ASSET_NAME in str(error.value)


def test_select_assets_ambiguous_match_is_an_error():
    ambiguous = REAL_ASSETS + [
        {'name': 'llama-b13171-bin-ubuntu-cuda-12.7-x64.tar.gz', 'size': 1}]
    with pytest.raises(RuntimeError, match='multiple cuda12 assets'):
        llama_runtime.select_assets(ambiguous, 'cuda12', 'linux-x64')


# --- Pin file, hashing and download ------------------------------------------------------


def test_load_pin_rejects_missing_and_corrupt_files(tmp_path):
    with pytest.raises(RuntimeError, match='is missing'):
        llama_runtime.load_pin(tmp_path / 'absent.json')
    corrupt = tmp_path / 'pin.json'
    corrupt.write_text('{not json', encoding='utf-8')
    with pytest.raises(RuntimeError, match='not valid JSON'):
        llama_runtime.load_pin(corrupt)
    not_object = tmp_path / 'list.json'
    not_object.write_text('[]', encoding='utf-8')
    with pytest.raises(RuntimeError, match='JSON object'):
        llama_runtime.load_pin(not_object)


def test_sha256_of(tmp_path):
    target = tmp_path / 'file.bin'
    target.write_bytes(b'payload')
    assert llama_runtime.sha256_of(target) == hashlib.sha256(b'payload').hexdigest()


def test_download_file_streams_and_reports(monkeypatch, tmp_path):
    chunks = [b'a' * 10, b'b' * 5]
    monkeypatch.setattr(llama_runtime.urllib.request, 'urlopen',
                        lambda request, timeout=None:
                        _FakeResponse(chunks, length=15))
    reports = []
    destination = tmp_path / 'nested' / 'asset.tar.gz'
    llama_runtime.download_file('https://example.invalid/asset.tar.gz',
                                destination, asset_name='asset.tar.gz',
                                progress_callback=lambda name, done, total:
                                reports.append((name, done, total)))
    assert destination.read_bytes() == b'a' * 10 + b'b' * 5
    assert reports == [('asset.tar.gz', 10, 15), ('asset.tar.gz', 15, 15)]


def test_download_file_deletes_the_partial_file_on_failure(monkeypatch, tmp_path):
    def fail(request, timeout=None):
        raise llama_runtime.urllib.error.URLError('connection refused')
    monkeypatch.setattr(llama_runtime.urllib.request, 'urlopen', fail)
    destination = tmp_path / 'asset.zip'
    with pytest.raises(RuntimeError, match='Could not download'):
        llama_runtime.download_file('https://example.invalid/asset.zip',
                                    destination)
    assert not destination.exists()


def test_download_file_reports_the_http_code(monkeypatch, tmp_path):
    def fail(request, timeout=None):
        raise llama_runtime.urllib.error.HTTPError(
            request.full_url, 404, 'Not Found', {}, None)
    monkeypatch.setattr(llama_runtime.urllib.request, 'urlopen', fail)
    destination = tmp_path / 'asset.zip'
    with pytest.raises(RuntimeError, match='HTTP 404'):
        llama_runtime.download_file('https://example.invalid/asset.zip',
                                    destination)
    assert not destination.exists()


# --- Archive extraction ------------------------------------------------------------------


def test_extract_archive_flattens_a_root_folder(tmp_path):
    archive = tmp_path / 'build.tar.gz'
    _make_tar_gz(archive, [
        {'name': 'llama-b13171/llama-server', 'data': b'binary'},
        {'name': 'llama-b13171/libggml.so', 'data': b'lib'},
    ])
    destination = tmp_path / 'dest'
    llama_runtime.extract_archive(archive, destination)
    assert (destination / 'llama-server').read_bytes() == b'binary'
    assert (destination / 'libggml.so').exists()
    assert not (destination / 'llama-b13171').exists()


def test_extract_archive_flattens_nested_single_roots(tmp_path):
    archive = tmp_path / 'nested.tar.gz'
    _make_tar_gz(archive,
                 [{'name': 'outer/inner/llama-server', 'data': b'bin'}])
    destination = tmp_path / 'dest'
    llama_runtime.extract_archive(archive, destination)
    assert (destination / 'llama-server').exists()


def test_extract_archive_keeps_relative_symlinks(tmp_path):
    archive = tmp_path / 'build.tar.gz'
    _make_tar_gz(archive, [
        {'name': 'root/libfoo.so.1.2.0', 'data': b'lib'},
        {'name': 'root/libfoo.so.1', 'type': 'symlink',
         'linkname': 'libfoo.so.1.2.0'},
    ])
    destination = tmp_path / 'dest'
    llama_runtime.extract_archive(archive, destination)
    link = destination / 'libfoo.so.1'
    assert link.is_symlink()
    assert link.resolve() == (destination / 'libfoo.so.1.2.0').resolve()


def test_extract_archive_handles_zip(tmp_path):
    archive = tmp_path / 'build.zip'
    with zipfile.ZipFile(archive, 'w') as zip_handle:
        zip_handle.writestr('llama-b13171-bin-win-cuda-13.5-x64/'
                            'llama-server.exe', b'MZ')
        zip_handle.writestr('llama-b13171-bin-win-cuda-13.5-x64/cuda.dll',
                            b'dll')
    destination = tmp_path / 'dest'
    llama_runtime.extract_archive(archive, destination)
    assert (destination / 'llama-server.exe').exists()
    assert (destination / 'cuda.dll').exists()


def test_extract_archive_stages_next_to_the_destination(tmp_path,
                                                         monkeypatch):
    # Regression (B2/O3): the staging folder sits next to the destination,
    # not in the system temp dir — the CUDA archives are several hundred MiB,
    # and staging on the same file system turns every merge step into a
    # rename instead of a full copy.
    archive = tmp_path / 'build.zip'
    with zipfile.ZipFile(archive, 'w') as zip_handle:
        zip_handle.writestr('root/llama-server', b'MZ')
    destination = tmp_path / 'dest'
    staged = []
    real_mkdtemp = tempfile.mkdtemp

    def spy_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        staged.append(Path(path))
        return path

    monkeypatch.setattr(tempfile, 'mkdtemp', spy_mkdtemp)
    llama_runtime.extract_archive(archive, destination)

    # Staged under the destination's parent (not the system temp), and the
    # staging folder is cleaned up afterwards.
    assert len(staged) == 1
    assert staged[0].parent == destination.parent
    assert staged[0].name.startswith('.llama-extract-')
    assert not staged[0].exists()
    assert (destination / 'llama-server').read_bytes() == b'MZ'


def test_extract_archive_merges_and_keeps_first_on_collision(tmp_path):
    first = tmp_path / 'main.tar.gz'
    _make_tar_gz(first, [
        {'name': 'main-root/llama-server', 'data': b'binary'},
        {'name': 'main-root/LICENSE', 'data': b'main license'},
    ])
    second = tmp_path / 'cudart.tar.gz'
    _make_tar_gz(second, [
        {'name': 'cudart-root/libcudart.so.13', 'data': b'cudart'},
        {'name': 'cudart-root/LICENSE', 'data': b'cudart license'},
    ])
    destination = tmp_path / 'dest'
    llama_runtime.extract_archive(first, destination)
    llama_runtime.extract_archive(second, destination)
    assert (destination / 'llama-server').exists()
    assert (destination / 'libcudart.so.13').exists()
    assert (destination / 'LICENSE').read_bytes() == b'main license'


def test_extract_archive_rejects_other_formats(tmp_path):
    plain = tmp_path / 'not-an-archive.txt'
    plain.write_text('hello', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Unsupported archive format'):
        llama_runtime.extract_archive(plain, tmp_path / 'dest')


# --- Markers and binary resolution ---------------------------------------------------------


def test_marker_round_trip_and_completion(tmp_path):
    directory = tmp_path / 'b13171-cpu'
    llama_runtime.write_marker(directory, 'b13171', 'cpu')
    assert llama_runtime.read_marker(directory) == {'build': 'b13171',
                                                   'variant': 'cpu'}
    assert not llama_runtime.installation_complete(directory, 'b13171', 'cpu')
    (directory / 'llama-server').write_text('bin', encoding='utf-8')
    assert llama_runtime.installation_complete(directory, 'b13171', 'cpu')
    assert not llama_runtime.installation_complete(directory, 'b13170', 'cpu')
    assert not llama_runtime.installation_complete(directory, 'b13171',
                                                   'cuda13')


def test_read_marker_tolerates_corrupt_files(tmp_path):
    directory = tmp_path / 'dir'
    directory.mkdir()
    (directory / 'installed.json').write_text('{broken', encoding='utf-8')
    assert llama_runtime.read_marker(directory) is None


def test_find_binary_in_searches_recursively(tmp_path):
    nested = tmp_path / 'a' / 'b'
    nested.mkdir(parents=True)
    (nested / 'llama-server.exe').write_text('MZ', encoding='utf-8')
    assert llama_runtime.find_binary_in(tmp_path) == nested / 'llama-server.exe'
    assert llama_runtime.find_binary_in(tmp_path / 'absent') is None


def test_find_server_binary_prefers_the_configured_path(tmp_path):
    custom = tmp_path / 'my-llama-server'
    custom.write_text('bin', encoding='utf-8')
    path, error = llama_runtime.find_server_binary(str(custom))
    assert path == custom and error is None


def test_find_server_binary_reports_a_broken_configured_path():
    path, error = llama_runtime.find_server_binary('/nonexistent/llama-server')
    assert path is None
    assert 'llama-server binary path' in error


def test_find_server_binary_reports_a_missing_installation(tmp_path,
                                                            monkeypatch):
    monkeypatch.setattr(llama_runtime, 'BIN_ROOT', tmp_path / 'absent')
    path, error = llama_runtime.find_server_binary()
    assert path is None
    assert 'install.py' in error


def test_find_server_binary_prefers_the_selected_variant(tmp_path,
                                                         monkeypatch):
    bin_root = tmp_path / 'bin'
    cpu_dir = bin_root / 'b13171-cpu'
    vulkan_dir = bin_root / 'b13171-vulkan'
    for directory, variant in ((cpu_dir, 'cpu'), (vulkan_dir, 'vulkan')):
        directory.mkdir(parents=True)
        llama_runtime.write_marker(directory, 'b13171', variant)
        (directory / 'llama-server').write_text('bin', encoding='utf-8')
    monkeypatch.setattr(llama_runtime, 'BIN_ROOT', bin_root)
    monkeypatch.setattr(llama_runtime, 'select_variant', lambda: 'vulkan')
    path, error = llama_runtime.find_server_binary()
    assert path == vulkan_dir / 'llama-server' and error is None


def test_find_server_binary_prefers_the_newest_build_numerically(
        tmp_path, monkeypatch):
    # The folder names must sort by build number, not lexicographically:
    # 'b131' sorts before 'b1317' and 'b13171' as a string, though it is
    # the oldest build. The newest folder's marker carries no build (its
    # name's build is the fallback).
    bin_root = tmp_path / 'bin'
    oldest = bin_root / 'b131-vulkan'
    middle = bin_root / 'b1317-vulkan'
    newest = bin_root / 'b13171-vulkan'
    for directory, build in ((oldest, 'b131'), (middle, 'b1317')):
        directory.mkdir(parents=True)
        llama_runtime.write_marker(directory, build, 'vulkan')
        (directory / 'llama-server').write_text('bin', encoding='utf-8')
    newest.mkdir(parents=True)
    (newest / 'installed.json').write_text(
        json.dumps({'variant': 'vulkan'}), encoding='utf-8')
    (newest / 'llama-server').write_text('bin', encoding='utf-8')
    monkeypatch.setattr(llama_runtime, 'BIN_ROOT', bin_root)
    monkeypatch.setattr(llama_runtime, 'select_variant', lambda: 'vulkan')
    path, error = llama_runtime.find_server_binary()
    assert path == newest / 'llama-server' and error is None


def test_find_server_binary_ignores_dot_directories(tmp_path, monkeypatch):
    staging = tmp_path / '.staging' / 'b13171-cpu'
    staging.mkdir(parents=True)
    (staging / 'llama-server').write_text('bin', encoding='utf-8')
    monkeypatch.setattr(llama_runtime, 'BIN_ROOT', tmp_path)
    monkeypatch.setattr(llama_runtime, 'detect_nvidia_gpu', lambda: None)
    path, error = llama_runtime.find_server_binary()
    assert path is None
    assert 'No llama-server binary was found' in error


# --- The install flow ------------------------------------------------------------------------


@pytest.fixture
def install_environment(tmp_path, monkeypatch):
    """A null-hash pin file, a stubbed release, download and extraction,
    and a tmp BIN_ROOT — everything `install_binaries` needs, offline."""
    pin_path = _pin_with_cpu_hash(tmp_path, None)
    bin_root = tmp_path / 'bin'
    fetches = []
    downloads = []

    def fake_fetch(build):
        fetches.append(build)
        return REAL_ASSETS

    def fake_download(url, destination, asset_name='', progress_callback=None):
        downloads.append(url)
        destination.write_bytes(b'payload')

    def fake_extract(archive, destination):
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'llama-server').write_text('bin', encoding='utf-8')

    monkeypatch.setattr(llama_runtime, 'PIN_PATH', pin_path)
    monkeypatch.setattr(llama_runtime, 'BIN_ROOT', bin_root)
    monkeypatch.setattr(llama_runtime, 'platform_key', lambda: 'linux-x64')
    monkeypatch.setattr(llama_runtime, 'fetch_release_assets', fake_fetch)
    monkeypatch.setattr(llama_runtime, 'download_file', fake_download)
    monkeypatch.setattr(llama_runtime, 'extract_archive', fake_extract)
    return {'pin_path': pin_path, 'bin_root': bin_root, 'fetches': fetches,
            'downloads': downloads}


def test_install_refuses_null_hashes_before_downloading(install_environment):
    with pytest.raises(RuntimeError, match='no SHA-256') as error:
        llama_runtime.install_binaries(variant='cpu')
    assert install_environment['downloads'] == []
    assert 'tools/update_pin.py' in str(error.value)


def test_install_succeeds_with_allow_unverified(install_environment):
    destination = llama_runtime.install_binaries(variant='cpu',
                                                 allow_unverified=True)
    assert (destination / 'llama-server').exists()
    assert llama_runtime.read_marker(destination) == {'build': 'b13171',
                                                      'variant': 'cpu'}
    assert install_environment['downloads'] == [CPU_ASSET_URL]
    # The staging folder is gone after a completed run.
    assert not (install_environment['bin_root'] / '.staging').exists()


def test_install_is_idempotent(install_environment):
    first = llama_runtime.install_binaries(variant='cpu',
                                           allow_unverified=True)
    second = llama_runtime.install_binaries(variant='cpu',
                                            allow_unverified=True)
    assert first == second
    # The no-op run makes no network call at all.
    assert install_environment['fetches'] == ['b13171']
    assert len(install_environment['downloads']) == 1


def test_install_verifies_the_pin_hash(install_environment):
    _pin_with_cpu_hash(install_environment['pin_path'].parent,
                       hashlib.sha256(b'payload').hexdigest())
    destination = llama_runtime.install_binaries(variant='cpu')
    assert (destination / 'llama-server').exists()
    assert len(install_environment['downloads']) == 1


def test_install_deletes_a_hash_mismatch(install_environment):
    _pin_with_cpu_hash(install_environment['pin_path'].parent,
                       hashlib.sha256(b'expected').hexdigest())
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        llama_runtime.install_binaries(variant='cpu')
    staged = (install_environment['bin_root'] / '.staging' / 'b13171-cpu'
              / CPU_ASSET_NAME)
    assert not staged.exists()  # the corrupt file is deleted ...
    assert staged.parent.exists()  # ... but the staging folder is kept for resuming


def test_install_resumes_an_intact_staged_download(install_environment):
    _pin_with_cpu_hash(install_environment['pin_path'].parent,
                       hashlib.sha256(b'payload').hexdigest())
    staged = (install_environment['bin_root'] / '.staging' / 'b13171-cpu'
              / CPU_ASSET_NAME)
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b'payload')
    llama_runtime.install_binaries(variant='cpu')
    assert install_environment['downloads'] == []  # the intact download was reused
    assert (llama_runtime.installed_dir('b13171', 'cpu')
            / 'llama-server').exists()


def test_install_clears_an_incomplete_destination(install_environment):
    destination = llama_runtime.installed_dir('b13171', 'cpu')
    destination.mkdir(parents=True)
    (destination / 'stale').write_text('junk', encoding='utf-8')
    llama_runtime.install_binaries(variant='cpu', allow_unverified=True)
    assert not (destination / 'stale').exists()
    assert (destination / 'llama-server').exists()


def test_install_on_macos_installs_the_metal_build(install_environment,
                                                   monkeypatch):
    # macOS has no variant choice: the auto-detected variant is the
    # single (Metal) build, downloaded from the macos tarball.
    monkeypatch.setattr(llama_runtime, 'platform_key',
                        lambda: 'macos-arm64')
    monkeypatch.setattr(llama_runtime.platform, 'system', lambda: 'Darwin')
    destination = llama_runtime.install_binaries(allow_unverified=True)
    assert llama_runtime.read_marker(destination) == {'build': 'b13171',
                                                      'variant': 'metal'}
    assert install_environment['downloads'] == [
        'https://github.com/ggml-org/llama.cpp/releases/download/'
        'b13171/llama-b13171-bin-macos-arm64.tar.gz']


def test_install_on_macos_refuses_a_variant_override(install_environment,
                                                     monkeypatch):
    monkeypatch.setattr(llama_runtime, 'platform_key',
                        lambda: 'macos-arm64')
    with pytest.raises(RuntimeError, match='no variant choice on macOS'):
        llama_runtime.install_binaries(variant='cpu', allow_unverified=True)
    assert install_environment['downloads'] == []


# --- The pin tool ------------------------------------------------------------------------------


@pytest.fixture
def pin_tool_environment(tmp_path, monkeypatch):
    """A null-hash pin file with a stubbed release whose asset sizes match
    what the stubbed download writes (7 bytes), so the tool's size check
    passes."""
    pin_path = _pin_with_cpu_hash(tmp_path, None)
    sized_assets = [{**asset, 'size': 7} for asset in REAL_ASSETS]

    def fake_download(url, destination, asset_name='', progress_callback=None):
        destination.write_bytes(b'payload')

    monkeypatch.setattr(llama_runtime, 'PIN_PATH', pin_path)
    monkeypatch.setattr(llama_runtime, 'fetch_release_assets',
                        lambda build: sized_assets)
    monkeypatch.setattr(llama_runtime, 'download_file', fake_download)
    return pin_path


def test_update_pin_fills_the_hashes(pin_tool_environment):
    assert update_pin.main(['update_pin', 'b13171']) == 0
    pin = json.loads(pin_tool_environment.read_text(encoding='utf-8'))
    entry = pin['variants']['cpu']['linux-x64'][0]
    assert entry['sha256'] == hashlib.sha256(b'payload').hexdigest()
    assert pin['build'] == 'b13171'


def test_update_pin_accepts_a_bare_number(pin_tool_environment):
    assert update_pin.main(['update_pin', '13171']) == 0
    pin = json.loads(pin_tool_environment.read_text(encoding='utf-8'))
    assert pin['build'] == 'b13171'


def test_update_pin_fails_without_writing_when_an_asset_is_missing(
        pin_tool_environment, monkeypatch):
    without_cpu = [asset for asset in REAL_ASSETS if asset['name'] != CPU_ASSET_NAME]
    monkeypatch.setattr(llama_runtime, 'fetch_release_assets',
                        lambda build: [{**asset, 'size': 7} for asset in without_cpu])
    assert update_pin.main(['update_pin', 'b13171']) == 1
    pin = json.loads(pin_tool_environment.read_text(encoding='utf-8'))
    assert pin['variants']['cpu']['linux-x64'][0]['sha256'] is None


def test_update_pin_reports_a_size_mismatch(pin_tool_environment, monkeypatch):
    mismatched = [{**asset, 'size': 7} for asset in REAL_ASSETS]
    for asset in mismatched:
        if asset['name'] == CPU_ASSET_NAME:
            asset['size'] = 999
    monkeypatch.setattr(llama_runtime, 'fetch_release_assets',
                        lambda build: mismatched)
    assert update_pin.main(['update_pin', 'b13171']) == 1
    pin = json.loads(pin_tool_environment.read_text(encoding='utf-8'))
    assert pin['variants']['cpu']['linux-x64'][0]['sha256'] is None


def test_update_pin_rejects_bad_usage(pin_tool_environment):
    assert update_pin.main(['update_pin']) == 2
    assert update_pin.main(['update_pin', 'not-a-build']) == 2
