"""
Managed llama.cpp runtime for the llama.cpp captioning models.

Downloads, verifies and locates the pinned prebuilt `llama-server`
binaries (ggml-org/llama.cpp releases) that the backend runs as a
subprocess. Stdlib only — no Qt imports and no third-party packages —
because `install.py` imports this module before the virtual environment
exists, and the captioning backend imports it lazily (by file location)
when a llama-server model is loaded.

The pin file (`llama_cpp_pin.json`, repo root) records the release build
and, per variant and platform, the release asset names with their
SHA-256 hashes. `tools/update_pin.py <build>` fills the hashes in by
downloading every matching asset. A null hash means unverified: the
installer refuses it unless `--allow-unverified` is passed.

Binaries are extracted to `bin/llama.cpp/<build>-<variant>/` (git-
ignored) as one flat folder — the CUDA runtime libraries must sit next
to the binary, and the archives' internal root folders vary — with an
`installed.json` marker (`{"build": ..., "variant": ...}`) that makes
re-running the installer a no-op.
"""

# The installer must import this module on any Python the user might have
# (its own version gate reports too-old interpreters), so every annotation
# stays unevaluated: `X | None` syntax raises TypeError at definition time
# before Python 3.10.
from __future__ import annotations

import hashlib
import http.client
import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent
PIN_PATH = REPO_ROOT / 'llama_cpp_pin.json'
BIN_ROOT = REPO_ROOT / 'bin' / 'llama.cpp'

REPOSITORY = 'ggml-org/llama.cpp'
USER_AGENT = 'taggui-describe-installer'
_CHUNK = 1024 * 1024

#: The oldest llama.cpp build this app accepts. Qwen4 support merged
#: into llama.cpp in December 2026 (PR #33626); b13171 is the pinned,
#: verified baseline. Newer builds should work too but are not pinned.
MINIMUM_BUILD = 13171

#: A CUDA 13 build needs a newer NVIDIA driver than a CUDA 12 build, and
#: RTX 50-series (Blackwell) cards probably need the CUDA 13 build. The
#: driver threshold is an unverified heuristic — override the variant
#: (`--variant cuda12|cuda13|vulkan|cpu`) when in doubt.
CUDA13_MIN_DRIVER = 580

VARIANTS = ('cuda12', 'cuda13', 'vulkan', 'cpu')

#: The macOS build flavor. macOS ships a single llama.cpp build (the Metal
#: one) — there is no variant choice there, so this is not part of
#: `VARIANTS` (the `--variant` choices): `select_variant` returns it on
#: macOS and `install_binaries` refuses an override there.
MACOS_VARIANT = 'metal'

#: A download progress callback: (asset name, bytes done, bytes total or
#: None when the server sent no Content-Length).
# `Optional[int]` and not `int | None`: this alias is evaluated at import
# time, and the installer must import the module before Python 3.10 (see
# the `__future__` import above).
ProgressCallback = Callable[[str, int, Optional[int]], None]

#: Regexes for one variant's assets on one platform, in extraction
#: order (the model archive first, the CUDA runtime archive second). The
#: CUDA MINOR version changes between builds, so only the major version
#: is matched; the Windows CUDA runtime archive carries no build number
#: at all (verified against the b13171 release listing).
ASSET_PATTERNS = {
    ('cuda12', 'linux-x64'): (
        r'^llama-b\d+-bin-ubuntu-cuda-12\.\d+-x64\.tar\.gz$',
        r'^cudart-llama-b\d+-bin-ubuntu-cuda-12\.\d+-x64\.tar\.gz$',
    ),
    ('cuda12', 'win-x64'): (
        r'^llama-b\d+-bin-win-cuda-12\.\d+-x64\.zip$',
        r'^cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$',
    ),
    ('cuda13', 'linux-x64'): (
        r'^llama-b\d+-bin-ubuntu-cuda-13\.\d+-x64\.tar\.gz$',
        r'^cudart-llama-b\d+-bin-ubuntu-cuda-13\.\d+-x64\.tar\.gz$',
    ),
    ('cuda13', 'win-x64'): (
        r'^llama-b\d+-bin-win-cuda-13\.\d+-x64\.zip$',
        r'^cudart-llama-bin-win-cuda-13\.\d+-x64\.zip$',
    ),
    ('vulkan', 'linux-x64'): (
        r'^llama-b\d+-bin-ubuntu-vulkan-x64\.tar\.gz$',
    ),
    ('vulkan', 'win-x64'): (
        r'^llama-b\d+-bin-win-vulkan-x64\.zip$',
    ),
    ('cpu', 'linux-x64'): (
        r'^llama-b\d+-bin-ubuntu-x64\.tar\.gz$',
    ),
    ('cpu', 'win-x64'): (
        r'^llama-b\d+-bin-win-cpu-x64\.zip$',
    ),
    # macOS ships a single build (the Metal one) — no CUDA runtime archive
    # beside it (verified against the b13171 release listing; the archive
    # extracts under `llama-b13171/` with the binary and its dylibs at its
    # root).
    ('metal', 'macos-arm64'): (
        r'^llama-b\d+-bin-macos-arm64\.tar\.gz$',
    ),
    ('metal', 'macos-x64'): (
        r'^llama-b\d+-bin-macos-x64\.tar\.gz$',
    ),
}


# --- Version and build numbers -------------------------------------------------


def parse_build_number(text: str) -> int | None:
    """The build number from a `--version` output or a release tag.

    The pinned binary prints e.g.
    `version: 1.1.1-dev (build 13171, commit 88405c1af)`; release tags
    look like `b13171`. Both forms are accepted; anything else is None.
    """
    match = re.search(r'build[^\d]{0,4}(\d+)', text)
    if match:
        return int(match.group(1))
    match = re.search(r'\bb(\d+)\b', text)
    if match:
        return int(match.group(1))
    return None


def check_version(binary_path: Path) -> int:
    """Run `binary_path --version`, parse the build, enforce MINIMUM_BUILD.

    Returns the build number. A binary older than the minimum (no Qwen4
    support) or one whose output cannot be parsed is a clear error.
    """
    try:
        result = subprocess.run([str(binary_path), '--version'],
                                capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f'"{binary_path}" --version timed out.') from error
    except OSError as error:
        raise RuntimeError(
            f'Could not run "{binary_path}" --version: {error}') from error
    output = f'{result.stdout}\n{result.stderr}'.strip()
    if result.returncode != 0:
        raise RuntimeError(f'"{binary_path}" --version exited with '
                           f'{result.returncode}: {output}')
    build = parse_build_number(output)
    if build is None:
        raise RuntimeError(f'Could not parse a build number from '
                           f'"{binary_path}" --version output: {output!r}')
    if build < MINIMUM_BUILD:
        raise RuntimeError(
            f'The llama-server build b{build} at "{binary_path}" is older '
            f'than the minimum supported build b{MINIMUM_BUILD} (Qwen4 '
            'support). Run install.py to install the pinned build.')
    return build


# --- GPU and platform detection -------------------------------------------------


def detect_nvidia_gpu() -> dict | None:
    """The first NVIDIA GPU's name and driver version, or None.

    Runs `nvidia-smi` (present wherever the NVIDIA driver is installed);
    None when there is no NVIDIA GPU or the tool cannot run.
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,driver_version',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    name, _, driver = result.stdout.strip().splitlines()[0].partition(', ')
    return {'name': name.strip(), 'driver_version': driver.strip()}


def driver_major_version(driver_version: str) -> int | None:
    """The major number of a driver version string like `580.65.08`."""
    match = re.match(r'(\d+)', driver_version.strip())
    return int(match.group(1)) if match else None


def select_variant(override: str | None = None) -> str:
    """Which variant to install: the manual override, else GPU detection.

    macOS ships a single build (the Metal one) — `MACOS_VARIANT`, with no
    choice there (`install_binaries` refuses an override on macOS). An
    NVIDIA GPU gets a CUDA build — CUDA 13 when the driver is new enough
    (the unverified `CUDA13_MIN_DRIVER` heuristic), CUDA 12 otherwise.
    Without an NVIDIA GPU the default is `vulkan`; `cpu` is a manual
    choice. The override must be one of `VARIANTS`.
    """
    if override is not None:
        if override not in VARIANTS:
            raise RuntimeError(f'Unknown variant "{override}" — choose '
                               f'from: {", ".join(VARIANTS)}.')
        return override
    if platform.system() == 'Darwin':
        return MACOS_VARIANT
    gpu = detect_nvidia_gpu()
    if gpu is None:
        return 'vulkan'
    driver = driver_major_version(gpu['driver_version'])
    if driver is not None and driver >= CUDA13_MIN_DRIVER:
        return 'cuda13'
    return 'cuda12'


def platform_key() -> str:
    """This machine's platform key: `linux-x64`, `win-x64`, `macos-arm64`
    or `macos-x64`.

    Other architectures have no managed binaries — the error points at
    the custom-path setting instead of failing obscurely later.
    """
    machine = platform.machine().lower()
    if sys.platform == 'darwin':
        # Apple Silicon reports `arm64`, Intel Macs `x86_64` — the release
        # carries one tarball per architecture.
        if machine == 'arm64':
            return 'macos-arm64'
        if machine in ('x86_64', 'amd64'):
            return 'macos-x64'
        raise RuntimeError(
            f'No managed llama.cpp binaries exist for {machine}. Set a '
            'custom llama-server path (the "llama-server binary path" '
            'setting) instead.')
    if machine not in ('x86_64', 'amd64'):
        raise RuntimeError(
            f'No managed llama.cpp binaries exist for {machine}. Set a '
            'custom llama-server path (the "llama-server binary path" '
            'setting) instead.')
    if sys.platform == 'linux':
        return 'linux-x64'
    if sys.platform == 'win32':
        return 'win-x64'
    raise RuntimeError(
        f'No managed llama.cpp binaries exist for {sys.platform}. Set a '
        'custom llama-server path (the "llama-server binary path" '
        'setting) instead.')


# --- Release assets ------------------------------------------------------------


def asset_url(build: str, asset_name: str) -> str:
    """The download URL of one release asset."""
    return (f'https://github.com/{REPOSITORY}/releases/download/'
            f'{build}/{asset_name}')


def fetch_release_assets(build: str) -> list[dict]:
    """The release's asset list from the GitHub API (stdlib urllib)."""
    url = f'https://api.github.com/repos/{REPOSITORY}/releases/tags/{build}'
    request = urllib.request.Request(url,
                                     headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as error:
        hint = (' — GitHub limits unauthenticated API requests to 60 per '
                'hour per IP' if error.code in (403, 429) else '')
        raise RuntimeError(f'Could not fetch the release "{build}" from '
                           f'{url}: HTTP {error.code}{hint}') from error
    except OSError as error:
        raise RuntimeError(f'Could not fetch the release "{build}" from '
                           f'{url}: {error}') from error
    assets = data.get('assets') or []
    if not assets:
        raise RuntimeError(f'The release "{build}" has no downloadable '
                           f'assets ({url}).')
    return assets


def select_assets(assets: list[dict], variant: str, platform_name: str) -> list[dict]:
    """The release assets for one variant on one platform, matched by regex.

    A release may be missing an asset; the error then lists the pattern
    tried and every asset name the release actually carries. More than
    one match for a pattern is ambiguous and also an error.
    """
    patterns = ASSET_PATTERNS.get((variant, platform_name))
    if patterns is None:
        raise RuntimeError(f'No asset patterns for the "{variant}" variant '
                           f'on {platform_name}.')
    names = [str(asset.get('name') or '') for asset in assets]
    selected = []
    for pattern in patterns:
        matches = [name for name in names if re.match(pattern, name)]
        if not matches:
            raise RuntimeError(
                f'The release has no {variant} asset for {platform_name} '
                f'matching {pattern}. Assets in the release: '
                f'{", ".join(sorted(names)) if names else "(none)"}')
        if len(matches) > 1:
            raise RuntimeError(
                f'The release has multiple {variant} assets for '
                f'{platform_name} matching {pattern}: '
                f'{", ".join(sorted(matches))}')
        name = matches[0]
        selected.append(next(asset for asset in assets
                             if asset.get('name') == name))
    return selected


# --- Pin file -------------------------------------------------------------------


def load_pin(path: Path | None = None) -> dict:
    """The pin file as a dict, with clear errors for missing/corrupt files."""
    path = PIN_PATH if path is None else path
    if not path.is_file():
        raise RuntimeError(f'The pin file {path} is missing. It records the '
                           'pinned llama.cpp build and the asset hashes.')
    try:
        pin = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise RuntimeError(f'The pin file {path} is not valid JSON: {error}'
                           ) from error
    if not isinstance(pin, dict):
        raise RuntimeError(f'The pin file {path} must contain a JSON object.')
    return pin


# --- Download, hashing, extraction ------------------------------------------------


def sha256_of(path: Path) -> str:
    """The SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, asset_name: str = '',
                  progress_callback: ProgressCallback | None = None) -> None:
    """Stream `url` into `destination`, reporting progress.

    `progress_callback(asset_name, downloaded_bytes, total_bytes | None)`
    is called per chunk. A failed download deletes the partial file (the
    error names the exact URL, so it can also be fetched manually).
    """
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            total = response.length
            done = 0
            with open(destination, 'wb') as handle:
                while True:
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress_callback is not None:
                        progress_callback(asset_name, done, total)
    except urllib.error.HTTPError as error:
        _delete_partial(destination)
        raise RuntimeError(f'Could not download {url}: HTTP {error.code}'
                           ) from error
    except urllib.error.URLError as error:
        _delete_partial(destination)
        raise RuntimeError(f'Could not download {url}: {error.reason}'
                           ) from error
    except (OSError, http.client.IncompleteRead) as error:
        _delete_partial(destination)
        raise RuntimeError(f'Could not download {url}: {error}') from error


def _delete_partial(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def extract_archive(archive: Path, destination: Path) -> None:
    """Extract a .zip or .tar.gz into `destination` as one flat folder.

    The archives nest their payload in a root folder whose name varies
    between archives (verified: the b13171 Linux CUDA build extracts
    under `llama-b13171/`, the CUDA runtime archive under its own full
    name), and the runtime libraries must sit next to the binary — so
    each archive is extracted into a fresh staging folder, a lone root
    folder is flattened away, and the contents are merged into the
    destination. `find_binary_in` still searches recursively, for
    layouts that do not fit this.

    The staging folder sits next to the destination, not in the system
    temp dir: the CUDA archives are several hundred MiB, and staging on
    the same file system turns every merge step into a rename instead of
    a full copy.
    """
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.llama-extract-',
                                    dir=str(destination.parent)))
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zip_handle:
                zip_handle.extractall(staging)
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive, 'r:*') as tar_handle:
                if sys.version_info >= (3, 11, 4):
                    # The filter argument (3.11.4+/3.12+) silences the
                    # Python 3.14 default-change warning; 'fully_trusted'
                    # keeps the historical behavior — these are the
                    # pinned release's own archives.
                    tar_handle.extractall(staging, filter='fully_trusted')
                else:
                    tar_handle.extractall(staging)
        else:
            raise RuntimeError(f'Unsupported archive format: {archive}')
        _flatten_single_root(staging)
        _merge_into(staging, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _flatten_single_root(directory: Path) -> None:
    """Move a lone top-level folder's contents up one level, repeatedly.

    A freshly extracted archive that holds exactly one directory holds
    its payload under a root folder; flattening puts the binary and its
    libraries in the same folder whatever that root is named.
    """
    while True:
        entries = list(directory.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            return
        root = entries[0]
        for entry in root.iterdir():
            shutil.move(str(entry), str(directory / entry.name))
        shutil.rmtree(root)


def _merge_into(source: Path, destination: Path) -> None:
    """Move every entry of `source` into `destination`; a name that
    already exists there is kept (the duplicate is discarded)."""
    for entry in source.iterdir():
        target = destination / entry.name
        if target.exists():
            continue
        shutil.move(str(entry), str(target))


# --- Markers and binary resolution -------------------------------------------------


def installed_dir(build: str, variant: str) -> Path:
    """The managed folder for one build and variant."""
    return BIN_ROOT / f'{build}-{variant}'


def read_marker(directory: Path) -> dict | None:
    """The `installed.json` marker of a variant folder, or None."""
    marker_file = directory / 'installed.json'
    if not marker_file.is_file():
        return None
    try:
        data = json.loads(marker_file.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def write_marker(directory: Path, build: str, variant: str) -> None:
    """Record a completed installation so re-running is a no-op."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'installed.json').write_text(
        json.dumps({'build': build, 'variant': variant}, indent=2) + '\n',
        encoding='utf-8')


def installation_complete(directory: Path, build: str, variant: str) -> bool:
    """True when the folder's marker matches and the binary is present."""
    marker = read_marker(directory)
    if (marker is None or marker.get('build') != build
            or marker.get('variant') != variant):
        return False
    return find_binary_in(directory) is not None


def find_binary_in(directory: Path) -> Path | None:
    """The llama-server binary inside a folder (recursive — the archives'
    internal layouts vary)."""
    if not directory.is_dir():
        return None
    names = (('llama-server.exe', 'llama-server') if sys.platform == 'win32'
             else ('llama-server', 'llama-server.exe'))
    for name in names:
        for candidate in sorted(directory.rglob(name)):
            if candidate.is_file():
                return candidate
    return None


def find_server_binary(configured_path: str = '') -> tuple[Path | None, str | None]:
    """(binary path, error) for the llama-server binary to use.

    The user-configured custom path comes first — a configured path that
    is not a file is an error, never a silent fallback. Otherwise the
    managed folders under `bin/llama.cpp/` are searched, preferring the
    variant the current GPU selects (by the folder's marker), then the
    rest newest first — by build number, not lexicographically.
    """
    if configured_path:
        path = Path(configured_path)
        if path.is_file():
            return path, None
        return None, (
            f'The configured llama-server path was not found: '
            f'{configured_path}. Fix or clear the "llama-server binary '
            'path" setting, or run install.py to install the managed '
            'binaries.')
    if not BIN_ROOT.is_dir():
        return None, (
            f'No llama.cpp binaries are installed ({BIN_ROOT} does not '
            'exist). Run install.py to download them.')
    directories = [directory for directory in BIN_ROOT.iterdir()
                   if directory.is_dir()
                   and not directory.name.startswith('.')]
    try:
        preferred_variant = select_variant()
    except RuntimeError:
        preferred_variant = None

    def preference(directory: Path) -> tuple[int, int, str]:
        # The preferred variant first, then the newest build — compared
        # by number: lexicographic name order is wrong across digit
        # boundaries and for consecutive builds (the folder names are
        # `b<build>-<variant>`, and 'b13170' sorts before 'b13171' as a
        # string though it is the older build). The marker's build, else
        # the name's, else 0 (an unrecognizable folder sorts last). The
        # name tie-break makes the order total, so the initial listing
        # order does not matter.
        marker = read_marker(directory) or {}
        build = (parse_build_number(str(marker.get('build') or ''))
                 or parse_build_number(directory.name) or 0)
        return (0 if marker.get('variant') == preferred_variant else 1,
                -build, directory.name)

    directories.sort(key=preference)
    for directory in directories:
        binary = find_binary_in(directory)
        if binary is not None:
            return binary, None
    return None, (
        f'No llama-server binary was found under {BIN_ROOT}. Run install.py '
        'to (re)install it.')


# --- The install flow ---------------------------------------------------------------


def install_binaries(variant: str | None = None, allow_unverified: bool = False,
                     progress_callback: ProgressCallback | None = None) -> Path:
    """Fetch the pinned binaries for `variant` (auto-detected when None).

    Returns the variant folder under `bin/llama.cpp/`. Idempotent: when
    the folder's marker already matches the pin and the binary is
    present, nothing happens — no network at all. Otherwise the release
    assets are selected by regex and each one's SHA-256 is checked
    against the pin file; a null (or missing) hash is refused unless
    `allow_unverified`, before any download. A failed run keeps its
    staging folder so a re-run resumes the intact downloads; a completed
    run deletes it.

    macOS has no variant choice — the release carries a single (Metal)
    build there, so an explicit `variant` is refused and the auto-detected
    one is `MACOS_VARIANT`.
    """
    pin = load_pin()
    build = str(pin.get('build') or '')
    if not build:
        raise RuntimeError(f'The pin file {PIN_PATH} records no build number.')
    platform_name = platform_key()
    if variant is None:
        variant = select_variant()
    elif variant not in VARIANTS:
        raise RuntimeError(f'Unknown variant "{variant}" — choose from: '
                           f'{", ".join(VARIANTS)}.')
    if platform_name.startswith('macos') and variant != MACOS_VARIANT:
        raise RuntimeError(
            f'The macOS build is the Metal build — there is no variant '
            f'choice on macOS. Drop --variant to install it.')

    destination = installed_dir(build, variant)
    if installation_complete(destination, build, variant):
        return destination

    assets = fetch_release_assets(build)
    selected = select_assets(assets, variant, platform_name)
    pin_entries = {
        str(entry.get('name') or ''): entry
        for entry in ((pin.get('variants', {}).get(variant) or {})
                      .get(platform_name) or [])
    }
    for asset in selected:
        name = str(asset.get('name') or '')
        expected = (pin_entries.get(name) or {}).get('sha256')
        if not expected and not allow_unverified:
            raise RuntimeError(
                f'The pin file has no SHA-256 for "{name}" '
                f'({variant}/{platform_name}). Run tools/update_pin.py '
                f'{build} to fill it in, or pass --allow-unverified to '
                'install without verification.')

    # A clean slate: leftovers of a failed run are re-derived from scratch.
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    staging = BIN_ROOT / '.staging' / f'{build}-{variant}'
    staging.mkdir(parents=True, exist_ok=True)
    completed = False
    try:
        for asset in selected:
            name = str(asset.get('name') or '')
            expected = (pin_entries.get(name) or {}).get('sha256')
            staged = staging / name
            if staged.is_file() and expected and sha256_of(staged) == expected:
                continue  # an earlier run already downloaded it intact
            download_file(asset_url(build, name), staged, asset_name=name,
                          progress_callback=progress_callback)
            if expected:
                actual = sha256_of(staged)
                if actual != expected:
                    staged.unlink(missing_ok=True)
                    raise RuntimeError(
                        f'SHA-256 mismatch for {name}: expected {expected}, '
                        f'got {actual}. The file was deleted — run the '
                        'installer again to download it.')
        for asset in selected:
            extract_archive(staging / str(asset.get('name')), destination)
        if find_binary_in(destination) is None:
            raise RuntimeError(
                f'No llama-server binary was found under {destination} after '
                'extraction — the release layout may have changed; report it.')
        write_marker(destination, build, variant)
        completed = True
    finally:
        if completed:
            shutil.rmtree(staging, ignore_errors=True)
            try:
                # Only succeeds when the staging root is empty — a failed
                # sibling variant's downloads must survive it.
                (BIN_ROOT / '.staging').rmdir()
            except OSError:
                pass
    return destination
