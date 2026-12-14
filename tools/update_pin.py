"""
Fill in `llama_cpp_pin.json`: download every release asset of a build,
compute their SHA-256 hashes, and rewrite the pin file.

Usage (stdlib only — run it with the system Python, before the venv
exists):

    python tools/update_pin.py b13171

The downloads are large (the CUDA archives alone are hundreds of MB
each), so the script prints progress per asset. The pin file is only
rewritten when every variant/platform combination it covers could be
pinned; when the release is missing an asset, every missing combination
is listed and the pin file is left untouched.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llama_runtime

_MIB = 1024 * 1024


def normalize_build(build: str) -> str:
    """`13171` and `b13171` both mean the release tag `b13171`."""
    build = build.strip()
    return f'b{build}' if build.isdigit() else build


def _progress_printer():
    """A download progress callback that prints every ~64 MiB."""
    reported = [0]

    def progress(asset_name: str, done: int, total: int | None) -> None:
        if total and done >= reported[0] + 64 * _MIB:
            reported[0] = done
            print(f'  {asset_name}: {done // _MIB} / {total // _MIB} MiB',
                  flush=True)

    return progress


def main(argv: list[str]) -> int:
    """Pin every asset of the given build; 0 on success, 1 on pinning
    errors (pin file untouched), 2 on usage errors."""
    if len(argv) != 2:
        print('Usage: python tools/update_pin.py <build>   (e.g. b13171)')
        return 2
    build = normalize_build(argv[1])
    if llama_runtime.parse_build_number(build) is None:
        print(f'"{argv[1]}" is not a build number or release tag '
              '(expected e.g. b13171).')
        return 2
    try:
        pin = llama_runtime.load_pin()
    except RuntimeError as error:
        print(f'Cannot read the pin file: {error}')
        return 1
    variants = pin.get('variants') or {}
    if not variants:
        print('The pin file records no variants — nothing to update.')
        return 1
    try:
        assets = llama_runtime.fetch_release_assets(build)
    except RuntimeError as error:
        print(f'Cannot fetch the release: {error}')
        return 1
    print(f'Release {build}: {len(assets)} assets.')

    new_variants: dict = {}
    errors: list[str] = []
    staging = Path(tempfile.mkdtemp(prefix='llama-pin-'))
    try:
        for variant, platforms in variants.items():
            for platform_name in platforms:
                try:
                    selected = llama_runtime.select_assets(
                        assets, variant, platform_name)
                except RuntimeError as error:
                    errors.append(f'{variant}/{platform_name}: {error}')
                    continue
                entries = []
                for asset in selected:
                    name = str(asset.get('name') or '')
                    expected_size = asset.get('size')
                    target = staging / name
                    print(f'Downloading {name} ...', flush=True)
                    try:
                        llama_runtime.download_file(
                            llama_runtime.asset_url(build, name), target,
                            asset_name=name,
                            progress_callback=_progress_printer())
                        actual_size = target.stat().st_size
                        if expected_size and actual_size != expected_size:
                            errors.append(
                                f'{name}: downloaded {actual_size} bytes, '
                                f'but the release lists {expected_size}.')
                            continue
                        digest = llama_runtime.sha256_of(target)
                    except RuntimeError as error:
                        errors.append(f'{name}: {error}')
                        continue
                    finally:
                        target.unlink(missing_ok=True)
                    print(f'  {name}: sha256 {digest}', flush=True)
                    entries.append({'name': name, 'sha256': digest})
                new_variants.setdefault(variant, {})[platform_name] = entries
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if errors:
        print('\nThese assets could not be pinned — the pin file was NOT '
              'updated:')
        for error in errors:
            print(f'  {error}')
        return 1
    pin['build'] = build
    pin['variants'] = new_variants
    llama_runtime.PIN_PATH.write_text(
        json.dumps(pin, indent=2) + '\n', encoding='utf-8')
    print(f'\n{llama_runtime.PIN_PATH} updated for build {build}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
