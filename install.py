"""
One-shot installer for the app: creates the virtual environment, installs
requirements.txt into it, and fetches the pinned llama.cpp binaries
(see `llama_runtime.py`).

Usage (stdlib only — runs with the system Python, before the venv
exists):

    python install.py [--variant cuda12|cuda13|vulkan|cpu]
                      [--skip-llama] [--allow-unverified]

Safe to re-run: an existing venv is reused, pip skips satisfied
requirements, and an already-installed llama.cpp variant folder is a
no-op. The launchers `install.sh` / `install.bat` are thin wrappers
around this script; the manual steps in README.md still work unchanged.
"""
# The version gate below must be reachable on the too-old interpreters it
# catches: `X | None` annotations raise TypeError at definition time before
# Python 3.10, which would crash the import before `check_python_version`
# ever runs. Keep every annotation unevaluated.
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llama_runtime

VENV_DIR = REPO_ROOT / 'venv'
REQUIREMENTS = REPO_ROOT / 'requirements.txt'
_MIB = 1024 * 1024


def venv_python() -> Path:
    """The venv's interpreter (its layout differs on Windows)."""
    if sys.platform == 'win32':
        return VENV_DIR / 'Scripts' / 'python.exe'
    return VENV_DIR / 'bin' / 'python'


def check_python_version() -> None:
    """The app needs Python 3.11+ (3.12 recommended) — check before
    creating the venv with the system interpreter."""
    if sys.version_info < (3, 11):
        raise RuntimeError(
            f'Python {sys.version_info[0]}.{sys.version_info[1]} is too old '
            '— the app needs Python 3.11 or newer (3.12 recommended). '
            'Install it from python.org and re-run.')


def create_venv() -> bool:
    """Create the venv when missing; True when it was created now."""
    if venv_python().is_file():
        print(f'venv: {VENV_DIR.name}/ already exists — reusing it.')
        return False
    print(f'Creating the virtual environment in {VENV_DIR.name}/ ...')
    result = subprocess.run([sys.executable, '-m', 'venv', str(VENV_DIR)])
    if result.returncode != 0 or not venv_python().is_file():
        raise RuntimeError(
            f'Could not create the virtual environment in {VENV_DIR}. '
            'Install Python 3.12 (or 3.11) from python.org and re-run.')
    return True


def install_requirements() -> None:
    print('Installing requirements.txt into the venv (several gigabytes '
          'the first time) ...')
    result = subprocess.run([str(venv_python()), '-m', 'pip', 'install',
                             '-r', str(REQUIREMENTS)])
    if result.returncode != 0:
        raise RuntimeError('pip install -r requirements.txt failed — see '
                           'the output above.')


def _llama_progress():
    """A download progress callback that prints every ~16 MiB.

    The offset resets when the asset changes: the installer downloads
    several large archives in one run (the CUDA runtime alone is ~370
    MiB), and one shared offset would leave every later asset silent
    until nearly done — a multi-minute download that looks hung.
    """
    reported = [0, '']

    def progress(asset_name: str, done: int, total: int | None) -> None:
        if asset_name != reported[1]:
            reported[0] = 0
            reported[1] = asset_name
        if total and done >= reported[0] + 16 * _MIB:
            reported[0] = done
            print(f'  {asset_name}: {done // _MIB} / {total // _MIB} MiB',
                  flush=True)

    return progress


def main(argv: list[str] | None = None) -> int:
    """0 on success, 1 on any install failure (the message says why)."""
    parser = argparse.ArgumentParser(
        description='Create the venv, install requirements.txt, and fetch '
                    'the pinned llama.cpp binaries.')
    parser.add_argument('--variant', choices=llama_runtime.VARIANTS,
                        default=None,
                        help='which llama.cpp build variant to install '
                             '(default: auto-detect from the GPU; macOS '
                             'has no choice — it always installs the '
                             'single Metal build)')
    parser.add_argument('--skip-llama', action='store_true',
                        help='skip the llama.cpp binary download')
    parser.add_argument('--allow-unverified', action='store_true',
                        help='install binaries whose pin-file hash is null '
                             '(unverified downloads)')
    args = parser.parse_args(argv)

    done: list[str] = []
    try:
        check_python_version()
        created = create_venv()
        done.append(f'venv {"created" if created else "reused"} at '
                    f'{VENV_DIR.name}/')
        install_requirements()
        done.append('requirements.txt installed')
        if args.skip_llama:
            done.append('llama.cpp binaries skipped (--skip-llama)')
        else:
            destination = llama_runtime.install_binaries(
                variant=args.variant, allow_unverified=args.allow_unverified,
                progress_callback=_llama_progress())
            done.append(f'llama.cpp binaries ready in {destination}')
    except (RuntimeError, OSError) as error:
        # OSError: the filesystem steps (venv creation, extraction, the
        # marker) can fail on permissions, a full disk or an unwritable
        # install folder — an actionable message, not a traceback.
        print(f'\nInstall failed: {error}', file=sys.stderr)
        return 1
    print('\nSummary:')
    for item in done:
        print(f'  - {item}')
    # The venv interpreter, relative to the app folder — the same form
    # README step 5 shows (the system `python` may not be the interpreter
    # the venv was created with, so the hint must name the venv's).
    interpreter = (f'{VENV_DIR.name}\\Scripts\\python.exe'
                   if sys.platform == 'win32'
                   else f'{VENV_DIR.name}/bin/python')
    print('\nRun the app from the app folder with:  '
          f'{interpreter} taggui/run_gui.py')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
