"""
The installer script (`install.py`, repo root): the venv path choice, the
Python-version gate, the summary, the flag pass-through and the failure
paths. Nothing real is created — the venv/pip subprocess runs and the
llama.cpp fetch are stubbed. The launchers (`install.sh` / `install.bat`)
are thin wrappers checked by inspection.
"""
import importlib.util
import subprocess
from pathlib import Path

import pytest

import llama_runtime

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'install_script', REPO_ROOT / 'install.py')
install = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(install)


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """Stub the venv/pip subprocess runs and the llama.cpp fetch; records
    what the install flow did."""
    monkeypatch.setattr(install.sys, 'platform', 'linux')
    monkeypatch.setattr(install, 'VENV_DIR', tmp_path / 'venv')
    state = {
        'tmp_path': tmp_path,
        'venv_returncode': 0,
        'pip_returncode': 0,
        'run_commands': [],
        'binaries_calls': [],
        'binaries_destination': tmp_path / 'bin' / 'llama.cpp' / 'b13171-cpu',
    }

    def fake_run(command, **kwargs):
        state['run_commands'].append(command)
        if 'venv' in command:
            if state['venv_returncode']:
                return subprocess.CompletedProcess(
                    command, state['venv_returncode'], '', '')
            venv_dir = Path(command[-1])
            (venv_dir / 'bin').mkdir(parents=True, exist_ok=True)
            (venv_dir / 'bin' / 'python').write_text('fake', encoding='utf-8')
            return subprocess.CompletedProcess(command, 0, '', '')
        returncode = state['pip_returncode'] if 'pip' in command else 0
        return subprocess.CompletedProcess(command, returncode, '', '')

    def fake_install_binaries(variant=None, allow_unverified=False,
                              progress_callback=None):
        state['binaries_calls'].append({'variant': variant,
                                        'allow_unverified': allow_unverified})
        return state['binaries_destination']

    monkeypatch.setattr(install.subprocess, 'run', fake_run)
    monkeypatch.setattr(llama_runtime, 'install_binaries',
                        fake_install_binaries)
    return state


def test_venv_python_path_per_platform(monkeypatch, tmp_path):
    monkeypatch.setattr(install, 'VENV_DIR', tmp_path / 'venv')
    monkeypatch.setattr(install.sys, 'platform', 'linux')
    assert install.venv_python() == tmp_path / 'venv' / 'bin' / 'python'
    monkeypatch.setattr(install.sys, 'platform', 'win32')
    assert install.venv_python() == tmp_path / 'venv' / 'Scripts' / 'python.exe'


def test_install_succeeds_and_summarizes(stubbed, capsys):
    assert install.main([]) == 0
    out = capsys.readouterr().out
    assert 'Creating the virtual environment' in out
    assert 'Summary:' in out
    assert 'venv created' in out
    assert 'requirements.txt installed' in out
    assert 'llama.cpp binaries ready in' in out
    # The run hint names the venv's interpreter (README step 5's form),
    # not the system `python`.
    assert 'venv/bin/python taggui/run_gui.py' in out
    assert stubbed['run_commands'][0] == [
        install.sys.executable, '-m', 'venv', str(stubbed['tmp_path'] / 'venv')]
    assert any('pip' in command for command in stubbed['run_commands'])
    assert stubbed['binaries_calls'] == [{'variant': None,
                                          'allow_unverified': False}]


def test_the_run_hint_names_the_windows_venv_interpreter(stubbed, monkeypatch,
                                                         capsys):
    monkeypatch.setattr(install.sys, 'platform', 'win32')
    # Pre-create the venv at the Windows layout so the reuse path runs.
    venv_dir = stubbed['tmp_path'] / 'venv'
    (venv_dir / 'Scripts').mkdir(parents=True)
    (venv_dir / 'Scripts' / 'python.exe').write_text('fake', encoding='utf-8')
    assert install.main([]) == 0
    assert 'venv\\Scripts\\python.exe taggui/run_gui.py' in \
        capsys.readouterr().out


def test_existing_venv_is_reused(stubbed, capsys):
    venv_dir = stubbed['tmp_path'] / 'venv'
    (venv_dir / 'bin').mkdir(parents=True)
    (venv_dir / 'bin' / 'python').write_text('fake', encoding='utf-8')
    assert install.main([]) == 0
    out = capsys.readouterr().out
    assert 'already exists' in out
    assert 'venv reused' in out
    assert not any('venv' in command for command in stubbed['run_commands'])


def test_skip_llama(stubbed, capsys):
    assert install.main(['--skip-llama']) == 0
    assert stubbed['binaries_calls'] == []
    assert 'skipped (--skip-llama)' in capsys.readouterr().out


def test_variant_and_unverified_flags_pass_through(stubbed):
    assert install.main(['--variant', 'cpu', '--allow-unverified']) == 0
    assert stubbed['binaries_calls'] == [{'variant': 'cpu',
                                          'allow_unverified': True}]


def test_invalid_variant_is_rejected(stubbed):
    with pytest.raises(SystemExit) as exit_info:
        install.main(['--variant', 'metal'])
    assert exit_info.value.code == 2


def test_old_python_is_rejected(monkeypatch, stubbed, capsys):
    monkeypatch.setattr(install.sys, 'version_info', (3, 10, 0))
    assert install.main([]) == 1
    assert 'too old' in capsys.readouterr().err
    assert stubbed['run_commands'] == []


def test_venv_failure_fails_the_install(stubbed, capsys):
    stubbed['venv_returncode'] = 1
    assert install.main([]) == 1
    assert 'Install failed' in capsys.readouterr().err


def test_pip_failure_fails_the_install(stubbed, capsys):
    stubbed['pip_returncode'] = 1
    assert install.main([]) == 1
    assert 'Install failed' in capsys.readouterr().err
    # The binaries step is never reached.
    assert stubbed['binaries_calls'] == []


def test_llama_failure_fails_the_install(stubbed, monkeypatch, capsys):
    def failing(variant=None, allow_unverified=False, progress_callback=None):
        raise RuntimeError('The pin file has no SHA-256 for an asset.')
    monkeypatch.setattr(llama_runtime, 'install_binaries', failing)
    assert install.main([]) == 1
    assert 'Install failed' in capsys.readouterr().err


def test_llama_progress_resets_the_offset_per_asset(capsys):
    # Regression (B1): the installer downloads several large archives in one
    # run (the CUDA runtime alone is ~370 MiB); one shared offset would leave
    # every later asset silent until nearly done — a multi-minute download
    # that looks hung. The offset resets when the asset changes, so each
    # asset reports from its own start.
    progress = install._llama_progress()
    asset_a = 'cuda-runtime.tar.gz'
    asset_b = 'model.tar.gz'
    for done in (16, 32, 48):  # asset A climbs to 48 MiB
        progress(asset_a, done * install._MIB, 100 * install._MIB)
    # Asset B at 16 MiB reports from its own start (not silent until ~64).
    progress(asset_b, 16 * install._MIB, 100 * install._MIB)
    out = capsys.readouterr().out
    assert f'{asset_b}: 16 / 100 MiB' in out


def test_oserror_from_the_filesystem_fails_the_install(stubbed, monkeypatch,
                                                       capsys):
    # Regression (B2-catch): the filesystem steps (venv creation,
    # extraction, the marker) can fail on permissions, a full disk or an
    # unwritable install folder — an actionable message, not a traceback.
    def failing(variant=None, allow_unverified=False, progress_callback=None):
        raise OSError('Disk quota exceeded')
    monkeypatch.setattr(llama_runtime, 'install_binaries', failing)
    assert install.main([]) == 1
    assert 'Install failed' in capsys.readouterr().err


def test_the_version_gate_is_reachable_on_old_pythons():
    # Regression (B3): `X | None` annotations raise TypeError at definition
    # time before Python 3.10, which would crash the module import before
    # `check_python_version` ever runs — the gate must be reachable on the
    # interpreters it catches. Both scripts defer every annotation.
    import inspect
    for module in (install, llama_runtime):
        assert 'from __future__ import annotations' in inspect.getsource(
            module)
    # The deferred form: annotations are unevaluated strings.
    assert all(isinstance(annotation, str)
               for annotation in install.main.__annotations__.values())
    # A module-level alias is NOT deferred by the future import (it is
    # evaluated at import time), so it must use `Optional`, not `|`.
    assert 'Optional[' in inspect.getsource(llama_runtime)
