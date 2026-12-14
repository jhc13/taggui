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
