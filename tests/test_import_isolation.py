"""
The app's lazy-startup invariant (AGENTS.md "Lazy startup"): a
browsing/tagging session must not import the heavy ML libraries
(torch, transformers, onnxruntime, llama_cpp, bitsandbytes), and the
per-captioner backends must each load only their own libraries.

These checks run in a clean subprocess: other tests import many app modules
in-process, so an in-process `sys.modules` check would measure the wrong
thing. The subprocess gets its own temp QSettings and XDG directories, so it
also never touches the developer's real settings or database.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TAGGUI_DIR = REPO_ROOT / 'taggui'

# The libraries that must never be imported by a non-captioning session.
HEAVY_MODULES = ('torch', 'transformers', 'onnxruntime', 'llama_cpp',
                 'bitsandbytes')

_PROLOGUE = """
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
sys.path.insert(0, {taggui_dir!r})
"""

_CHECK = """
import sys
{import_statement}
leaked = [name for name in {heavy!r} if name in sys.modules]
assert not leaked, f'heavy libraries imported: {{leaked}}'
"""


def _run_clean(import_statement: str, extra_assert: str = '',
               tmp_path: Path = None) -> str:
    """Run `import_statement` in a fresh interpreter; return the stdout."""
    isolated = (tmp_path if tmp_path is not None
                else Path('/tmp/opencode/taggui-tests-subprocess'))
    isolated.mkdir(parents=True, exist_ok=True)
    code = _PROLOGUE.format(taggui_dir=str(TAGGUI_DIR))
    code += _CHECK.format(import_statement=import_statement, heavy=HEAVY_MODULES)
    code += extra_assert
    result = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True, text=True, timeout=300,
        env={**os.environ,
             # `QSettings.setPath` is a no-op in the installed PySide6, so
             # the QSettings INI is isolated the same way as the data and
             # cache dirs: Qt resolves it from `XDG_CONFIG_HOME` when each
             # QSettings object is constructed.
             'XDG_CONFIG_HOME': str(isolated / 'qsettings'),
             'XDG_DATA_HOME': str(isolated / 'xdg-data'),
             'XDG_CACHE_HOME': str(isolated / 'xdg-cache')})
    if result.returncode != 0:
        raise AssertionError(
            f'clean subprocess failed ({result.returncode}):\n'
            f'stderr:\n{result.stderr}\nstdout:\n{result.stdout}')
    return result.stdout


def test_models_list_imports_no_heavy_libraries(tmp_path):
    _run_clean('import auto_captioning.models_list as m',
               '\nassert isinstance(m.MODELS, list)\n'
               'assert m.MODELS and all(isinstance(i, str) for i in m.MODELS)\n',
               tmp_path)


def test_llama_settings_imports_no_heavy_libraries(tmp_path):
    # The settings form imports this at app startup for the llama rows.
    _run_clean('import auto_captioning.llama_settings', tmp_path=tmp_path)


def test_qwen4_model_imports_no_heavy_libraries(tmp_path):
    # The Qwen4 model class (the llama-server backend) must be
    # importable without any heavy ML library — and without
    # `huggingface_hub` either (the download path imports it lazily).
    _run_clean('import auto_captioning.models.qwen_4',
               '\nassert "huggingface_hub" not in sys.modules\n',
               tmp_path)


def test_gemma4_model_imports_no_heavy_libraries(tmp_path):
    # The Gemma 4 model class runs through the same server backend.
    _run_clean('import auto_captioning.models.gemma_4',
               '\nassert "huggingface_hub" not in sys.modules\n',
               tmp_path)


def test_qwen38_model_imports_no_heavy_libraries(tmp_path):
    # Same for the Qwen 3.8 class.
    _run_clean('import auto_captioning.models.qwen_3_8',
               '\nassert "huggingface_hub" not in sys.modules\n',
               tmp_path)


def test_main_window_imports_no_heavy_libraries(tmp_path):
    # The launch path: main_window -> auto_captioner -> models_list.
    _run_clean('import widgets.main_window', tmp_path=tmp_path)


def test_image_list_model_imports_no_heavy_libraries(tmp_path):
    _run_clean('import models.image_list_model', tmp_path=tmp_path)


def test_similarity_imports_no_lazy_heavy_libraries(tmp_path):
    # `numpy` is allowed at module level; `imagehash`/`scipy` must stay out
    # until a scan actually computes a hash.
    _run_clean('import models.similarity',
               '\nassert "imagehash" not in sys.modules\n'
               'assert "scipy" not in sys.modules\n'
               'assert "numpy" in sys.modules\n',
               tmp_path)
