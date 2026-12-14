"""
The auto-captioning model dispatch (`auto_captioning/models_list.py`):

- `get_model_class`: the substring dispatch order on the lowercased id
  (`llava-v1.6-34b` before `llava`, `joycaption` before `llava`, the
  `wd` + `tagger` pair, the llama ids, the unknown-id fallback)
- `get_setting_groups`: the same dispatch *without* importing any backend,
  and it must agree with the (stubbed) classes' `get_setting_groups()`
- neither entry point loads a heavy library
- `_import_llama_model`: the CUDA shared-library load failure is reworded
  into an actionable message; any other error is re-raised unchanged

Every real model module is replaced with a fake `sys.modules` entry before
any dispatch, so the real (heavy) modules are never imported. The fakes
declare the same `get_setting_groups()` constants the real classes return,
so the dispatch-vs-groups agreement is the meaningful part.
"""
import sys
import types

import pytest

from auto_captioning import models_list
from auto_captioning.settings_group import (LLAMA_GROUPS, PIXAI_TAGGER_GROUPS,
                                            QWEN38_GROUPS, QWEN4_GROUPS,
                                            TRANSFORMERS_GROUPS,
                                            WD_TAGGER_GROUPS)

HEAVY_MODULES = ('torch', 'transformers', 'onnxruntime', 'llama_cpp',
                 'bitsandbytes')

# module name -> (class names, the groups the family declares)
FAKE_BACKENDS = {
    'auto_captioning.models.florence_2':
        ('Florence2', 'Florence2Promptgen', TRANSFORMERS_GROUPS),
    'auto_captioning.models.joycaption': ('Joycaption',
                                          TRANSFORMERS_GROUPS),
    'auto_captioning.models.kosmos_2': ('Kosmos2', TRANSFORMERS_GROUPS),
    'auto_captioning.models.llava_next':
        ('LlavaNext34b', 'LlavaNextMistral', 'LlavaNextVicuna',
         TRANSFORMERS_GROUPS),
    'auto_captioning.models.llava_llama_3': ('LlavaLlama3',
                                             TRANSFORMERS_GROUPS),
    'auto_captioning.models.llava_1_point_5': ('Llava1Point5',
                                               TRANSFORMERS_GROUPS),
    'auto_captioning.models.moondream': ('Moondream1', 'Moondream2',
                                         TRANSFORMERS_GROUPS),
    'auto_captioning.models.phi_3_vision': ('Phi3Vision',
                                            TRANSFORMERS_GROUPS),
    'auto_captioning.models.pixai_tagger': ('PixAiTagger',
                                            PIXAI_TAGGER_GROUPS),
    'auto_captioning.models.wd_tagger': ('WdTagger', WD_TAGGER_GROUPS),
    'auto_captioning.models.gemma_4': ('Gemma4', LLAMA_GROUPS),
    # The Qwen 3.8 shows the extra reasoning-effort row.
    'auto_captioning.models.qwen_3_8': ('Qwen38', QWEN38_GROUPS),
    # Qwen4 shows the same rows (its own effort values); it runs through
    # the llama-server backend, which never imports `llama_cpp`.
    'auto_captioning.models.qwen_4': ('Qwen4', QWEN4_GROUPS),
    'auto_captioning.transformers_captioning_model':
        ('TransformersCaptioningModel', TRANSFORMERS_GROUPS),
}


def _fake_class(name: str, groups: set) -> type:
    def get_setting_groups(cls):
        return groups

    return type(name, (), {'get_setting_groups': classmethod(get_setting_groups)})


@pytest.fixture
def fake_backends(monkeypatch):
    """Install a fake module for every backend module the dispatch can
    import. Yields `{class name: fake class}`."""
    classes = {}
    for module_name, entries in FAKE_BACKENDS.items():
        class_names, groups = entries[:-1], entries[-1]
        module = types.ModuleType(module_name)
        for class_name in class_names:
            fake = _fake_class(class_name, groups)
            setattr(module, class_name, fake)
            classes[class_name] = fake
        monkeypatch.setitem(sys.modules, module_name, module)
    return classes


def test_every_modeled_id_dispatches_and_agrees_with_the_groups(
        fake_backends):
    """For every id in the combo box: the dispatch and the group lookup
    agree, and no backend module was really imported."""
    for model_id in models_list.MODELS:
        klass = models_list.get_model_class(model_id)
        assert models_list.get_setting_groups(model_id) == \
            klass.get_setting_groups(), model_id
    # The real modules never ran: none of the heavy backends loaded.
    for heavy in HEAVY_MODULES:
        assert heavy not in sys.modules


# --- get_model_class dispatch order ----------------------------------------------


class TestGetModelClassDispatch:

    def test_florence_family(self, fake_backends):
        assert (models_list.get_model_class('microsoft/Florence-2-large-ft')
                is fake_backends['Florence2'])
        assert (models_list.get_model_class('microsoft/Florence-2-large')
                is fake_backends['Florence2'])
        assert (models_list.get_model_class(
            'microsoft/Florence-2-large-promptgen-ft')
            is fake_backends['Florence2Promptgen'])

    def test_joycaption_wins_over_llava(self, fake_backends):
        # The id contains both 'joycaption' and 'llava'; joycaption is
        # checked first.
        assert (models_list.get_model_class(
            'fancyfeast/llama-joycaption-beta-one-hf-llava')
            is fake_backends['Joycaption'])

    def test_kosmos(self, fake_backends):
        assert (models_list.get_model_class('microsoft/kosmos-2-patch14-224')
                is fake_backends['Kosmos2'])

    def test_llava_v1_6_variants_win_over_generic_llava(self, fake_backends):
        assert (models_list.get_model_class('llava-v1.6-34b-instruct')
                is fake_backends['LlavaNext34b'])
        assert (models_list.get_model_class('llava-v1.6-mistral-7b-hf')
                is fake_backends['LlavaNextMistral'])
        assert (models_list.get_model_class('llava-v1.6-vicuna-13b-hf')
                is fake_backends['LlavaNextVicuna'])

    def test_llava_llama_3_wins_over_generic_llava(self, fake_backends):
        assert (models_list.get_model_class(
            'xtuner/llava-llama-3-8b-v1_1-transformers')
            is fake_backends['LlavaLlama3'])

    def test_generic_llava(self, fake_backends):
        assert (models_list.get_model_class('llava-hf/llava-1.5-7b-hf')
                is fake_backends['Llava1Point5'])

    def test_moondream_versions(self, fake_backends):
        assert (models_list.get_model_class('vikhyatk/moondream2')
                is fake_backends['Moondream2'])
        assert (models_list.get_model_class('vikhyatk/moondream1')
                is fake_backends['Moondream1'])

    def test_phi_3_vision(self, fake_backends):
        assert (models_list.get_model_class(
            'microsoft/Phi-3-vision-12B-instruct')
            is fake_backends['Phi3Vision'])

    def test_pixai_tagger(self, fake_backends):
        assert (models_list.get_model_class('pixai-labs/pixai-tagger-v1.0')
                is fake_backends['PixAiTagger'])

    def test_wd_tagger_requires_both_keywords(self, fake_backends):
        assert (models_list.get_model_class(
            'SmilingWolf/wd-vit-large-tagger-v3')
            is fake_backends['WdTagger'])
        # 'wd' without 'tagger' is not the WD Tagger.
        assert (models_list.get_model_class('owner/wd-eva')
                is fake_backends['TransformersCaptioningModel'])

    def test_llama_ids(self, fake_backends):
        assert (models_list.get_model_class(
            'llmfan46/gemma-4-31B-it-uncensored-heretic')
            is fake_backends['Gemma4'])
        assert (models_list.get_model_class(
            'HauhauCS/Qwen3.8-27B-Uncensored')
            is fake_backends['Qwen38'])
        assert (models_list.get_model_class(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO')
            is fake_backends['Qwen4'])

    def test_the_qwen_ids_do_not_overlap(self, fake_backends):
        # 'qwen3.8' and 'qwen4' are disjoint substrings, so the dispatch
        # order between them does not matter; neither id matches the other.
        assert (models_list.get_model_class(
            'HauhauCS/Qwen3.8-27B-Uncensored')
            is fake_backends['Qwen38'])
        assert (models_list.get_model_class(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO')
            is fake_backends['Qwen4'])

    def test_unknown_ids_fall_back_to_the_generic_backend(
            self, fake_backends):
        assert (models_list.get_model_class('owner/some-random-model')
                is fake_backends['TransformersCaptioningModel'])

    def test_matching_is_case_insensitive(self, fake_backends):
        assert (models_list.get_model_class(
            'SMILINGWOLF/WD-VIT-LARGE-TAGGER-V3')
            is fake_backends['WdTagger'])
        assert (models_list.get_model_class('PixAI-Labs/PIXAI-tagger')
                is fake_backends['PixAiTagger'])
        assert (models_list.get_model_class(
            'ISTA-DASLAB/QWEN4-35B-A3B-GSQ-RCO')
            is fake_backends['Qwen4'])


# --- get_setting_groups -------------------------------------------------------------


class TestGetSettingGroups:

    def test_families(self):
        assert (models_list.get_setting_groups(
            'microsoft/Florence-2-large') == TRANSFORMERS_GROUPS)
        assert (models_list.get_setting_groups(
            'fancyfeast/llama-joycaption-beta-one-hf-llava')
            == TRANSFORMERS_GROUPS)
        assert (models_list.get_setting_groups('llava-hf/llava-1.5-7b-hf')
                == TRANSFORMERS_GROUPS)
        assert (models_list.get_setting_groups(
            'pixai-labs/pixai-tagger-v1.0') == PIXAI_TAGGER_GROUPS)
        assert (models_list.get_setting_groups(
            'SmilingWolf/wd-vit-large-tagger-v3') == WD_TAGGER_GROUPS)
        assert (models_list.get_setting_groups(
            'llmfan46/gemma-4-31B-it-uncensored-heretic') == LLAMA_GROUPS)
        assert (models_list.get_setting_groups(
            'HauhauCS/Qwen3.8-27B-Uncensored') == QWEN38_GROUPS)
        assert (models_list.get_setting_groups(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == QWEN4_GROUPS)
        assert (models_list.get_setting_groups('owner/unknown')
                == TRANSFORMERS_GROUPS)

    def test_no_backend_is_imported(self):
        for model_id in models_list.MODELS:
            models_list.get_setting_groups(model_id)
        for heavy in HEAVY_MODULES:
            assert heavy not in sys.modules

    def test_groups_are_the_family_constants(self):
        from auto_captioning.settings_group import SHARED_GROUPS, \
            SettingGroup
        for groups in (TRANSFORMERS_GROUPS, PIXAI_TAGGER_GROUPS,
                       WD_TAGGER_GROUPS, LLAMA_GROUPS, QWEN38_GROUPS,
                       QWEN4_GROUPS):
            assert groups
        # Regression (n1): the group values are the user-visible labels
        # (`_register` renders `group.value` as the row label) — this one
        # shipped with a typo ("csptions").
        assert (SettingGroup.REMOVE_TAG_SEPARATORS.value
                == 'Remove tag separators in captions')
        # The shared rows are in the families that show them.
        assert SHARED_GROUPS < TRANSFORMERS_GROUPS
        assert SHARED_GROUPS < LLAMA_GROUPS
        # Distinguishing rows.
        assert SettingGroup.CAPTION_START in TRANSFORMERS_GROUPS
        for groups in (LLAMA_GROUPS, WD_TAGGER_GROUPS, PIXAI_TAGGER_GROUPS):
            assert SettingGroup.CAPTION_START not in groups
        assert SettingGroup.TAGGER in WD_TAGGER_GROUPS
        assert SettingGroup.TAGGER in PIXAI_TAGGER_GROUPS
        assert SettingGroup.SEED in LLAMA_GROUPS
        assert SettingGroup.SEED not in TRANSFORMERS_GROUPS
        # The llama.cpp load rows: shown for all three llama models.
        for group in (SettingGroup.N_CTX, SettingGroup.GPU_LAYERS,
                      SettingGroup.KV_CACHE_TYPE):
            assert group in LLAMA_GROUPS
            assert group in QWEN38_GROUPS
            assert group in QWEN4_GROUPS
            assert group not in TRANSFORMERS_GROUPS
            assert group not in WD_TAGGER_GROUPS
            assert group not in PIXAI_TAGGER_GROUPS
        # The thinking checkbox: the Qwen 3.8 shows it; Qwen4 does not
        # (its effort list includes `off`, so the effort row alone is the
        # thinking control).
        assert SettingGroup.ENABLE_THINKING in LLAMA_GROUPS
        assert SettingGroup.ENABLE_THINKING in QWEN38_GROUPS
        assert SettingGroup.ENABLE_THINKING not in QWEN4_GROUPS
        assert SettingGroup.ENABLE_THINKING not in TRANSFORMERS_GROUPS
        assert SettingGroup.ENABLE_THINKING not in WD_TAGGER_GROUPS
        assert SettingGroup.ENABLE_THINKING not in PIXAI_TAGGER_GROUPS
        # The reasoning-effort row: the Qwen models only.
        assert SettingGroup.REASONING_EFFORT in QWEN38_GROUPS
        assert SettingGroup.REASONING_EFFORT in QWEN4_GROUPS
        assert SettingGroup.REASONING_EFFORT not in LLAMA_GROUPS
        # The n-gram table choice: Qwen4 only.
        assert SettingGroup.NGRAM_TABLE in QWEN4_GROUPS
        assert SettingGroup.NGRAM_TABLE not in LLAMA_GROUPS
        assert SettingGroup.NGRAM_TABLE not in QWEN38_GROUPS
        assert SettingGroup.NGRAM_TABLE not in TRANSFORMERS_GROUPS
        assert SettingGroup.NGRAM_TABLE not in WD_TAGGER_GROUPS
        assert SettingGroup.NGRAM_TABLE not in PIXAI_TAGGER_GROUPS
        # The llama rows are advanced (hidden behind the toggle); the
        # thinking checkbox and the effort/n-gram rows are basic rows.
        for group in (SettingGroup.N_CTX, SettingGroup.GPU_LAYERS,
                      SettingGroup.KV_CACHE_TYPE):
            assert group.is_advanced
        assert not SettingGroup.ENABLE_THINKING.is_advanced
        assert not SettingGroup.REASONING_EFFORT.is_advanced
        assert not SettingGroup.NGRAM_TABLE.is_advanced


# --- _import_llama_model -------------------------------------------------------------


class TestLlamaImportReword:

    def _fake_import_module(self, error: Exception):
        import importlib

        real_import_module = importlib.import_module

        def fake_import_module(module_name, *args, **kwargs):
            if module_name == 'auto_captioning.models.gemma_4':
                raise error
            return real_import_module(module_name, *args, **kwargs)

        return fake_import_module

    def test_cuda_runtime_error_is_reworded(self, monkeypatch):
        import importlib

        monkeypatch.setattr(
            importlib, 'import_module', self._fake_import_module(
                RuntimeError('libcudart.so.13: cannot open shared object '
                             'file: No such file or directory')))
        with pytest.raises(RuntimeError,
                           match='Could not load the llama.cpp '
                                 'captioning backend'):
            models_list._import_llama_model('auto_captioning.models.gemma_4',
                                            'Gemma4')

    def test_oserror_variant_is_reworded_too(self, monkeypatch):
        import importlib

        monkeypatch.setattr(
            importlib, 'import_module', self._fake_import_module(
                OSError('libcublas.so.13: cannot open shared object file')))
        with pytest.raises(RuntimeError,
                           match='Could not load the llama.cpp '
                                 'captioning backend'):
            models_list._import_llama_model('auto_captioning.models.gemma_4',
                                            'Gemma4')

    def test_unrelated_runtime_error_is_reworded_when_it_mentions_libs(
            self, monkeypatch):
        # The rewording triggers on the message content, not the type.
        import importlib

        monkeypatch.setattr(
            importlib, 'import_module', self._fake_import_module(
                RuntimeError('failed to load shared library "libllama.so"')))
        with pytest.raises(RuntimeError,
                           match='Could not load the llama.cpp '
                                 'captioning backend'):
            models_list._import_llama_model('auto_captioning.models.gemma_4',
                                            'Gemma4')

    def test_other_errors_are_reraised_unchanged(self, monkeypatch):
        import importlib

        error = ValueError('some unrelated failure')
        monkeypatch.setattr(importlib, 'import_module',
                            self._fake_import_module(error))
        with pytest.raises(ValueError, match='some unrelated failure'):
            models_list._import_llama_model('auto_captioning.models.gemma_4',
                                            'Gemma4')
