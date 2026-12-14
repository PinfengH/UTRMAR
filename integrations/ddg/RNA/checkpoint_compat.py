from __future__ import annotations

import sys
import types

import transformers


def install_transformers_tokenizer_pickle_compat() -> None:
    """Provide compatibility shims for checkpoints serialized with older HF internals."""

    module_name = "transformers.tokenization_python"
    if module_name in sys.modules:
        return

    shim = types.ModuleType(module_name)
    tokenization_utils = transformers.tokenization_utils
    tokenization_utils_base = transformers.tokenization_utils_base

    for name in ("PreTrainedTokenizer", "Trie", "AddedToken"):
        if hasattr(tokenization_utils, name):
            setattr(shim, name, getattr(tokenization_utils, name))

    for name in ("BatchEncoding", "PreTrainedTokenizerBase"):
        if hasattr(tokenization_utils_base, name):
            setattr(shim, name, getattr(tokenization_utils_base, name))

    sys.modules[module_name] = shim
