# SPDX-License-Identifier: Apache-2.0
"""Transformers compatibility shims used before mlx-lm import."""


def test_autotokenizer_legacy_string_register_does_not_crash():
    import vmlx_engine  # noqa: F401 - installs import-time compatibility shims
    from transformers.models.auto import tokenization_auto as tokenization_auto

    class VmlxCompatTokenizer:
        pass

    tokenization_auto.AutoTokenizer.register(
        "VmlxCompatTokenizer",
        fast_tokenizer_class=VmlxCompatTokenizer,
    )

    registered = getattr(tokenization_auto, "REGISTERED_TOKENIZER_CLASSES", {})
    assert registered.get("VmlxCompatTokenizer") is VmlxCompatTokenizer
