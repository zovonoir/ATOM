# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Serve Qwen4 checkpoints that declare the ``qwen4_moe`` names.

Qwen4-35B-A3B ships its config as:

    model_type            qwen4_moe
    architectures         ["Qwen4MoeForConditionalGeneration"]
    text_config.model_type  qwen4_moe_text
    vision_config.model_type qwen4_moe_vision

ATOM already knows these are aliases of the ``qwen4_exp`` family
(``atom/config.py`` -> ``ARCH_ALIASES`` / ``MODEL_TYPE_ALIASES``), but that
mapping only applies inside ``atom.config.get_hf_config``.  SGLang resolves the
checkpoint itself first, in ``HfModelConfigParser.parse`` ->
``AutoConfig.from_pretrained``, before any ATOM code runs.  With the image's
pinned ``transformers==5.16.1`` that call raises:

    ValueError: The checkpoint you are trying to load has model type
    `qwen4_moe` but Transformers does not recognize this architecture.

Renaming the four fields in the checkpoint works around it, but asks every
customer to materialise a compat directory.  This patch applies the same rename
in-process instead, at both points where SGLang looks the names up:

1. ``ModelConfigParserBase`` subclasses run ``AutoConfig``; rewriting the config
   dict before the call makes the unknown ``model_type`` resolve.
2. ``ModelRegistry`` keys implementations on ``architectures[0]``; the plugin
   registers ``Qwen4ExpForConditionalGeneration``, so the architecture string
   has to line up as well (renaming only ``model_type`` still ends in
   ``... has no SGlang implementation``).

Only checkpoints that declare the ``qwen4_moe*`` names are touched.  Everything
else -- including genuine ``qwen4_exp`` checkpoints and any model whose
``transformers`` already knows the name -- passes through untouched.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("atom.plugin.sglang.qwen4_moe_alias")

ARCH_ALIASES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}

MODEL_TYPE_ALIASES = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
}

_SUB_CONFIG_KEYS = ("text_config", "vision_config")


def _rename_in_config_dict(config_dict: dict) -> bool:
    """Rewrite the alias names in a raw config dict, in place.

    Returns True when something matched, so callers can skip a second scan.
    """
    if not isinstance(config_dict, dict):
        return False

    touched = False
    for key in (config_dict, *(config_dict.get(k) for k in _SUB_CONFIG_KEYS)):
        if not isinstance(key, dict):
            continue
        model_type = key.get("model_type")
        if model_type in MODEL_TYPE_ALIASES:
            key["model_type"] = MODEL_TYPE_ALIASES[model_type]
            touched = True

    architectures = config_dict.get("architectures")
    if isinstance(architectures, list):
        renamed = [ARCH_ALIASES.get(a, a) for a in architectures]
        if renamed != architectures:
            config_dict["architectures"] = renamed
            touched = True

    return touched


def apply_qwen4_moe_aliases() -> None:
    """Install the config-dict and registry aliases. Idempotent."""
    from transformers import PretrainedConfig

    if getattr(PretrainedConfig, "_atom_qwen4_moe_alias", False):
        return

    original_get_config_dict = PretrainedConfig.get_config_dict.__func__

    def get_config_dict_with_aliases(cls, *args, **kwargs):
        config_dict, kwargs_out = original_get_config_dict(cls, *args, **kwargs)
        if _rename_in_config_dict(config_dict):
            logger.info(
                "Qwen4: applied qwen4_moe -> qwen4_exp aliases from the "
                "checkpoint config (%s -> %s)",
                "qwen4_moe",
                config_dict.get("model_type"),
            )
        return config_dict, kwargs_out

    PretrainedConfig.get_config_dict = classmethod(get_config_dict_with_aliases)
    PretrainedConfig._atom_qwen4_moe_alias = True

    # AutoConfig special-cases configs it can build from a dict without a
    # matching entry in CONFIG_MAPPING; route the aliased name at that point
    # too so a checkpoint whose class transformers does not ship still loads.
    try:
        from transformers.models.auto.configuration_auto import AutoConfig

        original_from_dict = AutoConfig.from_dict.__func__

        def from_dict_with_aliases(cls, config_dict, *args, **kwargs):
            _rename_in_config_dict(config_dict)
            return original_from_dict(cls, config_dict, *args, **kwargs)

        AutoConfig.from_dict = classmethod(from_dict_with_aliases)
    except Exception:  # noqa: BLE001 - other transformers layouts keep get_config_dict
        logger.debug("Qwen4: AutoConfig.from_dict hook skipped", exc_info=True)

    logger.info("Qwen4: qwen4_moe checkpoint aliases installed")
