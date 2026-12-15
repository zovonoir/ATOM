"""Plugin model package: registers the Qwen4 alias patch, then the processors.

Imported when ``SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models`` is
set. That happens before SGLang parses the checkpoint config, which is exactly
where the ``qwen4_moe`` aliases have to be in place.
"""

from atom.plugin.sglang.models.qwen4_moe_alias import apply_qwen4_moe_aliases
from atom.plugin.sglang.models.minimax_m3_processor import (
    register_minimax_m3_text_only_processor,
)

apply_qwen4_moe_aliases()
register_minimax_m3_text_only_processor()
