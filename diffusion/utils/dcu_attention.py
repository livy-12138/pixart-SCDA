"""Attention-backend compatibility for Hygon DCU (DTK) environments.

The DCU build of PyTorch routes ``F.scaled_dot_product_attention`` through an
optional flash-attention extension.  When ``flash_attn_2_cuda*.so`` is not
installed the operator raises ``No matching libraries found ...`` instead of
falling back to the math kernel.  Disabling the flash SDPA backend lets the
dispatcher use the math kernel, which works on DCU.

On CUDA / CPU builds this function is a no-op.
"""

import os

import torch


def configure_attention_backend():
    try:
        if not torch.cuda.is_available() or torch.version.hip is None:
            return
        lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        has_flash_lib = any(
            name.startswith("flash_attn_2_cuda") for name in os.listdir(lib_dir)
        )
        if not has_flash_lib and hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
    except Exception:
        # Attention backend configuration must never break model imports.
        pass
