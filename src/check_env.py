"""Stage 0 sanity check: confirm the environment and that PyTorch can use the GPU.

Run with:  uv run python -m src.check_env
"""

import sys

import timm
import torch
import torchvision

from src.config import CLASS_NAMES, DATA_DIR, get_device, set_seed


def main() -> None:
    print(f"Python      {sys.version.split()[0]}  ({sys.base_prefix})")
    print(f"torch       {torch.__version__}")
    print(f"torchvision {torchvision.__version__}")
    print(f"timm        {timm.__version__}")
    print(f"MPS built:     {torch.backends.mps.is_built()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")

    device = get_device()
    print(f"Selected device: {device}")

    # Small matrix multiply on the selected device, checked against CPU.
    # Results are compared with a tolerance, not exact equality, because GPU
    # and CPU kernels sum in different orders and float32 rounding differs.
    set_seed()
    a = torch.randn(512, 512)
    b = torch.randn(512, 512)
    cpu_result = a @ b
    dev_result = (a.to(device) @ b.to(device)).cpu()
    max_diff = (cpu_result - dev_result).abs().max().item()
    ok = torch.allclose(cpu_result, dev_result, rtol=1e-4, atol=1e-3)
    print(f"Matmul on {device}: max |diff| vs CPU = {max_diff:.2e}  ->  {'OK' if ok else 'MISMATCH'}")

    # Confirm the data folders are where config.py expects them.
    for split in ["train", "validation", "test"]:
        split_dir = DATA_DIR / split
        found = sorted(p.name for p in split_dir.iterdir() if p.is_dir()) if split_dir.exists() else []
        status = "OK" if found == CLASS_NAMES else f"UNEXPECTED: {found}"
        print(f"data/{split:<11} class folders: {status}")


if __name__ == "__main__":
    main()
