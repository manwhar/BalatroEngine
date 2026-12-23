"""CLI entrypoint for `python -m training.reinforcement`."""

import os

# Cut caching-allocator fragmentation from variable-length torch.compile buckets (-4.6 GB peak reserved on RTX 5090).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .train import main

if __name__ == "__main__":
    main()
