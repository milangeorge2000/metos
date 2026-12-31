__version__ = "0.2.0"

import os as _os

# MLX ends a batch of GPU work early when an operation touches a large array, and then makes
# Python wait for the backlog. All experts live in a few very large arrays, so that happened at
# every layer, and loading from the SSD started late. Must be set before MLX is imported.
_os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "500")
_os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
