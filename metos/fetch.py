"""Child process that downloads one model revision. See library.Pull."""
import sys

from huggingface_hub import snapshot_download

from .library import FILES

if __name__ == "__main__":
    repo, revision, folder = sys.argv[1:]
    snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=FILES, max_workers=4)
