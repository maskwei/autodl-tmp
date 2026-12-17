"""Atomic CPU-only snapshots. A finished layer supersedes its partial snapshot."""
import time
import torch


class Journal:
    def __init__(self, root, token, resume=True):
        self.root, self.token = root, token
        self.io = self.restore = 0.0
        self.resumed = 0
        if root is not None:
            if not resume and root.exists() and any(root.iterdir()):
                raise FileExistsError(root)
            root.mkdir(parents=True, exist_ok=True)

    def load(self, key):
        if self.root is None:
            return None
        path = self.root / f"{key}.pt"
        if not path.exists():
            return None
        t = time.perf_counter()
        doc = torch.load(path, map_location="cpu", weights_only=True)
        if doc["token"] != self.token or doc["key"] != key:
            raise ValueError(f"Checkpoint mismatch {path}")
        self.restore += time.perf_counter() - t
        self.resumed += 1
        return doc["data"]

    def put(self, key, data):
        if self.root is None:
            return
        t = time.perf_counter()
        path = self.root / f"{key}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(key=key, token=self.token, data=data), tmp)
        tmp.replace(path)
        self.io += time.perf_counter() - t
