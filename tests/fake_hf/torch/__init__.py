"""Numpy-backed stand-in for the part of the torch API that colab/gsx_gpu.py uses.

Tests only: it lets the real Engine class run without a GPU. It has no autograd and
no real device; it checks Python-level correctness of the engine, not model numerics.
"""
import contextlib

import numpy as np

__version__ = "0.0-fake"
float16, float32, long = "float16", "float32", "int64"


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    device = "cpu"

    @property
    def shape(self):
        return self.a.shape

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = tuple(i.a if isinstance(i, Tensor) else i for i in idx)
        r = self.a[idx]
        return Tensor(r) if isinstance(r, np.ndarray) else r

    def __len__(self):
        return len(self.a)

    def __bool__(self):
        return bool(self.a)

    def __sub__(self, other):
        return Tensor(self.a - (other.a if isinstance(other, Tensor) else other))

    def float(self):
        return Tensor(self.a.astype(np.float32))

    def cpu(self):
        return self

    def tolist(self):
        return self.a.tolist()

    def argmax(self, dim=-1, keepdim=False):
        r = np.argmax(self.a, axis=dim)
        return Tensor(np.expand_dims(r, dim) if keepdim else r)

    def gather(self, dim, index):
        return Tensor(np.take_along_axis(self.a, index.a, axis=dim))

    def index_select(self, dim, index):
        return Tensor(np.take(self.a, index.a, axis=dim))

    def exp(self):
        return Tensor(np.exp(self.a))

    def sum(self, dim=None):
        return Tensor(self.a.sum(axis=dim))

    def squeeze(self, dim):
        return Tensor(np.squeeze(self.a, axis=dim))

    def all(self):
        return Tensor(np.all(self.a))


def tensor(data, device=None, dtype=None):
    return Tensor(np.array(data, dtype=np.int64 if dtype in (None, long) else np.float32))


def stack(ts, dim=0):
    return Tensor(np.stack([t.a for t in ts], axis=dim))


def log_softmax(x, dim=-1):
    a = x.a - x.a.max(axis=dim, keepdims=True)
    return Tensor(a - np.log(np.exp(a).sum(axis=dim, keepdims=True)))


def isfinite(x):
    return Tensor(np.isfinite(x.a))


@contextlib.contextmanager
def no_grad():
    yield


class _Cuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def empty_cache():
        pass

    @staticmethod
    def reset_peak_memory_stats():
        pass

    @staticmethod
    def max_memory_allocated():
        return 2 ** 30

    # used by the notebook's GPU check cell
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def get_device_name(i=0):
        return "Fake T4"

    @staticmethod
    def get_device_properties(i=0):
        return type("Props", (), {"total_memory": 15 * 2 ** 30})()


cuda = _Cuda()
version = type("Version", (), {"cuda": "fake"})()
