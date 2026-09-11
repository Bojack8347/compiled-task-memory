"""SHA-bound, explicitly allowlisted conversion of our local legacy artifacts.

Never use this as a general pickle loader. The caller must provide a digest
from the pinned completed experiment. Torch storage is decoded only with its
restricted weights-only loader, on CPU. Unknown globals fail closed.
"""
from __future__ import annotations

import collections
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas._libs.arrays import __pyx_unpickle_NDArrayBacked
from pandas._libs.internals import _unpickle_block
from pandas.core.indexes.base import _new_Index
from pandas.core.internals.managers import BlockManager
from sklearn.decomposition import PCA


class BundleRecord:
    """Inert state container for the original DatasetBundle dataclass."""
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked_bytes(path, expected_sha256):
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError('A full pinned SHA256 digest is required')
    content = Path(path).read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'SHA256 mismatch before decoding: {path}')
    return content


def _cpu_storage_from_bytes(content):
    if not isinstance(content, bytes):
        raise pickle.UnpicklingError('Expected an inline torch storage byte stream')
    return torch.load(io.BytesIO(content), weights_only=True, map_location='cpu')


def allowed_globals():
    # These local source files are checked by prepare_fixtures before calling
    # this function. Imports never depend on names provided by a pickle.
    from frame_preprocessing import FramePreprocessor
    from deployment_memory_revision import CalibrationEncoder, LeafMemory
    result = {
        ('builtins', 'slice'): slice,
        ('collections', 'OrderedDict'): collections.OrderedDict,
        ('numpy', 'ndarray'): np.ndarray,
        ('numpy', 'dtype'): np.dtype,
        ('pandas.core.frame', 'DataFrame'): pd.DataFrame,
        ('pandas.core.internals.managers', 'BlockManager'): BlockManager,
        ('pandas._libs.internals', '_unpickle_block'): _unpickle_block,
        ('pandas._libs.arrays', '__pyx_unpickle_NDArrayBacked'): __pyx_unpickle_NDArrayBacked,
        ('pandas.core.indexes.base', '_new_Index'): _new_Index,
        ('pandas.core.indexes.base', 'Index'): pd.Index,
        ('pandas.core.indexes.range', 'RangeIndex'): pd.RangeIndex,
        ('pandas.core.arrays.categorical', 'Categorical'): pd.Categorical,
        ('pandas.core.dtypes.dtypes', 'CategoricalDtype'): pd.CategoricalDtype,
        ('sklearn.decomposition._pca', 'PCA'): PCA,
        ('benchmark_context_sweep', 'DatasetBundle'): BundleRecord,
        ('frame_preprocessing', 'FramePreprocessor'): FramePreprocessor,
        ('deployment_memory_revision', 'CalibrationEncoder'): CalibrationEncoder,
        ('deployment_memory_revision', 'LeafMemory'): LeafMemory,
        ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
        ('torch.storage', '_load_from_bytes'): _cpu_storage_from_bytes,
    }
    for prefix in ('numpy.core', 'numpy._core'):
        result[(prefix+'.multiarray', '_reconstruct')] = np._core.multiarray._reconstruct
        result[(prefix+'.multiarray', 'scalar')] = np._core.multiarray.scalar
        result[(prefix+'.numeric', '_frombuffer')] = np._core.numeric._frombuffer
    return result


class StrictLegacyUnpickler(pickle.Unpickler):
    def __init__(self, stream, globals_map):
        super().__init__(stream)
        self.globals_map = globals_map

    def find_class(self, module, name):
        key = (module, name)
        if key not in self.globals_map:
            raise pickle.UnpicklingError(f'Blocked non-allowlisted global {module}.{name}')
        return self.globals_map[key]

    def persistent_load(self, pid):
        raise pickle.UnpicklingError('External persistent objects are not allowed')


def load_local_legacy(path, expected_sha256, globals_map):
    content = checked_bytes(path, expected_sha256)
    return StrictLegacyUnpickler(io.BytesIO(content), globals_map).load()
