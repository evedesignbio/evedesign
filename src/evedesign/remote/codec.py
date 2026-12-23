"""
Version-neutral wire codec.

The two sides run in environments that differ on purpose, so numpy, pandas and
torch versions differ too and pickle is not an option. Everything crosses as
msgpack, with extension types for the few library objects that need them:

    System, SystemInstance,  via the library's own serialize()/deserialize(). Embeddings
    LabeledInstanceDataset   arrive as float32, as EntityInstance stores them. Structures go as
                             CIF text: coordinates and B-factors are exact with biotite 2.x (it
                             writes float32 in full), but annotations without a CIF column are dropped,
                             occupancy/charge/atom_id are added, a single structure comes back as
                             a list, and multi-chain structures are refused
    pandas.DataFrame/Series  index (a RangeIndex as such), column labels, attrs, and one column
                             at a time, each rebuilt with its dtype: numpy numeric/bool as
                             arrays, object columns as objects, pandas string dtypes as
                             strings. Other dtypes (categorical, Int64, datetime, ...) are
                             refused rather than converted
    numpy.ndarray            dtype (.npy descriptor, so structured dtypes too) + shape + raw
                             bytes; object arrays element by element
    numpy scalars            dtype + raw bytes, so they stay numpy scalars of that dtype
    set, frozenset           as such
    Mutation                 its fields, rebuilt as a Mutation (models read .pos, .to, ...)
    tuple                    so tuples stay tuples; other NamedTuples come back as plain tuples

Anything else that msgpack cannot encode raises CodecError naming the type,
rather than being pickled quietly.
"""

import sys
from typing import Any

import msgpack
import numpy as np
from numpy.lib.format import descr_to_dtype, dtype_to_descr

_SYSTEM, _INSTANCE, _FRAME, _SERIES, _ARRAY, _TUPLE, _DATASET, _MUTATION = 1, 2, 3, 4, 5, 6, 7, 8
_SCALAR, _OBJECT_ARRAY, _SET = 9, 10, 11


class CodecError(TypeError):
    pass


def _object_array(items: list) -> np.ndarray:
    array = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):  # one by one: nested sequences must not become dimensions
        array[i] = item
    return array


def _column_to_obj(values) -> Any:
    """One column or index level: its numpy array (numeric, bool or object), or for a pandas
    string dtype, the dtype's name and the strings."""
    import pandas as pd

    dtype = values.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "biufO":
        return np.asarray(values)
    if isinstance(dtype, pd.StringDtype):  # "string", or pandas 3's default "str"
        return [str(dtype), [None if pd.isna(v) else v for v in values]]
    raise CodecError(
        f"cannot send a pandas column of dtype {dtype}; convert it to a numpy numeric/bool dtype, "
        f"strings or objects (categorical and nullable dtypes such as Int64 would not arrive unchanged)"
    )


def _column_from_obj(obj):
    import pandas as pd

    if isinstance(obj, np.ndarray):
        return obj
    name, values = obj
    dtype = pd.api.types.pandas_dtype(name)
    if isinstance(dtype, np.dtype):
        # pandas 3's "str" on pandas 2, which reads it as a numpy string: its strings are objects
        return _object_array(values)
    return pd.array(values, dtype=dtype)


def _index_to_obj(index) -> list:
    import pandas as pd

    if type(index) is pd.RangeIndex:
        return ["range", index.name, index.start, index.stop, index.step]
    return ["levels", list(index.names), isinstance(index, pd.MultiIndex),
            [_column_to_obj(index.get_level_values(i)) for i in range(index.nlevels)]]


def _index_from_obj(obj):
    import pandas as pd

    if obj[0] == "range":
        _, name, start, stop, step = obj
        return pd.RangeIndex(start, stop, step, name=name)
    _, names, multi, levels = obj
    # dtypes stated throughout: pandas 3 would otherwise infer "str" from object arrays of strings
    levels = [pd.Index(array, dtype=array.dtype) for array in map(_column_from_obj, levels)]
    if multi:
        return pd.MultiIndex.from_arrays(levels, names=names)
    return levels[0].rename(names[0])


def _frame_to_bytes(frame) -> bytes:
    columns = [_column_to_obj(frame.iloc[:, i]) for i in range(frame.shape[1])]
    return dumps([_index_to_obj(frame.index), _index_to_obj(frame.columns), columns, dict(frame.attrs)])


def _frame_from_bytes(data: bytes):
    import pandas as pd

    index, columns, values, attrs = loads(data)
    # dtypes stated, as for indexes; the index is set afterwards, so duplicate labels need no alignment
    frame = pd.DataFrame({i: pd.Series(c, dtype=c.dtype, copy=False) for i, c in enumerate(map(_column_from_obj, values))})
    frame.index = _index_from_obj(index)
    frame.columns = _index_from_obj(columns)
    frame.attrs = attrs
    return frame


def _series_to_bytes(series) -> bytes:
    return dumps([_index_to_obj(series.index), series.name, _column_to_obj(series), dict(series.attrs)])


def _series_from_bytes(data: bytes):
    import pandas as pd

    index, name, values, attrs = loads(data)
    column = _column_from_obj(values)
    series = pd.Series(column, index=_index_from_obj(index), name=name, dtype=column.dtype, copy=False)
    series.attrs = attrs
    return series


def _default(obj: Any) -> Any:
    from evedesign.system import Mutation, System, SystemInstance

    # looked up, not imported: an object can only be a dataset if the module is already loaded
    dataset = sys.modules.get("evedesign.dataset")
    if dataset is not None and isinstance(obj, dataset.LabeledInstanceDataset):
        return msgpack.ExtType(_DATASET, dumps(obj.serialize()))
    if isinstance(obj, System):
        return msgpack.ExtType(_SYSTEM, dumps(obj.serialize()))
    if isinstance(obj, SystemInstance):
        return msgpack.ExtType(_INSTANCE, dumps(obj.serialize()))
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.hasobject and obj.dtype != object:
        # its bytes would be pointers into this process
        raise CodecError(f"cannot send a structured array with object fields ({obj.dtype}); "
                         f"send the fields as separate arrays")
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return msgpack.ExtType(_OBJECT_ARRAY, dumps([list(obj.shape), list(obj.ravel())]))
        # the .npy descriptor keeps structured dtypes (field names, nesting), not only the itemsize
        return msgpack.ExtType(_ARRAY, dumps([dtype_to_descr(obj.dtype), list(obj.shape), obj.tobytes()]))
    if isinstance(obj, np.generic):
        # a numpy scalar stays one, with its dtype (a float32 score is not a float64)
        return msgpack.ExtType(_SCALAR, dumps([dtype_to_descr(obj.dtype), np.asarray(obj).tobytes()]))
    # before tuple: a Mutation is one, and models read its fields by name
    if isinstance(obj, Mutation):
        return msgpack.ExtType(_MUTATION, dumps(list(obj)))
    if isinstance(obj, tuple):
        return msgpack.ExtType(_TUPLE, dumps(list(obj)))
    if isinstance(obj, (set, frozenset)):
        return msgpack.ExtType(_SET, dumps([isinstance(obj, frozenset), list(obj)]))
    # subclasses of builtins (str enums, OrderedDict, ...) under strict_types
    for base in (bool, int, float, str, bytes, dict, list):
        if isinstance(obj, base):
            return base(obj)

    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        return msgpack.ExtType(_FRAME, _frame_to_bytes(obj))
    if isinstance(obj, pd.Series):
        return msgpack.ExtType(_SERIES, _series_to_bytes(obj))

    from .proxy import RemoteModel

    if isinstance(obj, RemoteModel):
        raise CodecError(
            f"cannot pass the remote model {obj!r} into another session: its state lives in its "
            f"own worker. Construct the parent locally with it (e.g. GibbsSampler(scorers=[...])), "
            f"or co-locate parent and children with open_built(target, spec_with_nested_specs, system)."
        )
    raise CodecError(
        f"cannot send a {type(obj).__module__}.{type(obj).__qualname__} across the "
        f"process boundary; only msgpack types, System, SystemInstance, LabeledInstanceDataset, numpy arrays "
        f"and pandas objects are supported"
    )


def _ext_hook(code: int, data: bytes) -> Any:
    if code == _SYSTEM:
        from evedesign.system import System

        return System.deserialize(loads(data))
    if code == _INSTANCE:
        from evedesign.system import SystemInstance

        return SystemInstance.deserialize(loads(data))
    if code == _DATASET:
        from evedesign.dataset import LabeledInstanceDataset

        return LabeledInstanceDataset.deserialize(loads(data))
    if code == _ARRAY:
        descr, shape, raw = loads(data)
        return np.frombuffer(raw, dtype=descr_to_dtype(descr)).reshape(shape).copy()
    if code == _SCALAR:
        descr, raw = loads(data)
        dtype = descr_to_dtype(descr)
        if dtype.itemsize == 0:  # np.str_(""), np.bytes_(b""): no buffer to read
            return dtype.type()
        return np.frombuffer(raw, dtype=dtype).reshape(())[()].copy()
    if code == _OBJECT_ARRAY:
        shape, items = loads(data)
        return _object_array(items).reshape(shape)
    if code == _SET:
        frozen, items = loads(data)
        return frozenset(items) if frozen else set(items)
    if code == _MUTATION:
        from evedesign.system import Mutation

        return Mutation(*loads(data))
    if code == _TUPLE:
        return tuple(loads(data))
    if code == _FRAME:
        return _frame_from_bytes(data)
    if code == _SERIES:
        return _series_from_bytes(data)
    raise CodecError(f"unknown extension type {code}")


def dumps(obj: Any) -> bytes:
    # tuples go through _default (strict_types) so they survive as tuples
    try:
        return msgpack.packb(obj, default=_default, strict_types=True, use_bin_type=True)
    except OverflowError as exc:
        raise CodecError(f"cannot send an integer outside the 64-bit range ({exc})") from exc


def loads(data: bytes) -> Any:
    return msgpack.unpackb(data, ext_hook=_ext_hook, raw=False, strict_map_key=False)
