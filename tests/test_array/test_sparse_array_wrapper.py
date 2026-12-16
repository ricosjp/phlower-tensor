from collections.abc import Callable
from typing import Literal, TypeVar

import hypothesis.strategies as st
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from hypothesis import given

from phlower_tensor._array import phlower_array
from phlower_tensor._array.sparse import SparseArrayWrapper
from phlower_tensor._base import PhysicalDimensions
from phlower_tensor.utils.enums import PhysicalDimensionSymbolType


@st.composite
def random_sparse_array(
    draw: Callable,
    arr_shape: st.SearchStrategy,
    sp_type: Literal["coo", "csr", "csc"] = "coo",
) -> sp.coo_array:
    rng = np.random.default_rng()
    shapes = draw(arr_shape)
    if shapes[0] == 1 and shapes[1] == 1:
        _coo = sp.random(*shapes, density=1, random_state=rng, dtype=np.float32)

    else:
        _coo = sp.random(
            *shapes, density=0.2, random_state=rng, dtype=np.float32
        )
    if sp_type == "csr":
        return _coo.tocsr()
    if sp_type == "csc":
        return _coo.tocsc()
    return _coo


@st.composite
def random_physical_dimensions(
    draw: Callable,
) -> PhysicalDimensions:
    dimensions = draw(
        st.lists(
            elements=st.floats(allow_nan=False, allow_infinity=False, width=32),
            min_size=len(PhysicalDimensionSymbolType),
            max_size=len(PhysicalDimensionSymbolType),
        )
    )
    dimensions_dict = {
        name: dimensions[i]
        for i, name in enumerate(PhysicalDimensionSymbolType.__members__)
    }

    return PhysicalDimensions(dimensions_dict)


@given(
    random_sparse_array(
        arr_shape=st.lists(
            st.integers(min_value=1, max_value=100), min_size=2, max_size=2
        ),
        sp_type=st.sampled_from(["coo", "csr", "csc"]),
    )
)
def test__sparse_array_property(arr: sp.coo_array):
    phlower_arr = phlower_array(arr)

    assert isinstance(phlower_arr, SparseArrayWrapper)
    assert phlower_arr.is_sparse
    assert not phlower_arr.is_time_series
    assert not phlower_arr.is_voxel

    assert phlower_arr.shape == arr.shape

    np.testing.assert_array_almost_equal(phlower_arr.data, arr.data)

    np.testing.assert_array_almost_equal(
        phlower_arr.to_numpy().todense(), arr.todense()
    )

    with pytest.raises(ValueError) as ex:
        _ = phlower_arr.slice_along_time_axis(slice(1, 1, 1))

    assert "slice_along_time_axis is not allowed" in str(ex.value)


@given(
    arr=random_sparse_array(
        arr_shape=st.lists(
            st.integers(min_value=1, max_value=100), min_size=2, max_size=2
        ),
        sp_type=st.sampled_from(["coo", "csr", "csc"]),
    ),
    dimensions=random_physical_dimensions(),
)
def test__sparse_array_to_phlower_tensor(
    arr: sp.coo_array, dimensions: PhysicalDimensions
):
    phlower_arr = phlower_array(arr, dimensions=dimensions)
    phlower_tensor = phlower_arr.to_tensor()

    assert phlower_tensor.is_sparse


T = TypeVar("T")


def dummy_apply_function(x: T) -> T:
    return np.abs(x / np.max(x))


@given(
    random_sparse_array(
        arr_shape=st.lists(
            st.integers(min_value=1, max_value=100), min_size=2, max_size=2
        ),
        sp_type=st.sampled_from(["coo", "csr", "csc"]),
    )
)
def test__sparse_array_apply(arr: sp.coo_array):
    phlower_arr = phlower_array(arr)

    results = phlower_arr.apply(dummy_apply_function, componentwise=True)

    np.testing.assert_array_almost_equal(
        results.to_numpy().todense(), dummy_apply_function(arr).todense()
    )


@given(
    random_sparse_array(
        arr_shape=st.lists(
            st.integers(min_value=1, max_value=100), min_size=2, max_size=2
        ),
        sp_type=st.sampled_from(["coo", "csr", "csc"]),
    )
)
def test__sparse_array_apply_not_allowed_to_use_diagonal(arr: sp.coo_array):
    phlower_arr = phlower_array(arr)

    with pytest.raises(ValueError) as ex:
        _ = phlower_arr.apply(dummy_apply_function, True, use_diagonal=True)

    assert "Cannot set use_diagonal=True in self.apply function" in str(
        ex.value
    )


@given(
    arr=random_sparse_array(
        arr_shape=st.lists(
            st.integers(min_value=1, max_value=100), min_size=2, max_size=2
        ),
        sp_type=st.sampled_from(["coo", "csr", "csc"]),
    )
)
@pytest.mark.parametrize(
    "layout, desired",
    [
        ("coo", torch.sparse_coo),
        ("csr", torch.sparse_csr),
        ("csc", torch.sparse_csc),
    ],
)
def test__convert_to_sparse_tensor_following_to_layout(
    layout: str, desired: torch.layout, arr: sp.coo_array
):
    ph_array = phlower_array(arr)
    _tensor = ph_array.to_tensor(sparse_layout=layout)

    assert _tensor.layout == desired


@pytest.mark.parametrize("sp_type", ["coo", "csr", "csc"])
@pytest.mark.parametrize("dtype", [None, np.float32])
def test__copy_by_default(sp_type: str, dtype: np.dtype | None):
    arr = sp.random(5, 4, density=0.5, format=sp_type, dtype=np.float32)
    ph_array = phlower_array(arr, dtype=dtype)

    assert not np.shares_memory(ph_array.to_numpy().data, arr.data)


@pytest.mark.parametrize("sp_type", ["coo", "csr", "csc"])
@pytest.mark.parametrize("dtype", [None, np.float32])
def test__not_copy_when_dtype_is_unchanged(
    sp_type: str, dtype: np.dtype | None
):
    arr = sp.random(5, 4, density=0.5, format=sp_type, dtype=np.float32)
    ph_array = phlower_array(arr, dtype=dtype, copy=False)

    assert ph_array.to_numpy() is arr
