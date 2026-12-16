import pathlib

import numpy as np
import pytest

from phlower_tensor._array import phlower_array


@pytest.mark.parametrize("componentwise", [True, False])
@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4), (5, 3, 1)])
def test__apply_function_when_skip_nan_is_False(
    componentwise: bool, shape: tuple[int, ...]
):
    arr = np.random.rand(*shape)
    random_indices = np.random.choice(arr.size, size=5, replace=False)
    arr.flat[random_indices] = np.nan

    ph_array = phlower_array(arr)

    ph_array_applied = ph_array.apply(
        function=lambda x: x * 2, componentwise=False, skip_nan=False
    )

    desired = arr * 2
    np.testing.assert_array_almost_equal(ph_array_applied.to_numpy(), desired)


def test__apply_function_when_skip_nan_is_True():
    arr = np.random.rand(10, 3, 1)
    random_indices = np.random.choice(arr.size, size=5, replace=False)
    arr.flat[random_indices] = np.nan

    ph_array = phlower_array(arr)

    with pytest.raises(ValueError, match="skip_nan=True is not supported"):
        _ = ph_array.apply(
            function=lambda x: x * 2, componentwise=False, skip_nan=True
        )


@pytest.mark.parametrize("componentwise", [True, False])
def test__reshape_when_skip_nan_is_True(componentwise: bool):
    arr = np.random.rand(10, 3, 1)
    random_indices = np.random.choice(arr.size, size=5, replace=False)
    arr.flat[random_indices] = np.nan

    assert np.isnan(arr).any()

    ph_array = phlower_array(arr)
    reshaped_wo_nan = ph_array.reshape(
        componentwise=componentwise, skip_nan=True
    )

    assert np.all(~np.isnan(reshaped_wo_nan.to_numpy()))


@pytest.mark.parametrize(
    "componentwise, shape, expected",
    [
        (True, (2, 3, 4), (6, 4)),
        (False, (2, 3, 4), (24, 1)),
        (True, (5, 3, 1), (15, 1)),
        (False, (5, 3, 1), (15, 1)),
    ],
)
def test__shape_after_reshape(
    componentwise: bool, shape: tuple[int, ...], expected: tuple[int, ...]
):
    arr = np.random.rand(*shape)
    ph_array = phlower_array(arr)

    reshaped = ph_array.reshape(componentwise=componentwise)

    assert reshaped.shape == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test__retain_dtype_when_input_dtype_is_None(dtype: np.dtype):
    arr = np.random.rand(2, 3).astype(dtype)
    ph_array = phlower_array(arr)

    assert ph_array.to_numpy().dtype == dtype


def test__change_dtype_when_input_dtype_is_specified():
    arr = np.random.rand(2, 3).astype(np.float32)
    ph_array = phlower_array(arr, dtype=np.float64)

    assert ph_array.to_numpy().dtype == np.float64


@pytest.mark.parametrize("dtype", [None, np.float32])
def test__copy_by_default(dtype: np.dtype | None):
    arr = np.random.rand(2, 3).astype(np.float32)
    ph_array = phlower_array(arr, dtype=dtype)

    assert not np.shares_memory(ph_array.to_numpy(), arr)


@pytest.mark.parametrize("dtype", [None, np.float32])
def test__not_copy_when_dtype_is_unchanged(dtype: np.dtype | None):
    arr = np.random.rand(2, 3).astype(np.float32)
    ph_array = phlower_array(arr, dtype=dtype, copy=False)

    assert ph_array.to_numpy() is arr


def test__memory_mapped_array_is_not_read(tmp_path: pathlib.Path):
    np.save(tmp_path / "x.npy", np.random.rand(4, 3).astype(np.float32))
    arr = np.load(tmp_path / "x.npy", mmap_mode="r")
    ph_array = phlower_array(arr, dtype=np.float32, copy=False)

    assert isinstance(ph_array.to_numpy(), np.memmap)
