# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A compile-hint key the compiler does not read is an error, not a silent no-op."""

import pytest

from flydsl.compiler.kernel_function import merge_compile_hints


def test_unknown_key_raises_with_the_known_keys_and_a_cure():
    with pytest.raises(ValueError) as err:
        merge_compile_hints({"waves_per_eu": 2}, {"wave_per_eu": 2})
    text = str(err.value)
    assert "'wave_per_eu'" in text
    assert "did you mean 'waves_per_eu'" in text
    assert "llvm_options" in text and "check_resource_limits" in text
    assert "fix:" in text
