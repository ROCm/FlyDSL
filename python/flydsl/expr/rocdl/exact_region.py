# SPDX-License-Identifier: Apache-2.0
# Backward-compat shim — use exact_schedule instead.
from flydsl.expr.rocdl.exact_schedule import *  # noqa: F401,F403
from flydsl.expr.rocdl.exact_schedule import exact_schedule as exact_region  # noqa: F401
