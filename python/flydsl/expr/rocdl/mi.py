# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# The module that was renamed to ``mir``. It holds nothing: importing it under the old name, in any form,
# is the error that gives the new one. One statement, so that no name of it can be imported.
raise ImportError(str(__import__("flydsl.expr.region", fromlist=["retired"]).retired("fx.rocdl.mi")))
