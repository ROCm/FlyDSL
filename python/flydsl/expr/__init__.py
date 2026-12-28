# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

from typing import TYPE_CHECKING

# isort: skip_file
from .numeric import *
from .typing import *
from .enum import *
from .primitive import *
from .gpu import *
from .derived import *
from .struct import *
from .arith import *
from .math import *
from .llvm import *

from . import utils as utils
from . import arith as arith
from . import gpu as gpu
from . import math as math

_BACKEND_MODULES = {
    "rocdl": ".rocdl",
    "tdm_ops": ".rocdl.tdm_ops",  # deprecated, use .rocdl.tdm_ops instead
    "ktrace": ".ktrace",
}

_EXTENSION_MODULES = {
    "coop": "..extension.coop",
    "hadamard": "..extension.hadamard",
    "random": "..extension.random",
}

if TYPE_CHECKING:
    from .. import experimental as experimental
    from ..extension import coop as coop
    from ..extension import hadamard as hadamard
    from ..extension import random as random

    from . import ktrace as ktrace


# lazy load backend subpackages, extension libraries and experimental APIs
def __getattr__(name: str):
    if name == "experimental":
        # The only entry to experimental APIs: features stay under fx.experimental.<name>.
        module_name = "..experimental"
    else:
        module_name = _BACKEND_MODULES.get(name) or _EXTENSION_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    import importlib

    module = importlib.import_module(module_name, __name__)
    globals()[name] = module
    return module
