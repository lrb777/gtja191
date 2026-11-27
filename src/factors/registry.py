"""Factor discovery independent of IC reporting and neutralization scripts."""
from .alpha_001_050 import *
from .alpha_051_100 import *
from .alpha_101_150 import *
from .alpha_151_191 import *


def get_all_alpha_funcs():
    return {name: value for name, value in sorted(globals().items())
            if name.startswith('alpha') and callable(value)}
