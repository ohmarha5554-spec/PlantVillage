"""
PlantVillage Disease Classification Package (AIE231 Neural Networks Project)
Tech Lead & Integration: Omar Hany Adel (24100597)
"""
__version__ = "1.0.0"

import sys as _sys

# With an Arabic Windows locale, output redirected to a file uses cp1256, which cannot encode the
# Keras progress bar, so training would stop with UnicodeEncodeError.
for _stream in (_sys.stdout, _sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")
