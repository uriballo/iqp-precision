"""Warm teacher with a six-bit fractional mantissa and the fp32 exponent range."""
from iqp_cond import _precision
from experiments.precision_study import bench

_precision._ELEMENT_FORMATS["e8m6"] = _precision._ElementFormat(8, 6, (2 - 2**-6) * 2**127, "inf")
_precision.FORMATS = (*_precision.FORMATS, "e8m6")
bench.main()
