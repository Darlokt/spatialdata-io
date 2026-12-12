"""Normalize OME-XML and OME-Zarr spatial lengths to micrometres.

OME-XML uses case-sensitive symbols. NGFF 0.5 lists a smaller vocabulary
of UDUNITS names. Each caller decides whether an omitted unit is meaningful
and whether a length describes spacing or a signed origin.

References
----------
https://github.com/ome/ome-model/blob/master/ome-xml/src/main/java/ome/units/UNITS.java
https://ngff.openmicroscopy.org/0.5/#axes-md
https://github.com/Unidata/UDUNITS-2/blob/main/lib/udunits2-common.xml
"""

from __future__ import annotations

from fractions import Fraction

# XML symbol, NGFF space-axis name and exact number of micrometres.
_COMMON = (
    ("Ym", "yottameter", 10**30),
    ("Zm", "zettameter", 10**27),
    ("Em", "exameter", 10**24),
    ("Pm", "petameter", 10**21),
    ("Tm", "terameter", 10**18),
    ("Gm", "gigameter", 10**15),
    ("Mm", "megameter", 10**12),
    ("km", "kilometer", 10**9),
    ("hm", "hectometer", 10**8),
    ("m", "meter", 10**6),
    ("dm", "decimeter", 10**5),
    ("cm", "centimeter", 10**4),
    ("mm", "millimeter", 10**3),
    ("µm", "micrometer", 1),
    ("nm", "nanometer", Fraction(1, 10**3)),
    ("pm", "picometer", Fraction(1, 10**6)),
    ("fm", "femtometer", Fraction(1, 10**9)),
    ("am", "attometer", Fraction(1, 10**12)),
    ("zm", "zeptometer", Fraction(1, 10**15)),
    ("ym", "yoctometer", Fraction(1, 10**18)),
    ("Å", "angstrom", Fraction(1, 10**4)),
    ("in", "inch", 25_400),
    ("ft", "foot", 304_800),
    ("yd", "yard", 914_400),
    ("mi", "mile", 1_609_344_000),
)

# The reference implementations round the parsec differently.
OME_LENGTHS_UM = {
    **{symbol: Fraction(factor) for symbol, _, factor in _COMMON},
    "dam": Fraction(10**7),
    "thou": Fraction(25_400, 1000),
    "li": Fraction(25_400, 12),
    "pt": Fraction(25_400, 72),
    "ua": Fraction(149_597_870_700 * 10**6),
    "ly": Fraction(9_460_730_472_580_800 * 10**6),
    "pc": Fraction(30_856_776 * 10**15),
}
NGFF_LENGTHS_UM = {
    **{name: Fraction(factor) for _, name, factor in _COMMON},
    "parsec": Fraction(30_856_780 * 10**15),
}


def length_um(value: float, factor: Fraction) -> float:
    """Convert one signed metadata value with a single rounding to float.

    Exact ratios avoid rounding 9 nm to 0.009000000000000001 µm and
    intermediate overflow for units such as points (25,400 / 72 µm).
    A nonfinite input or an unrepresentable result raises ValueError or
    OverflowError. Only an actual zero may map to zero.
    """
    result = float(Fraction(value) * factor)
    if result == 0 and value != 0:
        message = "Physical length underflows in micrometres."
        raise ValueError(message)
    return result
