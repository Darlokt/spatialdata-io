"""Check the NGFF 0.5 spatial vocabulary against UDUNITS lengths."""

from __future__ import annotations

from spatialdata_io.readers._utils.image.units import NGFF_LENGTHS_UM, length_um


def test_ngff_lengths_in_meters() -> None:
    meters = {
        "angstrom": 1e-10,
        "attometer": 1e-18,
        "centimeter": 1e-2,
        "decimeter": 1e-1,
        "exameter": 1e18,
        "femtometer": 1e-15,
        "foot": 0.3048,
        "gigameter": 1e9,
        "hectometer": 1e2,
        "inch": 0.0254,
        "kilometer": 1e3,
        "megameter": 1e6,
        "meter": 1,
        "micrometer": 1e-6,
        "mile": 1609.344,
        "millimeter": 1e-3,
        "nanometer": 1e-9,
        "parsec": 3.085678e16,
        "petameter": 1e15,
        "picometer": 1e-12,
        "terameter": 1e12,
        "yard": 0.9144,
        "yoctometer": 1e-24,
        "yottameter": 1e24,
        "zeptometer": 1e-21,
        "zettameter": 1e21,
    }
    assert {name: float(factor / 1_000_000) for name, factor in NGFF_LENGTHS_UM.items()} == meters


def test_signed_offsets() -> None:
    assert length_um(-9, NGFF_LENGTHS_UM["nanometer"]) == -0.009
    assert length_um(0, NGFF_LENGTHS_UM["meter"]) == 0
