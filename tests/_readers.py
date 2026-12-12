"""Expected public reader names, independent of package and command registration."""

from __future__ import annotations

STABLE = (
    "atera",
    "codex",
    "cosmx",
    "curio",
    "dbit",
    "generic",
    "macsima",
    "mcmicro",
    "merscope",
    "phenocycler",
    "seqfish",
    "steinbock",
    "stereoseq",
    "visium",
    "visium_hd",
    "xenium",
)
EXPERIMENTAL = ("iss", "pyxa")
READERS = (*STABLE, *EXPERIMENTAL)
