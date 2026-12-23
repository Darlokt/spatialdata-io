"""Expected public reader names, independent of package and command registration."""

from __future__ import annotations

STABLE = (
    "akoya_qptiff",
    "atera",
    "codex",
    "cosmx",
    "curio",
    "dbit",
    "generic",
    "macsima",
    "mcmicro",
    "merscope",
    "seqfish",
    "steinbock",
    "stereoseq",
    "visium",
    "visium_hd",
    "xenium",
)
EXPERIMENTAL = ("iss", "pyxa")
READERS = (*STABLE, *EXPERIMENTAL)
