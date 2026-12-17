"""Gated DeltaNet — a fixed-size associative memory with a delta-rule write.

Public surface is the layer, its config, and the head layout::

    from lumen.gdn import GatedDeltaNet, GatedDeltaNetConfig, HeadLayout

    config = GatedDeltaNetConfig(
        d_model=512, layout=HeadLayout.shared_key(8), expand_k=2.0
    )
    mixer = GatedDeltaNet(config)

Reads that do not write: ``forward(..., return_cache=True)`` hands back a
:class:`GatedDeltaNetReadCache`, and ``reread(x, cache)`` reads that pass's
trajectory with fresh queries; ``read(x, state)`` does the same for one
position against a streaming state.

The kernels in :mod:`lumen.gdn.reference` are not exported.  Reuse is by
subclassing — override ``_features``, ``_scan``, ``_out`` or ``_reread_query``
— and tests import the kernels by path.  The one exception is the chunkwise
pass's two loop-free halves, ``prepare_chunks`` and ``read_chunks``, which are
replaced on that module itself so that a caller can compile them while the
chunk loop stays eager (``docs/GDN.md``, "Compiling only the loop-free halves").
"""

from __future__ import annotations

from lumen.gdn.layer import (
    GatedDeltaNet,
    GatedDeltaNetConfig,
    GatedDeltaNetReadCache,
    GatedDeltaNetState,
    ShortConv,
)
from lumen.gdn.layout import HeadLayout

__all__ = [
    "GatedDeltaNet",
    "GatedDeltaNetConfig",
    "GatedDeltaNetReadCache",
    "GatedDeltaNetState",
    "HeadLayout",
    "ShortConv",
]
