"""Shared ``action_indices`` normalization for ``previous_action`` terms.

Shipped inside every exported task ZIP under ``task_export/`` so the
controller runtime stays self-contained (no Django ``src.lib`` import).

A ``previous_action`` observation term may declare ``action_indices`` to observe
only a subset of the flat action vector. The runtime resolver and the scene
codegen must agree on exactly which columns survive so the reported layout
(``dim`` / ``shape``) matches the tensor the resolver actually builds — this
helper is the single source of that truth.
"""

from __future__ import annotations

from typing import Any


def normalize_action_indices(raw: Any) -> list[int]:
    """Dedup + clean a term's ``action_indices`` into the runtime column set.

    Keeps only non-negative ``int`` entries (``bool`` is rejected even though it
    subclasses ``int``), dropping duplicates while preserving first-seen order.
    Returns ``[]`` when the input is missing or holds no usable index.

    This is the *runtime-width* view (silent filtering), shared by the resolver
    (which builds the observation tensor) and the codegen (which reports
    ``dim`` / ``shape``). The save-time validator applies the same dedup but
    *raises* on a bool / negative rather than dropping it.
    """

    if not isinstance(raw, list | tuple):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if value < 0 or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out
