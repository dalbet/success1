"""Independent Pi0.5 + LIBERO backend for the handoff-architecture lab.

This package is deliberately separate from the archived RLBench lab:

* it imports only the standard library and numpy/Pillow;
* it never imports ``instant_policy``, ``pyrep`` or ``rlbench``;
* it never imports the old experiment worktree
  (``machenta_exp/rlbench_lab``), including the two uncommitted helpers the
  RLBench path depends on (``run_release_fix.run_move(wait_protocol=)`` and
  ``expert._path_to(quaternion=)``);
* it talks to the existing, already-validated Pi0.5 stack over HTTP only.

Default entries live in ``scripts/preflight_pi05.py`` and
``scripts/run_pi05_chain.py``.  The archived RLBench implementations are kept
under ``legacy/`` for the record and are never the default entry.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
