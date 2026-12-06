"""Episode monitors: success checks that depend on how the episode went, not only on where it ended.

A task names a class with ``monitor: module:Class`` in its YAML. The session builds one per episode as
``Class(values, params)`` (the episode's values and the task's ``params``), hands it the oracle snapshot
after every control tick (:meth:`EpisodeMonitor.observe`), and the ``monitor`` predicate asks it for a
verdict: ``{monitor: <check>}`` with a check name the class defines (``success`` for the whole task, one
name per stage for sub-goals). A pouring task, for example, has to see the spout over the cup for a
second while the jug is tilted; the final snapshot cannot show that.

Monitors run in single-robot sessions. Like ``goal``, the predicate is registered outside
``predicates.py``, and ``suite_hash`` adds this module and the named class's module only for suites whose
tasks name a monitor.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol

from .backend import OracleSnapshot
from .predicates import PredicateError, Verdict, predicate
from .task import resolve_ref


class EpisodeMonitor(Protocol):
    def observe(self, snap: OracleSnapshot) -> None: ...
    def verdict(self, check: str) -> Verdict: ...


def make_monitor(raw: Mapping[str, Any], values: Mapping[str, Any]) -> EpisodeMonitor | None:
    """The monitor a task YAML names, built for one episode; None when it names none."""
    ref = raw.get("monitor")
    return resolve_ref(ref)(values, raw.get("params", {})) if ref else None


@predicate("monitor")
def _monitor(snap, args, ctx):
    monitor = ctx.get("monitor")
    if monitor is None:
        raise PredicateError("the monitor predicate needs a task that names a monitor (monitor: module:Class)")
    return monitor.verdict(str(args))
