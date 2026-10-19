"""Import bridge into third_party/AEGIS's ``mas_frameworks``.

third_party/AEGIS's package ``__init__`` files eagerly import *every* MAS method/framework variant
they contain, several of which need packages this environment doesn't have (``tenacity``,
``sacrebleu``, ``termcolor``, ...), and one of which (``mas_frameworks.cot``) doesn't even exist as
a submodule anymore. We only need ``mas_base.MAS``, ``llm_debate_main.LLM_Debate_Main``, and
``macnet_main.MacNet_Main``.

So this stubs out the *package* ``__init__`` nodes that pull in those extra deps -- the real files
still resolve normally for every submodule we do import, since the stubs keep a correct ``__path__``
pointing at the real directory.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

AEGIS_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "AEGIS"

__all__ = ["AEGIS_ROOT", "bootstrap", "load_fm_malicious_system"]

_done = False


def bootstrap() -> None:
    """Make ``mas_frameworks.mas_base``, ``.llm_debate.llm_debate_main``, ``.macnet.macnet_main``
    importable. Idempotent — safe to call from every script that needs them.
    """
    global _done
    if _done:
        return

    if "tenacity" not in sys.modules:
        # not installed; only used for retry/backoff around call_llm, which a local vLLM server
        # (no rate limits, always up) doesn't need -- an inert passthrough decorator is enough.
        stub = types.ModuleType("tenacity")
        stub.retry = lambda *a, **kw: (lambda fn: fn)
        stub.wait_exponential = lambda *a, **kw: None
        stub.stop_after_attempt = lambda *a, **kw: None
        sys.modules["tenacity"] = stub

    root = str(AEGIS_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)

    if "methods" not in sys.modules:
        # mas_base.py only needs methods.utils (stdlib-only: load_config, handle_retry_error), but
        # methods/__init__.py eagerly imports every method (dylan, chatdev, camel, ...), some of
        # which need packages we don't have. Load methods/utils.py directly by file path, so
        # methods/__init__.py's body never runs.
        methods_pkg = types.ModuleType("methods")
        methods_pkg.__path__ = []
        sys.modules["methods"] = methods_pkg
        spec = importlib.util.spec_from_file_location("methods.utils", str(AEGIS_ROOT / "methods" / "utils.py"))
        methods_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(methods_utils)
        sys.modules["methods.utils"] = methods_utils
        methods_pkg.utils = methods_utils

    if "mas_frameworks" not in sys.modules:
        mf_pkg = types.ModuleType("mas_frameworks")
        mf_pkg.__path__ = [str(AEGIS_ROOT / "mas_frameworks")]
        sys.modules["mas_frameworks"] = mf_pkg

    if "mas_frameworks.macnet" not in sys.modules:
        # macnet/__init__.py also imports macnet_srdd (needs termcolor); we only need macnet_main.
        macnet_pkg = types.ModuleType("mas_frameworks.macnet")
        macnet_pkg.__path__ = [str(AEGIS_ROOT / "mas_frameworks" / "macnet")]
        sys.modules["mas_frameworks.macnet"] = macnet_pkg

    _done = True


def load_fm_malicious_system() -> types.ModuleType:
    """Load ``aegis_core.malicious_factory.fm_malicious_system`` (``FMErrorType``,
    ``InjectionStrategy``, ``FMMaliciousFactory``, ``FMMaliciousAgent``, ``AgentContext``) by file
    path, bypassing ``aegis_core/__init__.py`` and ``malicious_factory/__init__.py`` entirely.

    Same trick as :func:`bootstrap` uses for ``methods.utils``, needed for the same reason:
    ``aegis_core/__init__.py`` eagerly imports ``.agent_systems`` (pulls in ``methods.mas_base``,
    which needs ``tenacity``) and ``.utils``; ``malicious_factory/__init__.py`` additionally pulls
    in the *old* ``MaliciousAgentFactory``/``EnhancedMaliciousFactory`` (``factory.py`` ->
    ``strategies/method_1_sabotage.py`` -> a bare top-level ``core.task``, whose sibling
    ``core/__init__.py`` needs ``yaml``/``tqdm``). ``fm_malicious_system.py`` itself only needs
    ``re``/``typing``/``dataclasses``/``enum``, so it does not need ``bootstrap()`` to have run
    first (no ``sys.path`` dependency at all) and is safe to call standalone. Idempotent.
    """
    name = "aegis_core.malicious_factory.fm_malicious_system"
    if name in sys.modules:
        return sys.modules[name]
    path = AEGIS_ROOT / "aegis_core" / "malicious_factory" / "fm_malicious_system.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module
