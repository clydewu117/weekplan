"""Headless smoke test of the Streamlit app (no API key needed)."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.test_core import ScriptedLLM
from weekplan.agents import run_llm_system
from weekplan.model import State

ROOT = Path(__file__).resolve().parent.parent


def test_app_renders_and_shows_results():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    sc = json.loads((ROOT / "data" / "scenarios.jsonl").open().readline())
    at.selectbox[0].set_value(sc["id"]).run()  # default is test-089; pick an easy one the scripted run solves
    assert not at.exception
    st0 = State.from_dict(sc["initial"])
    turn = [(o["op"], {k: v for k, v in o.items() if k != "op"}) for o in sc["gold_ops"]] + [("run_allocator", {})]
    at.session_state["results"] = {
        "C": run_llm_system("C2", st0, sc["request"], ScriptedLLM([turn, [("finalize", {"summary": "done"})]])),
        "B": run_llm_system("B", st0, sc["request"], ScriptedLLM([turn])),
    }
    at.run()
    assert not at.exception
    assert any("Graded against canonical data:** PASS" in m.value for m in at.markdown)
    at.button(key="make_plan").click().run()
    assert not at.exception and not at.error
