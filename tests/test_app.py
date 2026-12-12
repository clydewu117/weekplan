"""Headless smoke tests of the Streamlit app (no API key needed)."""
import json
from pathlib import Path

import weekplan.llm
from streamlit.testing.v1 import AppTest

from tests.test_core import ScriptedLLM
from weekplan.agents import run_llm_system
from weekplan.model import State

ROOT = Path(__file__).resolve().parent.parent


def first_scenario():
    return json.loads((ROOT / "data" / "scenarios.jsonl").open().readline())


def gold_turn(sc):
    return [(o["op"], {k: v for k, v in o.items() if k != "op"}) for o in sc["gold_ops"]] + [("run_allocator", {})]


def test_app_renders_and_shows_results():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    sc = first_scenario()
    at.selectbox[0].set_value(sc["id"]).run()  # default is test-089; pick an easy one the scripted run solves
    assert not at.exception
    st0 = State.from_dict(sc["initial"])
    at.session_state["turns"] = [{
        "user": sc["request"], "before": st0.to_dict(), "graded": True,
        "results": {
            "C": run_llm_system("C2", st0, sc["request"], ScriptedLLM([gold_turn(sc), [("finalize", {"summary": "done"})]])),
            "B": run_llm_system("B", st0, sc["request"], ScriptedLLM([gold_turn(sc)])),
        }}]
    at.run()
    assert not at.exception
    assert any("Graded against canonical data:** PASS" in m.value for m in at.markdown)
    at.button(key="make_plan").click().run()
    assert not at.exception and not at.error


def test_follow_up_conversation(monkeypatch):
    """Turn 1: the agent asks a question. Turn 2: the user answers; the agent sees the earlier exchange,
    its schedule becomes the current week, and Undo restores the week."""
    sc = first_scenario()
    scripts = [
        [[("ask_clarification", {"question": "Which week do you mean?"})]],
        [gold_turn(sc), [("finalize", {"summary": "Done."})]],
    ]
    fakes = []

    def fake_client(**_):
        fakes.append(ScriptedLLM(scripts[len(fakes)]))
        return fakes[-1]

    monkeypatch.setattr(weekplan.llm, "LLMClient", fake_client)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.selectbox[0].set_value(sc["id"]).run()
    at.toggle[0].set_value(False).run()
    initial = at.session_state["start"].to_dict()

    at.button(key="send").click().run()  # Run agent
    assert not at.exception
    assert [t["results"]["C"]["outcome"] for t in at.session_state["turns"]] == ["clarify"]
    assert at.session_state["start"].to_dict() == initial  # a question changes nothing

    at.text_area[0].set_value("This week, please.").run()
    at.button(key="send").click().run()  # Send follow-up
    assert not at.exception
    sent = fakes[1].seen[0]["content"]
    assert sc["request"] in sent and "Which week do you mean?" in sent and "This week, please." in sent
    turns = at.session_state["turns"]
    assert [t["results"]["C"]["outcome"] for t in turns] == ["clarify", "schedule"]
    assert at.session_state["start"].to_dict() == turns[-1]["results"]["C"]["final_state"]
    assert len(at.chat_message) == 4

    at.button(key="undo").click().run()
    assert len(at.session_state["turns"]) == 1
    assert at.session_state["start"].to_dict() == initial

    at.button(key="reset").click().run()
    assert at.session_state["turns"] == [] and at.session_state["start"].to_dict() == initial
