from pathlib import Path
import pytest
from patchproof.custom_review import static_check, make_review_graph, MAX_CODE
from patchproof.retrieval import Index
ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(scope="module")
def index():return Index(ROOT/"data/knowledge.json")
def test_static_detects_definite_zero():
 ok,findings=static_check("def f():\n    return 1/0")
 assert ok and any(x["title"]=="Literal zero divisor" for x in findings)
def test_static_detects_possible_zero():
 ok,findings=static_check("def average(total,count):\n    return total/count")
 assert ok and any(x["title"]=="Possible zero divisor" for x in findings)
def test_syntax_error():
 ok,findings=static_check("def f(\n")
 assert not ok and findings[0]["title"]=="Python syntax error"
def test_mutable_default():
 ok,findings=static_check("def f(values=[]):\n    values.append(1)\n    return values")
 assert ok and any(x["title"]=="Mutable default argument" for x in findings)
def test_never_executes_input(index,tmp_path):
 target=tmp_path/"must-not-exist.txt"
 code=f"from pathlib import Path\nPath({str(target)!r}).write_text('unexpected')"
 s=make_review_graph(index).invoke({"code":code,"expected":"","traceback":"","use_llm":False,"trace":[]})
 assert not target.exists() and not s["llm_used"] and s["status"]=="STATIC REVIEW ONLY"
def test_reject_large_input(index):
 s=make_review_graph(index).invoke({"code":"x"* (MAX_CODE+1),"expected":"","traceback":"","use_llm":False,"trace":[]})
 assert not s["valid_input"]
def test_mock_ai_review_and_citation_validation(index,monkeypatch):
 def fake(*args):
  sources=args[-1]
  return {"summary":"Potential divide by zero.","findings":[{"line":2,"severity":"HIGH","title":"Zero division","explanation":"count can be zero","suggestion":"guard denominator","evidence_ids":[sources[0]["id"],"INVENTED"]}],"corrected_code":"def avg(total,count):\n    return total/count if count else 0\n","suggested_tests":["avg(0,0) == 0"]}
 monkeypatch.setattr("patchproof.custom_review.call_review",fake)
 s=make_review_graph(index).invoke({"code":"def avg(total,count):\n    return total/count\n","expected":"return zero when count zero","traceback":"ZeroDivisionError","use_llm":True,"trace":[]})
 assert s["llm_used"] and s["corrected_syntax_ok"] and "INVENTED" not in s["ai_findings"][0]["evidence_ids"] and s["diff"]
def test_mock_ai_proposal_syntax_invalid(index,monkeypatch):
 monkeypatch.setattr("patchproof.custom_review.call_review",lambda *args:{"summary":"Review","findings":[],"corrected_code":"def bad(","suggested_tests":[]})
 s=make_review_graph(index).invoke({"code":"x=1","expected":"","traceback":"","use_llm":True,"trace":[]})
 assert s["llm_used"] and not s["corrected_syntax_ok"] and not s["diff"]
def test_model_failure_keeps_static_results(index,monkeypatch):
 def failed(*args):raise RuntimeError("test failure")
 monkeypatch.setattr("patchproof.custom_review.call_review",failed)
 s=make_review_graph(index).invoke({"code":"x=1/0","expected":"","traceback":"","use_llm":True,"trace":[]})
 assert s["static_findings"] and not s["llm_used"] and "UNAVAILABLE" in s["status"]
