from pathlib import Path
import json
import streamlit as st
from patchproof.retrieval import Index
from patchproof.tools import RepairTools
from patchproof.workflow import make_graph
from patchproof.custom_review import make_review_graph
from patchproof.ollama_client import model_name
ROOT=Path(__file__).parent
st.set_page_config(page_title="PatchProof AI",page_icon="🛠️",layout="wide")
st.title("PatchProof AI")
st.caption("RAG-driven bug investigation • Real regression tests • Verified patch proposals")
st.info("Bundled fixtures support verified test execution. Custom Python code is analyzed as text and is never executed or automatically modified.")
with st.sidebar:
 embed=st.selectbox("Embedding backend",["tfidf","semantic"])
 st.caption("Local LLM: "+model_name())
 llm=st.checkbox("Use local Ollama to rank reviewed patches",value=True,key="ollama_rank",help="Only allowlisted candidate IDs can be selected.")
 max_attempts=st.slider("Maximum candidate attempts",1,3,3)
@st.cache_resource
def init(embed):return Index(ROOT/"data/knowledge.json",embed),RepairTools(ROOT)
try:index,tools=init(embed)
except Exception as e:st.error(f"Index unavailable ({type(e).__name__}). Use TF-IDF or configure the optional model.");st.stop()
graph=make_graph(index,tools,llm,max_attempts)
repair,custom,sources=st.tabs(["Investigate and verify repair","Analyze your own Python code","Knowledge & fixture catalog"])
with repair:
 c=st.selectbox("Bundled software fixture",list(tools.cases),format_func=lambda x:tools.cases[x]["title"])
 symptom=st.text_area("Reported symptom",tools.cases[c]["symptom"],key="symptom-"+c)
 st.code((ROOT/"fixtures"/c/"subject.py").read_text(),language="python")
 if st.button("Reproduce, retrieve and test fixes",type="primary"):
  with st.spinner("Running baseline and candidate regression suites…"):
   st.session_state["result"]=graph.invoke({"case_id":c,"symptom":symptom,"trace":[]})
 s=st.session_state.get("result")
 if s:
  st.subheader(tools.cases[s["case_id"]]["title"])
  if s["status"].startswith("VERIFIED"):st.success(s["status"])
  elif s["status"].startswith("NO CHANGE"):st.info(s["status"])
  else:st.warning(s["status"])
  st.write(s["report"])
  baseline=s["baseline"]
  a,b,d=st.columns(3)
  a.metric("Baseline tests passed",f"{baseline['passed']}/{baseline['tests_run']}")
  b.metric("Candidates attempted",len(s["attempts"]))
  d.metric("Final verified tests",f"{s['accepted']['passed']}/{s['accepted']['tests_run']}" if "accepted" in s else "Not verified")
  with st.expander("Original test failures"):
   for item in baseline["failure_details"]:st.code(item["trace"],language="text")
  for i,r in enumerate(s["attempts"],1):
   with st.expander(f"Attempt {i} · {r['name']} · {'PASS' if r['success'] else 'REJECTED'}"):
    st.caption(r["selection_note"]);st.write(f"Tests passed: {r['passed']}/{r['tests_run']}");st.code(r["diff"],language="diff")
    for item in r["failure_details"]:st.code(item["trace"],language="text")
  if "accepted" in s:
   st.subheader("Verified candidate diff")
   st.code(s["accepted"]["diff"],language="diff")
   st.download_button("Download reviewed patch proposal",s["accepted"]["diff"],s["case_id"]+"_candidate.diff","text/plain")
  st.caption("Sources: "+", ".join(s.get("sources",[])))
  with st.expander("Retrieved engineering evidence"):
   for x in s.get("ranked",[]):st.write(f"[{x['id']}] {x['text']}")
  st.caption("Graph trace: "+" → ".join(s["trace"]))
with custom:
 st.header("Analyze your own Python code")
 st.caption("Paste a Python function or script. Describe the behavior you expect and any error you see.")
 code=st.text_area("Python code",value="def average(total, count):\n    return total / count",height=240,key="custom_code")
 expected=st.text_area("Expected behavior",value="Return zero when count is zero; otherwise return the average.",height=90,key="custom_expected")
 traceback=st.text_area("Optional error or traceback",placeholder="ZeroDivisionError: division by zero",height=90,key="custom_traceback")
 allow_ai=st.checkbox("Use local Ollama to review this code",value=True,key="custom_ollama_ai")
 st.caption("Configured local model: "+model_name()+" · Code is sent only to the local Ollama endpoint. Do not paste API keys or credentials.")
 st.write("Current LLM checkbox status:",allow_ai)
 @st.cache_resource
 def local_custom_index():return Index(ROOT/"data/knowledge.json","tfidf")
 if st.button("Analyze custom code",type="primary"):
  with st.spinner("Inspecting code and retrieving relevant knowledge; local Ollama may take a few minutes…"):
   st.session_state["custom_result"]=make_review_graph(local_custom_index()).invoke({"code":code,"expected":expected,"traceback":traceback,"use_llm":allow_ai,"trace":[]})
 review=st.session_state.get("custom_result")
 if review:
  if review.get("llm_requested")!=allow_ai:st.info("The result below is from your previous analysis. Click Analyze custom code again to use the current checkbox setting.")
  st.subheader(review["status"])
  if review.get("warning"):st.warning(review["warning"])
  if review.get("valid_input"):
   st.write("Python syntax:", "Valid" if review["syntax_ok"] else "Invalid")
   st.caption("LLM requested: "+str(review.get("llm_requested",False))+" · LLM used: "+str(review.get("llm_used",False)))
   st.write(review.get("summary",""))
   st.subheader("Local static findings")
   if not review["static_findings"]:st.info("No issues matched the implemented static checks. This does not establish bug-free code.")
   for f in review["static_findings"]:
    with st.expander(f"Line {f['line']} · {f['severity']} · {f['title']}"):
     st.write(f["explanation"]);st.write("Suggestion: "+f["suggestion"])
   if review.get("llm_used"):
    st.caption("Model: "+review.get("llm_model",model_name()))
    st.subheader("AI-identified bugs and potential issues")
    if not review["ai_findings"]:st.info("The model reported no findings. Verify behavior with tests.")
    for f in review["ai_findings"]:
     with st.expander(f"Line {f['line'] or 'not specified'} · {f['severity']} · {f['title']}",expanded=True):
      st.write(f["explanation"]);st.write("Suggested fix: "+f["suggestion"])
      if f["evidence_ids"]:st.caption("Retrieved references: "+", ".join(f["evidence_ids"]))
    if review.get("corrected_code"):
     st.subheader("AI-proposed corrected code")
     st.warning("Unverified proposal. Syntax checking is not regression testing, and no submitted or generated code has been run.")
     st.code(review["corrected_code"],language="python")
     st.write("Proposed code syntax:", "Valid" if review["corrected_syntax_ok"] else "Invalid — correct before use")
     if review.get("diff"):st.code(review["diff"],language="diff")
     if review["corrected_syntax_ok"]:st.download_button("Download code proposal",review["corrected_code"],"proposed.py","text/x-python")
    if review.get("suggested_tests"):
     st.subheader("Recommended tests")
     for t in review["suggested_tests"]:st.write("- "+t)
   with st.expander("Retrieved engineering knowledge"):
    for src in review.get("sources",[]):st.write(f"[{src['id']}] {src['text']}")
   st.caption("Graph trace: "+" → ".join(review["trace"]))
with sources:
 st.write(f"{len(tools.cases)} fixtures; {len(tools.cards)} reviewed patch cards; {len(index.rows)} knowledge sections")
 for r in index.rows:
  with st.expander(r["id"]+" · "+r["title"]):st.write(r["text"])
