"""Evaluate real test execution, first candidate vs. iterative repair, retrieval recall."""
import json,argparse,time
from pathlib import Path
from statistics import mean
from patchproof.retrieval import Index
from patchproof.tools import RepairTools
from patchproof.workflow import make_graph
ROOT=Path(__file__).parent
def run(embedding="tfidf",llm=False):
 index=Index(ROOT/"data/knowledge.json",embedding);tools=RepairTools(ROOT)
 graph=make_graph(index,tools,llm)
 rows=[]
 for c in json.loads((ROOT/"data/evaluation.json").read_text()):
  start=time.perf_counter();state=graph.invoke({"case_id":c["case_id"],"symptom":c["symptom"],"trace":[]})
  status=state["status"].split(" —")[0]
  actual="VERIFIED" if status.startswith("VERIFIED") else "NO CHANGE" if status.startswith("NO CHANGE") else "UNRESOLVED"
  first=state["attempts"][0] if state["attempts"] else None
  accepted=state.get("accepted")
  # Compare first candidate without retry against full iterative execution.
  row={**c,"actual":actual,"correct_status":actual==c["expected"],"baseline_passed":state["baseline"]["passed"],
    "baseline_tests":state["baseline"]["tests_run"],"first_candidate_passed":bool(first and first["success"]),
    "attempts":[{"patch_id":a["patch_id"],"passed":a["passed"],"tests_run":a["tests_run"],"success":a["success"],"note":a["selection_note"]} for a in state["attempts"]],
    "accepted_patch":accepted["patch_id"] if accepted else None,
    "final_patch_exact":(accepted["patch_id"] if accepted else None)==c["target"],
    "elapsed_seconds":round(time.perf_counter()-start,4)}
  for method in ["dense","hybrid"]:
   q=c["symptom"]+" "+tools.cases[c["case_id"]]["title"]
   retrieved=index.search(q,k=5,case_id=c["case_id"],method=method,expand=method=="hybrid")
   row[method+"_source_ids"]=[d.metadata["id"] for d in retrieved]
   row[method+"_target_retrieved"]=c["target"] in {d.metadata.get("patch_id") for d in retrieved} if c["target"] else None
  rows.append(row)
 repairable=[r for r in rows if r["expected"]=="VERIFIED"]
 summary={"embedding":embedding,"llm_requested":llm,"cases":len(rows),"distinct_fixtures":len(tools.cases),"repairable_cases":len(repairable),
  "first_candidate_success_rate":round(mean(r["first_candidate_passed"] for r in repairable),4),
  "iterative_verified_repair_rate":round(mean(r["actual"]=="VERIFIED" for r in repairable),4),
  "correct_final_disposition":round(mean(r["correct_status"] for r in rows),4),
  "exact_reviewed_patch_agreement":round(mean(r["final_patch_exact"] for r in rows),4),
  "dense_target_recall_at_5":round(mean(r["dense_target_retrieved"] for r in repairable),4),
  "hybrid_target_recall_at_5":round(mean(r["hybrid_target_retrieved"] for r in repairable),4),
  "candidate_attempts":sum(len(r["attempts"]) for r in rows),
  "rejected_attempts":sum(not a["success"] for r in rows for a in r["attempts"]),
  "mean_runtime_seconds":round(mean(r["elapsed_seconds"] for r in rows),4),
  "limitations":"Synthetic toy fixtures, reviewed patch cards and authored tests. Passing these tests does not prove correctness on arbitrary repositories; no generated code execution, no live model evaluation, no production modifications. Source/target labels are benchmark expectations, not evidence of semantic LLM accuracy."}
 prefix=embedding+("_llm" if llm else "_offline");out=ROOT/"reports";out.mkdir(exist_ok=True)
 (out/(prefix+"_summary.json")).write_text(json.dumps(summary,indent=2))
 (out/(prefix+"_details.json")).write_text(json.dumps(rows,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--embedding",choices=["tfidf","semantic","openrouter"],default="tfidf");p.add_argument("--llm",action="store_true");a=p.parse_args();run(a.embedding,a.llm)
