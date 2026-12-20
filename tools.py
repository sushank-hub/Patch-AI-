"""Run only bundled trusted fixtures and reviewed patches in disposable copies."""
import json,os,shutil,subprocess,sys,tempfile,difflib
from pathlib import Path
from langchain_core.tools import tool
# Fixed test harness. No model-produced source or shell commands are accepted.
RUNNER="""
import sys,unittest,json
root=sys.argv[1]
sys.path.insert(0,root)
suite=unittest.defaultTestLoader.discover(root,pattern="test_subject.py")
result=unittest.TextTestRunner(stream=sys.stderr,verbosity=1).run(suite)
print(json.dumps({"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"skipped":len(result.skipped),"success":result.wasSuccessful() and result.testsRun>0 and not result.skipped,"failure_details":[{"test":str(t),"trace":detail} for t,detail in result.failures+result.errors]}))
sys.exit(0 if result.wasSuccessful() and result.testsRun>0 and not result.skipped else 1)
"""
class RepairTools:
 def __init__(self,root):
  self.root=Path(root).resolve()
  self.cases={r["id"]:r for r in json.loads((self.root/"data/cases.json").read_text())}
  self.cards={r["id"]:r for r in json.loads((self.root/"data/patch_cards.json").read_text())}
 def _run(self,case_id,patch_id=None):
  if case_id not in self.cases:raise ValueError("Unknown fixture")
  card=None
  if patch_id is not None:
   card=self.cards.get(patch_id)
   if not card or card["case_id"]!=case_id:raise ValueError("Patch is not approved for this fixture")
  source=self.root/"fixtures"/case_id
  with tempfile.TemporaryDirectory(prefix="patchproof-") as temp:
   work=Path(temp)/"repo";shutil.copytree(source,work)
   file=work/"subject.py";before=file.read_text(encoding="utf-8");after=before
   if card:
    if before.count(card["old"])!=1:raise ValueError("Reviewed replacement does not match exactly once")
    after=before.replace(card["old"],card["new"],1);file.write_text(after,encoding="utf-8")
   diff="".join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile="a/subject.py",tofile="b/subject.py"))
   # This is process isolation/temporary copy, not an OS security sandbox. Trusted fixtures only.
   env={k:v for k,v in os.environ.items() if k.upper() in {"PATH","SYSTEMROOT","WINDIR","TEMP","TMP","TMPDIR","LANG","LC_ALL","HOME","USERPROFILE"}}
   try:
    completed=subprocess.run([sys.executable,"-I","-B","-c",RUNNER,str(work)],cwd=work,env=env,timeout=10,capture_output=True,text=True)
    detail=json.loads(completed.stdout.strip().splitlines()[-1])
    for row in detail["failure_details"]:row["trace"]=row["trace"].replace(str(work),"<fixture>")
    detail["success"]=detail["success"] and completed.returncode==0
   except (subprocess.TimeoutExpired,ValueError,IndexError):
    detail={"tests_run":0,"failures":0,"errors":1,"skipped":0,"success":False,"failure_details":[{"test":"runner","trace":"Test runner timed out or did not produce valid structured output."}]}
   return {**detail,"passed":max(0,detail["tests_run"]-detail["failures"]-detail["errors"]-detail["skipped"]),"patch_id":patch_id,"diff":diff,"name":card["name"] if card else "Original fixture","source_id":card["source_id"] if card else None}
 def tools(self):
  @tool
  def reproduce_tests(case_id:str)->dict:
   """Reproduce actual failures on a known bundled fixture in a disposable copy."""
   return self._run(case_id)
  @tool
  def test_reviewed_patch(case_id:str,patch_id:str)->dict:
   """Apply one allowlisted patch ID to a matching bundled fixture copy and execute its full unit test suite."""
   return self._run(case_id,patch_id)
  return reproduce_tests,test_reviewed_patch
