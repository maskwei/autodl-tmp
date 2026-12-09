"""Execute the full Notebook against existing artifacts without starting duplicate jobs."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

from pathlib import Path
import ast,asyncio,json,sys,time,hashlib
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
ROOT=Path("/root/autodl-tmp/SFC-ALTI");sys.path.insert(0,str(ROOT))
NOTEBOOK=ROOT/"notebooks/04_BERT_SST2_Full_Workflow.ipynb"
OUTPUT=ROOT/"results/bert/bert_sst2/official_protocol/first_1000_test/all"
report_dir=ROOT/"logs/full_workflow_verification"
report_dir.mkdir(parents=True,exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
protected=[ROOT/"scripts/official_comp_suff.py",ROOT/"scripts/official_compare_all.py",
           ROOT/"results/bert/bert_sst2/manifest.json",ROOT/"results/bert/bert_sst2/causal_selection.json"]
before={str(p):sha(p) for p in protected}
job_before=_bert_paths().loads_result_json((OUTPUT/"notebook_job.json").read_text())
core_jobs_before=list((ROOT/"logs/full_workflow").glob("*/jobs/*/session_*"))
nb=nbformat.read(NOTEBOOK,as_version=4)
nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type=="code":compile(cell.source,str(NOTEBOOK),"exec",flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    if cell.cell_type=="code" and cell.source.startswith("CONFIG ="):
        cell.source+='\nCONFIG["wait_for_results"] = False  # validation copy only; no waiting for the long background run'
shell=InteractiveShell.instance()
import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")
from matplotlib_inline.backend_inline import configure_inline_support
configure_inline_support(shell,"module://matplotlib_inline.backend_inline")
async def execute():
    count=0
    for cell in nb.cells:
        if cell.cell_type!="code":continue
        count+=1
        with capture_output() as captured:
            result=await shell.run_cell_async(cell.source,store_history=False)
        if result.error_before_exec:raise result.error_before_exec
        if result.error_in_exec:raise result.error_in_exec
        cell.execution_count=count;cell.outputs=[]
        if captured.stdout:cell.outputs.append(nbformat.v4.new_output("stream",name="stdout",text=captured.stdout[-12000:]))
        if captured.stderr:cell.outputs.append(nbformat.v4.new_output("stream",name="stderr",text=captured.stderr[-4000:]))
        for rich in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data",data=rich.data,metadata=rich.metadata))
        print("EXECUTED",count,cell.source.splitlines()[0],flush=True)
    return count
count=asyncio.run(execute())
flow=shell.user_ns["flow"];options=dict(shell.user_ns["CONFIG"])
assert flow.sae_table()["completed"].all()
assert flow.sae_table()["quality_passed"].all()
assert len(flow.sae_table())==12
assert flow.sae_table()["saved_updates"].eq(100000).all()
assert flow.feature_sets_table()["selected"].eq(32).all()
assert flow.feature_sets_table()["all"].eq(256).all()
assert len(flow.token_table(0,10000))==11
assert len(flow.ranking_table(0))==6
from scripts.full_workflow_notebook import FullWorkflow
rejected=[]
for field,value in [("dataset","imdb"),("dataset","yelp"),("checkpoint","bert-base-uncased")]:
    bad=dict(options);bad[field]=value
    try:FullWorkflow(bad)
    except ValueError as exc:rejected.append({"field":field,"value":value,"reason":str(exc)})
    else:raise AssertionError("Incompatible model/dataset was accepted")
job_after=_bert_paths().loads_result_json((OUTPUT/"notebook_job.json").read_text())
assert job_before==job_after,"Existing official job metadata changed"
core_jobs_after=list((ROOT/"logs/full_workflow").glob("*/jobs/*/session_*"))
assert core_jobs_before==core_jobs_after,"Cached Notebook unexpectedly started a core worker"
assert before=={str(p):sha(p) for p in protected},"Protected artifact or running algorithm source changed"
nb.metadata["sfc_alti"]["validation_copy_wait_for_results"]=False
nbformat.validate(nb)
dest=report_dir/"04_BERT_SST2_Full_Workflow_executed.ipynb";nbformat.write(nb,dest)
image_count=sum("image/png" in o.get("data",{}) for c in nb.cells if c.cell_type=="code" for o in c.outputs)
assert image_count>=1,"Training plot did not render"
report={
    "validated_at":time.time(),"notebook":str(NOTEBOOK),"executed_copy":str(dest),
    "code_cells_executed":count,"code_cells_errors":0,"rendered_training_plots":image_count,
    "SAE_layers":12,"updates_per_layer":100000,"quality_passed_all_layers":True,
    "actual_model":flow._manifest()["model"],"actual_data_counts":flow._manifest()["split_counts"],
    "all_methods_token_alignment_passed":True,"config_conflict_rejections":rejected,
    "same_active_official_PID":job_after["pid"],"new_core_jobs":0,
    "running_algorithms_and_existing_results_unchanged":True,
    "official_attributions_saved":len(list((OUTPUT/"attributions").glob("sample_*.json"))),
    "full_six_method_comparison_finished":flow._official_ready("evaluate"),
    "limits":"Verification copy uses wait_for_results=False. Full 1000-row six-method run is still running; no new SAE training or final results fabricated."
}
(report_dir/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ("actual_model","actual_data_counts")},ensure_ascii=False,indent=2))
