from pathlib import Path
import ast,asyncio
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
root=Path("/root/autodl-tmp/SFC-ALTI")
source=root/"notebooks/03_Official_ALTI_Comp_Suff.ipynb"
nb=nbformat.read(source,as_version=4)
shell=InteractiveShell.instance()
async def execute():
    count=0
    for cell in nb.cells:
        if cell.cell_type!="code":continue
        count+=1
        with capture_output() as captured:
            result=await shell.run_cell_async(cell.source,store_history=False)
        if result.error_before_exec:raise result.error_before_exec
        if result.error_in_exec:raise result.error_in_exec
        cell.execution_count=count
        cell.outputs=[]
        if captured.stdout:
            cell.outputs.append(nbformat.v4.new_output("stream",name="stdout",text=captured.stdout[-12000:]))
        if captured.stderr:
            cell.outputs.append(nbformat.v4.new_output("stream",name="stderr",text=captured.stderr[-2000:]))
        for rich in captured.outputs[-4:]:
            cell.outputs.append(nbformat.v4.new_output("display_data",data=rich.data,metadata=rich.metadata))
    nbformat.validate(nb)
    dest=root/"logs/official_protocol_executed.ipynb"
    nbformat.write(nb,dest)
    print("Executed all Notebook cells with target Python/IPython:",dest)
asyncio.run(execute())
