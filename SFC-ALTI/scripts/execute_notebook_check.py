#!/usr/bin/env python3
import os
from pathlib import Path
import sys
import json
import time
import uuid
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfc_alti.io_utils import ROOT,write_json

def main():
    from jupyter_client import KernelManager
    path=ROOT/'notebooks/01_SFC_Guided_ALTI.ipynb'
    notebook=json.loads(path.read_text())
    runtime=ROOT/'cache/jupyter';runtime.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',
        HF_HOME=str(ROOT/'cache/huggingface'),MPLCONFIGDIR=str(ROOT/'cache/matplotlib'),
        JUPYTER_RUNTIME_DIR=str(runtime))
    manager=KernelManager(kernel_name='feature-circuits-uv',connection_file=str(runtime/(uuid.uuid4().hex+'.json')))
    client=None;executed=0;counts=[]
    try:
        manager.start_kernel(cwd=str(ROOT),env=env,extra_arguments=['--HistoryManager.hist_file=:memory:'])
        client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=45)
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type']!='code':continue
            msg_id=client.execute(''.join(cell['source']),store_history=False,allow_stdin=False,stop_on_error=True)
            deadline=time.monotonic()+180;cell['outputs']=[]
            while time.monotonic()<deadline:
                msg=client.get_iopub_msg(timeout=45)
                if msg.get('parent_header',{}).get('msg_id')!=msg_id:continue
                typ=msg['msg_type'];content=msg['content']
                if typ=='execute_input':cell['execution_count']=content['execution_count']
                elif typ=='stream':cell['outputs'].append({'output_type':'stream','name':content['name'],'text':content['text']})
                elif typ in ['execute_result','display_data']:
                    output={'output_type':typ,'data':content['data'],'metadata':content.get('metadata',{})}
                    if typ=='execute_result':output['execution_count']=content['execution_count']
                    cell['outputs'].append(output)
                elif typ=='error':raise RuntimeError(f'Cell {index}: '+'\n'.join(content['traceback']))
                elif typ=='status' and content['execution_state']=='idle':break
            else:raise TimeoutError(f'Cell {index}')
            reply=client.get_shell_msg(timeout=15)
            if reply['content']['status']!='ok':raise RuntimeError(reply['content'])
            counts.append(index);executed+=1;print(f'Notebook cell {index}: passed',flush=True)
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n')
        result={'passed':True,'notebook':str(path),'kernel':'feature-circuits-uv','code_cells_executed':executed,
                'cell_indexes':counts,'original_jupyter_service_restarted':False}
        write_json(ROOT/'logs/notebook_validation.json',result);print(result)
    finally:
        if client:client.stop_channels()
        manager.shutdown_kernel(now=True)
if __name__=='__main__':main()
