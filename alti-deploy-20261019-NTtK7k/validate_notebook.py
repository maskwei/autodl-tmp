import json,os,pathlib,sys,time
from jupyter_client import KernelManager
root=pathlib.Path('/root/autodl-tmp/transformer-contributions')
path=root/'SFC_ALTI_start.ipynb'
nb=json.loads(path.read_text())
env=os.environ.copy()
env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MPLBACKEND='Agg')
km=KernelManager(kernel_name='feature-circuits-uv')
client=None
executed=0
try:
    km.start_kernel(cwd=str(root),env=env,extra_arguments=['--HistoryManager.hist_file=:memory:'])
    client=km.blocking_client()
    client.start_channels()
    client.wait_for_ready(timeout=40)
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code':continue
        msg_id=client.execute(''.join(cell['source']),store_history=False,allow_stdin=False,stop_on_error=True)
        deadline=time.monotonic()+90
        cell['outputs']=[]
        while time.monotonic()<deadline:
            message=client.get_iopub_msg(timeout=45)
            if message.get('parent_header',{}).get('msg_id')!=msg_id:continue
            typ=message['msg_type'];content=message['content']
            if typ=='execute_input':cell['execution_count']=content['execution_count']
            elif typ=='stream':cell['outputs'].append(dict(output_type='stream',name=content['name'],text=content['text']))
            elif typ in ['display_data','execute_result']:
                output=dict(output_type=typ,data=content['data'],metadata=content.get('metadata',{}))
                if typ=='execute_result':output['execution_count']=content['execution_count']
                cell['outputs'].append(output)
            elif typ=='error':raise RuntimeError(f'Notebook cell {i}: '+ '\n'.join(content['traceback']))
            elif typ=='status' and content['execution_state']=='idle':break
        else:raise TimeoutError(f'Notebook cell {i} exceeded 90 seconds')
        reply=client.get_shell_msg(timeout=15)
        if reply['content']['status']!='ok':raise RuntimeError(reply['content'])
        executed+=1
        print(f'Notebook cell {i}: passed',flush=True)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
    result=dict(passed=True,kernel='feature-circuits-uv',code_cells_executed=executed,notebook=str(path))
    (pathlib.Path(sys.argv[1])/'notebook.validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
finally:
    if client:client.stop_channels()
    km.shutdown_kernel(now=True)
