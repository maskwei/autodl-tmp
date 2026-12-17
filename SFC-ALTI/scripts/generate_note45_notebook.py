"""Rebuild Note 45 without losing cell line breaks. Refuse to overwrite edited notebooks."""
import json
from pathlib import Path

NOTEBOOK = json.loads(r'''{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "ssp45-0",
   "metadata": {},
   "source": "# 45 · Fast SSP | BERT SST-2\n从单句 D12 归因到 Test1000。仅在 AutoDL 运行，先看 docs/SSP_45_AUTODL.md。每次只执行一个阶段。默认关闭，不会自动启动下一阶段。\n"
  },
  {
   "cell_type": "code",
   "id": "ssp45-1",
   "metadata": {},
   "source": "import os, sys\nfrom pathlib import Path\nos.environ.setdefault(\"CUBLAS_WORKSPACE_CONFIG\", \":4096:8\")\nroot = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p/\"sfc_alti/ssp_fast\").is_dir()), None)\nif root is None:\n    raise RuntimeError(\"请从 SFC-ALTI 或其子目录启动 Notebook\")\nsys.path.insert(0, str(root))\nfrom sfc_alti.ssp_fast.config import FastConfig\nfrom sfc_alti.ssp_fast.methods import DEFAULT_LOCAL_METHODS\nfrom sfc_alti.ssp_fast.stages import StageRunner\nprint(root)\n",
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "id": "ssp45-2",
   "metadata": {},
   "source": "## 运行设置\n依次选择 exact、preflight、local、pilot、freeze、test1000。summary 可单独离线汇总。pilot 首轮只跑 4 条，检查结果后手动开启 EXPAND。候选名使用完整配置。正式实验读取已批准清单。\n"
  },
  {
   "cell_type": "code",
   "id": "ssp45-3",
   "metadata": {},
   "source": "RUN = False\nSTAGE = \"preflight\"\nRUN_NAME = \"fast_ssp_v2\"\nCANDIDATE = \"M0_P2_ANTI\"\nLOCAL_METHODS = DEFAULT_LOCAL_METHODS\nEXPAND = False\nAPPROVE = False\nTESTS_PASSED = False\nCONFIRM_FULL = False\nSUMMARY_STAGE = \"pilot\"\nCFG = FastConfig(name=RUN_NAME, target_hours=4.0,\n    max_comp_abs_delta=None, max_suff_abs_delta=None,\n    min_input_spearman=None, max_relative_l2=None,\n    session_target_sec=7200, session_reserve_sec=600,\n    alti_root=\"/root/autodl-tmp/transformer-contributions\")\nprint(STAGE, CFG.out, CANDIDATE, LOCAL_METHODS)\n",
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "id": "ssp45-4",
   "metadata": {},
   "source": "## 执行当前阶段\n更改配置后重新运行设置格和下方执行格。更换源代码后重启内核并换新 RUN_NAME。paused 表示到达会话预算，原参数重跑可复用已完成任务。\n"
  },
  {
   "cell_type": "code",
   "id": "ssp45-5",
   "metadata": {},
   "source": "from pprint import pprint\nrunner = StageRunner(CFG, run=RUN, confirm_full=CONFIRM_FULL)\nresult = runner.execute(STAGE, candidate=CANDIDATE, local_methods=LOCAL_METHODS,\n                        expand=EXPAND, approve=APPROVE, tests_passed=TESTS_PASSED,\n                        summary_stage=SUMMARY_STAGE)\npprint(result)\n",
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "id": "ssp45-6",
   "metadata": {},
   "source": "## 查看结果\n主表为官方 AUPC，另存 Note 44 的 MASK 指标。比较时先看共同成功句数和失败记录。只有经过人工审核、通过服务器测试并设置阈值后才能批准 freeze。test1000 需要另外开启 CONFIRM_FULL。\n"
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}''')


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"notebooks/bert_sst2_circuit/45_BERT_Fast_SSP_Test1000.ipynb"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != NOTEBOOK:
        raise FileExistsError(f"Preserve edited notebook before rebuilding: {path}")
    path.write_text(json.dumps(NOTEBOOK, ensure_ascii=False, indent=1)+"\n", encoding="utf8")
