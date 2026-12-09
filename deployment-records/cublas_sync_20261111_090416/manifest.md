# cublas_sync_20261111_090416
Server: autodl-cqa1-079:/root/autodl-tmp/SFC-ALTI. Backup of replaced files: exports/cublas_sync_20261111_090416/before/.
Reason: prepare_dataset_base failed at the accuracy check (CUBLAS_WORKSPACE_CONFIG unset while load_model enables
deterministic algorithms); the earlier prepare_cublas_fix_20261111_085720 package never reached the server.
Files: scripts/prepare_dataset_base.py, scripts/run_dataset_eval.py, scripts/run_seven_methods.py,
scripts/dataset_full_pipeline.py, tests/test_dataset_profile.py, notebooks/bert_imdb_circuit/24_BERT_IMDB_Full_Pipeline.ipynb.
Verified: remote sha256 == local (remote_after.txt); server unit tests tests.test_dataset_profile + test_result_paths: 26 OK.
