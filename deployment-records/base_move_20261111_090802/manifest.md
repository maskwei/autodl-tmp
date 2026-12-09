# base_move_20261111_090802
Server autodl-cqa1-079:/root/autodl-tmp/SFC-ALTI. All IMDB results now under results/bert_topk/bert_imdb/ (base = TopK root).
Code: dataset_profile.base_dir -> results/bert_topk/bert_<dataset>; dataset_adapter Workspace.base follows; docstrings, tests, notebook.
Data moved: results/bert/bert_imdb/{manifest,data_partitions,dev_pool,eval_rows_official,eval_rows_balanced,data_protocol}.json
-> results/bert_topk/bert_imdb/ (old dir removed after the move; copy kept in exports/base_move_20261111_090802/old_base_results_bert_bert_imdb/).
Code backup on server: exports/base_move_20261111_090802/before/; local backup: F:\tmp\bert_imdb_base_move_local\.
Verified: remote sha256 == local; server tests 26 OK; base_dir/alti_dir resolve to bert_topk/bert_imdb.
