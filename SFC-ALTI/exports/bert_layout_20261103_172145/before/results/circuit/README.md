# Circuit results

Store circuit experiments under `results/circuit/<model_dataset>/<circuit_type>/<run_id>/`.

For BERT SST-2:

```text
results/circuit/bert_sst2/
  module_aware_circuit/<run_id>/
  concept_specific_circuit/<run_id>/
```

Both circuit runners use `Workspace.circuit_base`. Notebooks 17 and 18 use the
same root for results, source runs, frozen configurations and command logs.
Future circuit workflows should follow this layout.

Existing model, SAE checkpoints, selection and dataset inputs remain under
`results/bert_sst2/` and are read through `Workspace.base`.
Historical run artifacts retain their recorded paths, code hashes and identities;
the migration does not rewrite scientific results. A rerun after a code change
still requires a fresh run ID under the existing identity guard.
