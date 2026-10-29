# Figure-3 redraw from existing BERT-SST2 results

No training, inference, feature selection, or metric recomputation experiment is run. Saved normalized scores are checked against their saved raw margin means.

Main figure: mean number of retained position-specific mask coordinates per example. For this position-shared mask, N_position(s) = N_aggregate * token_count(s). Counts include CLS/SEP and all selected coordinates, including inactive coordinates; padding is excluded. An SAE reconstruction error is one vector node at each layer/position.

Because examples have different lengths, x is explicitly an average, not one fixed circuit size. Selection still ties feature IDs across positions; this redraw is not a strict replication of the paper's position-specific thresholded circuits. Recounting changes x only, not the measured intervention or y values.

The detail figure preserves the full-scale companion and labels its restricted y domains; bottom detail panels show only selected features. No confidence intervals are invented.

N=1000; mean valid token count=24.973000; range=4..59.

plot_data.csv is the exact aggregate table underlying every plotted point; plot_metadata.json records source hashes and definitions.
