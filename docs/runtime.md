# Runtime optimizations

These changes remove repeated CPU work, checkpoint writes, and inference initialization while keeping the research configuration explicit. Training batches, sequence length, fold membership, FGM passes, loss functions, threshold grids, and checkpoint-selection rules are unchanged.

## Reuse exact tokenizer output

`PolarizationDataset` encodes the original tokenizer output once into CPU tensors. Training creates the full dataset before fold iteration and selects fold subsets in their original ID order. Dataset reads then index those tensors instead of tokenizing text again at every epoch.

Persistent caches live in `polar_tokens/` beside the configured Hub directory: with the workspace wrapper this is `../.cache/huggingface/polar_tokens/`. Cache keys include the entire ordered text input, vocabulary, tokenizer class/options/version, special tokens, and truncation length. Writes are atomic and loads reject inconsistent shape/dtype metadata. Changing the text or tokenizer creates a separate cache. Labels remain separate from the text cache.

`cache_tokenization: true` is the default. Set it to `false` in a local config for an uncached comparison. Exact token/label/ID and Torch RNG checks cover cached reads, disk reloads, and fold subsets with repeated indices.

## Calculate threshold scores from counts

Selection and calibration now compute confusion counts across the full threshold grid, then apply the source's scalar tie-breaking loop. They retain strict `>` versus `>=`, initial thresholds, binary versus macro averaging, and sklearn's observed-class behavior on one-class inputs. Scalar comparisons are preserved to avoid changing NumPy's float32/float64 threshold-promotion behavior.

The optimized routines were checked against the original notebook functions and scikit-learn on random, all-zero, all-one, and exact-boundary inputs. Both thresholds and reported scores matched exactly on those checks.

## Save the state needed for evaluation

Best checkpoints contain weights, configuration, tokenizer, and Trainer selection/history metadata. By default, `save_optimizer_state: false` prevents Trainer from repeatedly writing optimizer moments, scheduler, scaler, and RNG snapshots. This does not change updates or best-model selection; optimizer/scheduler state stays live in memory during training. On the approximately 297-million-parameter S1 model, each optimizer snapshot previously occupied about 2.2 GiB in addition to 1.1 GiB of weights.

After each successful fold, the default path also removes that fold's temporary Trainer checkpoint directory; the selected model has already been copied to the final `checkpoints/fold_N_best_model/` location and the temporary weights are duplicates. This limits disk use during later folds. Set `save_optimizer_state: true` to retain the Trainer snapshots, including optimizer state. The manual confirmation runner does not implement interrupted-training resumption, regardless of this option. Existing checkpoints and interrupted runs are not deleted or rewritten by this change.

## Load complete checkpoints efficiently

Inference constructs models without random weight initialization, then strictly assigns every checkpoint parameter. This avoids creating random weights that would immediately be overwritten and avoids copying a second full parameter set during load. Encoder transfer during training retains its checked partial-load behavior. Tiny S1/S2/S3 checkpoint round trips and OOF rebuilds passed; full-model inference timing is not claimed from that check.

## Bounded measurements

The initial benchmark on 384 real Chinese training rows and the installed slow ERNIE tokenizer measured:

| Region | Before | After | Measured factor |
| --- | ---: | ---: | ---: |
| CPU dataset pass, batch 24, workers 0 | 0.0761 s | 0.00220 s | 34.6× |
| S2 selection metrics, 420 rows × 5 labels | 0.466 s | 0.00608 s | 76.6× |
| OOF threshold calibration, 420 rows × 5 labels | 1.329 s | 0.000717 s | 1,853× |

Token cache construction took 0.090 s and warm disk reload took 0.029 s on this subset. CPU measurements are medians of three repetitions and describe those regions only.

The actual 20-layer ERNIE benchmark used one warmup plus three timed FGM/SoftTriple/AdamW steps for each input path on the RTX 4060 Laptop GPU, batch 24, length 96, bf16. Losses matched exactly. Step times were approximately **0.70 s before and 0.71 s after** token caching, so that short check did **not** establish a GPU-step speedup. Peak allocated device memory was about 7.52 GiB. Checkpoint saving and evaluation were excluded from that GPU-step measurement; their overhead reductions are separate.

A fused AdamW candidate was also checked separately. It exceeded the chosen parameter-parity tolerance after four bounded steps, so it is **not enabled**. The package continues using the original optimizer execution path; no unverified attention, compiler, precision, or optimizer-kernel switch is applied.

Reports are under `../outputs/refactor-validation/runtime-optimization-01/`. The two-step-per-config GPU smoke report is `../outputs/refactor-validation/runtime-smoke-01/smoke-report.json`. These checks do not establish full-score reproduction or an overall wall-clock speedup for all folds.

Further parity checks compared uncached inputs plus full optimizer snapshots with cached inputs plus model-only saves. For both S1 and S2, two consecutive tiny-model folds ran two steps each and produced **exactly identical best model weights**; S1's loss-center tensors also matched. This verifies that these changes did not consume a different training RNG sequence across the checked folds. Results are in `../outputs/refactor-validation/runtime-training-parity-01/parity.json`. A separate check compared every token and label for all **4,280 public training rows** and verified cache invalidation for changed text, row count, and maximum length.

## Re-run the checks

From the repository root with the checked environment active and workspace cache variables set:

```bash
python scripts/benchmark_runtime.py \
  --data-dir ../data-public \
  --output-dir ../outputs/runtime-benchmark-new

# Optional: cached full encoder, one warmup + three measured steps per path.
python scripts/benchmark_runtime.py \
  --data-dir ../data-public \
  --output-dir ../outputs/runtime-gpu-benchmark-new \
  --gpu full --steps 3
```

Each output directory must be new. Full-model benchmarking uses `local_files_only=True`, so it never downloads the model or touches the owner confirmation outputs. Run timing checks with the GPU otherwise idle.
