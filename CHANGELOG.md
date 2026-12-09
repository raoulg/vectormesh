# Changelog

## 0.20.0

### Added

- **Parameter groups for fine-tuning.** `Trainer(..., param_groups=...)` takes a function that
  builds the optimizer's parameter groups from the model, so a pretrained part can train at a
  smaller learning rate than a fresh head:
  `param_groups=lambda m: [{"params": m.encoder.parameters(), "lr": 1e-5}, {"params": m.head.parameters()}]`.
  `optimizer_kwargs` are the defaults of every group, as in torch. The default, `None`, builds
  the optimizer on `model.parameters()`. An empty result raises `VectorMeshError` when the
  `Trainer` is built.
- **A scheduler stepped per optimizer step.** `TrainerSettings.scheduler_interval` is `"epoch"`
  (the default) or `"step"`, the names PyTorch Lightning uses. With `"step"` the scheduler steps
  after every `optimizer.step()`, which is how warmup, one-cycle and cosine schedules count;
  with `"epoch"` it steps once per epoch after validation. `ReduceLROnPlateau` with `"step"`
  raises `VectorMeshError` when the `Trainer` is built, since it steps on the validation loss.
- [Training §6.7](docs/06-training.md#67-fine-tuning-two-learning-rates-and-a-per-step-schedule):
  fine-tuning with two learning rates and a warmup-then-cosine schedule, as an example that runs
  in the tests.

## 0.19.3

### Changed

- **The search chapter is written for Optuna.** [Chapter 9](docs/09-architecture-search.md)
  searches with a study: the space is a function of the trial, so a conditional axis is sampled
  only where it is read; the baseline is the first trial; the sqlite storage of the study is the
  log; `timeout` and `load_if_exists` stop a search and go on with it. Its examples run in the
  tests against a real study. `vectormesh_search_method` and the `search` prompt follow it.
- **Repeating a run is a choice, not a rule.** The baseline runs once and the winner is not run
  again by default. A run of seconds can be repeated to see how far two runs land apart; a run of
  two minutes or more is repeated only when a decision hangs on it and the student chooses to
  spend the time. A difference is read in points against the baseline, beside its cost, and no
  longer in units of the baseline's standard deviation.
- `vectormesh_search_budget` takes `repeats` (default 1) in place of `seeds_for_rerun`
  (default 3), and says what repeating would cost in trials.

## 0.19.2

### Changed

- **The design coach is a map, not a gate.** `vectormesh_design_checklist` opens any stage in
  any order, and recording a stage returns the roadmap, not the next stage's table. Its tables
  offer their questions as a choice: the assistant asks the one or two a student can answer
  now, may build a small model for a student who is stuck, and code may be written at any
  point. The server sends the same stance as its instructions, and the `design` and `search`
  prompts follow it. A course's own instructions for coaching or for running a search decide
  where they differ.
- The stage tables no longer name Ray Tune or mlflow; `vectormesh_search_method` says which of
  its steps hold for any search library and which are written for Ray Tune.

## 0.19.1

### Fixed

- **Files are read and written as UTF-8 on every platform.** Cache metadata, `LabelEncoder`
  files, the JSONL that `aktes_threshold` loads and the staged `metadata.json` of a push name
  `encoding="utf-8"`. Without it Windows decodes them with its code page (cp1252), which garbles
  or rejects the Dutch text of the aktes. A test fails on any text-mode `open`,
  `read_text`, `write_text` or `subprocess(..., text=True)` without an encoding.

## 0.19.0

### Added

- **Early stopping on a metric.** `earlystop_kwargs` takes `monitor` and `mode`, as Keras and
  Lightning do: `monitor` is `"test_loss"` (the default) or the name of a metric in
  `metric_dict`, `mode` is `"min"` or `"max"`. To stop on accuracy:
  `earlystop_kwargs={"monitor": "Accuracy", "mode": "max", "patience": 10}`. The best epoch,
  the restored weights and `TrainResult.epoch` follow the monitored quantity. `mode` defaults to
  `"min"` for `"test_loss"` and is required for a metric. A `monitor` that is not one of the
  Trainer's metrics raises `VectorMeshError` when the `Trainer` is built.
- `EarlyStopping.monitor` and `EarlyStopping.mode`.

### Changed

- `delta` is a minimum improvement in the monitored direction: in `"max"` mode a value must
  exceed the best by more than `delta`.
- `EarlyStopping.best_loss` is `EarlyStopping.best_value`, and `EarlyStopping.__call__` takes
  `(value, model)`; `val_loss_min` is gone.
- `ReduceLROnPlateau` still steps on the validation loss, whatever early stopping monitors.

## 0.18.0

### Fixed

- **Padding is marked by a mask, not guessed from zeros.** `MaskedMeanAggregator`,
  `RNNAggregator` and `TransformerBlock` took an all-zero chunk for padding. A `Projection` with a
  bias, a `LayerNorm` or attention before them turns padding into non-zero values, so nothing was
  masked: after `Projection(384, 64)` `MaskedMeanAggregator` gave exactly what `MeanAggregator`
  gives, and RNNs and attention ran over padding. `FixedPadding` and `DynamicPadding` now return a
  `Padded` batch, the padded values with a mask of the real chunks, and the mask travels through
  every component, `Serial`, `Parallel` and the connectors to the components that read it.
- **`SparseMoE` learns its routing at `k=1`.** The weight of a chosen expert was a softmax over
  the `k` chosen logits only, which at `k=1` is always 1, so the router got no gradient and never
  changed. Each chosen expert is now weighted by its probability under the softmax over all `N`
  logits, as in the Switch Transformer.
- **Validation metrics and losses are exact when the last batch is shorter.** `Trainer` averaged
  per-batch metric values and losses, so with batches of 32, 32, 32 and 4 the last 4 examples
  weighed a quarter (0.555 reported against 0.570 accuracy on 100 documents). Losses are now
  means per example, and every metric is computed once on the targets and predictions of the
  whole validation pass, which is also exact for F1.

### Added

- `Padded(values, mask)` (`vectormesh.components`), with `.shape`, `.lengths` and `.to(device)`.
  A component called on one runs on `values` and gets `mask` when its `forward` takes one; the
  result is `Padded` while it keeps the sequence axis.
- A `mask` argument on `MaskedMeanAggregator`, `AttentionAggregator` (padding gets weight 0),
  `RNNAggregator`, `LastAggregator` (the last real step), `Attention` (key padding mask),
  `TransformerBlock`, `Recurrent` (runs over the real steps only), `SparseMoE` (routes only real
  positions), and `Skip`, `Highway` and `MoE`, which pass it to the modules they hold.
- `Conv1D.output_mask` and `Pool1D.output_mask`: a window is real when it reads a real position.
- `Connector.connect_mask`, for `Concatenate3D` (a chunk is real in any branch) and
  `ConcatenateSequence` (masks concatenated); `Concatenate2D` and `Stack2D` reject `Padded`.
- `SparseMoE(normalize=True)` rescales the `k` chosen probabilities to sum to 1 (Shazeer 2017,
  Mixtral); it needs `k >= 2`.
- `SparseMoE.aux_loss`, the Switch Transformer load-balancing loss of the last forward pass, and
  `load_balancing_loss(model)`, its sum over a model, for a custom `Step`.

### Changed

- A padder's output is a `Padded` batch, not a tensor. `Serial`, `Parallel`, the connectors,
  `Collate`/`CollateParallel` and `Trainer` handle it as it is; `.shape` works as before. Code
  that indexes or slices the padder's output reads `batch.values` (and `batch.mask`), and a model
  class of your own receives the `Padded` batch in `forward`.
- `MaskedMeanAggregator` raises `VectorMeshError` on a plain tensor: without a mask it cannot
  tell padding from data. Pass a `Padded` batch, or `mask=`.
- On a plain tensor `RNNAggregator`, `AttentionAggregator`, `Attention` and `TransformerBlock`
  treat every position as real; no component reads padding from the values any more.
- `SparseMoE` output at `k=1` is the chosen expert's output times its router probability, not
  the expert's output alone; its dispatch does one host sync per forward pass instead of one per
  expert.

## 0.17.0

### Fixed

- **Early stopping reports the best epoch.** With `earlystop_kwargs` set, `Trainer.loop()`
  returns the `TrainResult` of the epoch with the lowest validation loss and leaves that epoch's
  weights in `trainer.model`, also with `save=False`: `EarlyStopping` copies the `state_dict` in
  memory at every improvement and `loop()` loads it back into the same model object when it ends,
  whether patience ran out or the epoch budget did. vectormesh 0.16.0 and earlier returned the
  metrics and, with `save=False`, the weights of the last epoch, `patience` epochs past the best.
  `save=True` still writes every improvement to `log_dir / "checkpoint.pt"`.
- `trainer.last_epoch` after an early stop is the epoch it stopped at, so a second `loop()`
  numbers its epochs on from there.
- `EarlyStopping(save=True, verbose=True)` logs its first checkpoint without a `TypeError`.

### Added

- `TrainResult.stopped_epoch`: the last epoch that ran, next to `epoch`, the epoch the result
  and the model belong to. Without early stopping the two are equal.
- `EarlyStopping.best_state` (the best epoch's `state_dict`) and `EarlyStopping.improved`
  (whether the last call improved the best loss).

## 0.16.0

### Added

- `Dense(in_size, out_size, norm="none", activation="gelu", dropout=0.0)`: one hidden
  layer (Linear, Norm, Activation, Dropout), typed `(*lead, in_size) -> (*lead, out_size)`.
- `Activation(kind)`: `"gelu"`, `"relu"`, `"tanh"`, `"sigmoid"` or `"none"`, chosen by name
  as `Norm(kind=...)` is; an unknown kind is a `VectorMeshError` that lists the kinds.
- `Design.build(config, **widths)`: the module a config chooses, from the config dataclass
  or from a config a trial drew.

### Changed

- `Design.show(example, **widths)` builds every combination of the options itself. The form
  `Design.show(build, example)` is removed: call `DESIGN.show(example, dim=..., ...)` where
  it was `DESIGN.show(lambda chosen: Module(DESIGN.drawn(chosen), ...), example)`.

## 0.15.0

### Added

- `vectormesh.design`: `Design`, `option`, `axis_of` and `StageShape`. A design is an
  `nn.Module` with one typed method per stage, with `Serial`/`Parallel` compositions inside
  a stage; `@option` marks a stage a search may leave out, and `Design.show` prints the
  shape after every stage for every combination of the options (docs §5.8).

## 0.12.0

### Fixed

- **Long texts keep all their chunks.** `tokenizers` 0.23.1 and 0.23.2 return only the
  first window and one short remainder for `return_overflowing_tokens`, so `Vectorizer`
  and `ChunkedRegexVectorizer` cut every long text to two chunks that cover little more
  than its first context window: at `max_length=512` a 9778-token text became a chunk of
  tokens 0-512 and one of tokens 461-514, and the rest was never embedded. vectormesh
  0.11.0 locked `tokenizers` 0.23.1. vectormesh now requires `tokenizers>=0.23.3` and
  `transformers>=5.16`.
  Caches built with vectormesh 0.11.0 and `tokenizers` 0.23.1/0.23.2 hold truncated
  chunks and should be rebuilt; `VectorCache.get_or_create` reuses a cache folder by tag,
  so delete those folders first. A cache's `chunk_sizes` metadata shows it: no count
  above 2 on a corpus with long texts.
- `RNNAggregator` skips padded chunks: the GRU's final state is the one after an item's
  last real chunk, also when padding sits between real chunks.

### Added

- `ConcatenateSequence` joins branches along the chunk axis,
  `(B, C1, D), (B, C2, D) -> (B, C1+C2, D)`, so a `TransformerBlock` attends across them.

### Changed

- Components belong to a family by the rank they work on (`components/contracts.py`):
  `SequenceComponent`, `RankPolymorphicComponent`, `BaseAggregator`, `Connector`.
  Vectorizers are `ItemVectorizer` or `ChunkedVectorizer`.
- `Gate` and `Highway` are rank-polymorphic; `VectorComponent` is removed.
- `Skip` lives in `components/pipelines.py`, next to `Serial` and `Parallel`.
- Connectors check every branch, not one sampled branch.
- The summed-width axis of `Concatenate2D` and `Concatenate3D` is named `total`.
- Importing vectormesh no longer adds a `logs/dataset.log` sink.
