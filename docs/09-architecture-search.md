# 9. Searching architectures with Optuna

The rest of these docs are about *building* a pipeline: picking components, composing them,
getting the shapes right. This chapter is about what to do once you have more than one plausible
pipeline and no principled way to pick between them by staring at the code.

## 9.1 Why search instead of guess

Every component in this library trains on a frozen cache. That means a training run costs
seconds to low minutes, not hours. Once a run is that cheap, hand-tuning stops being a reasonable
default — you can no longer claim you picked a width, a learning rate, or a gating mechanism by
intuition when checking twenty options would have cost a coffee. [Optuna](https://optuna.org)
is the tool this course uses to hand that search to an algorithm and read what comes back,
including the parts that are disappointing.

This is not about hyperparameter tuning as a ritual. It is about treating "which architecture" as
one more axis you search rather than one you assume.

## 9.2 The cheapest baseline: no training at all

Before spending a single epoch, ask whether the embeddings already separate your classes on their
own. A **nearest-centroid / cosine-similarity classifier** needs no training loop and takes
seconds even on the full cache:

```python
import torch

def cosine_centroid_baseline(train, test, n_classes: int) -> float:
    """Classify by cosine similarity to each class's mean embedding. No gradient step anywhere."""
    embeds = torch.stack([torch.as_tensor(e) for e in train["embed"]])  # (N, dim), already 1D per item
    labels = torch.as_tensor(train["label"])
    centroids = torch.stack([embeds[labels == k].mean(0) for k in range(n_classes)])  # (K, dim)
    centroids = torch.nn.functional.normalize(centroids, dim=-1)

    test_embeds = torch.nn.functional.normalize(
        torch.stack([torch.as_tensor(e) for e in test["embed"]]), dim=-1
    )
    preds = (test_embeds @ centroids.T).argmax(-1)
    return (preds == torch.as_tensor(test["label"])).float().mean().item()
```

(If your items are chunked — `(chunks, dim)` — mean-pool over the chunk axis first, the same
reduction `MaskedMeanAggregator` performs, before computing centroids.)

This number is a **floor**, not a target: if a trained pipeline cannot clear it, the problem is
almost never the architecture — it is more likely the label quality, the encoder choice, or a
data-loading bug. Running this before writing a single `NeuralNet` call catches those problems
before they get mistaken for an architecture result three hours later. It also gives you a second,
independent number to read the trained baseline of the next section against.

## 9.3 A trained baseline

A search without a trained baseline is unreadable. If you do not know what the simplest possible
pipeline scores, you cannot tell whether the search's best trial found something or only matched
what a plain head already does.

The baseline is one point of the search space: the simplest configuration in it.

```python
BASELINE = {"mechanism": "plain", "hidden": 128, "lr": 1e-3}
```

§9.5 runs it as the first trial of the study, through the same function as every other trial, so
it is trained and scored on the same split and metric as the trials it is read against.

**Once is the default.** Training is partly stochastic: the same configuration from another seed
lands a little elsewhere, most of all after a short run on little data. Running the baseline
again shows how far apart two runs land, and whether that is worth its price depends on what a
run costs:

- A run of seconds: run it three times. It costs almost nothing, and you see the spread.
- A run of minutes: run it once. Three runs of everything turn a study of twenty minutes into one
  of an hour, and the hour rarely tells you more than the twenty minutes did.

Repeat an expensive run only when the repeat adds something you need (two candidates so close
that the choice between them hangs on it) and you choose to spend the time on it. More epochs and
more data also narrow the band a result lands in, and they improve the model while they do.

## 9.4 The search space

In Optuna the space is a function: each call to `trial.suggest_*` names an axis and its range,
and returns the value this trial gets. `suggest_categorical` for a choice, `suggest_float` and
`suggest_int` for a range, with `log=True` where the scale is multiplicative:

```python
import optuna

MAX_EPOCHS = 200  # a ceiling, not a fixed count — see §9.5


def space(trial: optuna.Trial) -> dict:
    config = {
        "mechanism": trial.suggest_categorical("mechanism", ["plain", "gate", "highway", "moe"]),
        "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "epochs": MAX_EPOCHS,
    }
    if config["mechanism"] == "moe":
        config["n_experts"] = trial.suggest_categorical("n_experts", [2, 4, 8])
        config["expert_hidden"] = trial.suggest_categorical("expert_hidden", [64, 128])
    return config
```

Two things worth naming explicitly:

- **Include the axes that could confound the comparison you actually care about.** If the
  question is "does `moe` beat `plain`?", `hidden` and `lr` must be searched *alongside*
  `mechanism` — otherwise a difference you attribute to the mechanism might just be an unlucky
  learning rate.
- **A conditional axis is suggested only where it is read.** `n_experts` only matters when
  `mechanism == "moe"`, so it sits under that `if`: a trial with another mechanism never samples
  it, and the trials frame of §9.6 leaves it empty there. An axis that is suggested on every
  trial but read on some spends trials on a value nothing used.

## 9.5 The objective function

Optuna calls one function per trial: it takes the `trial`, builds and trains a model for the
configuration that trial suggests, and returns the score. Build everything inside it, from the
cache load down to the optimizer, so that no trial inherits state from the one before.

The block uses `space`, `MAX_EPOCHS` and `BASELINE` from §9.3 and §9.4. `TRAIN_CACHE` and
`TEST_CACHE` stand for the two cache directories you built (one per split); each item holds
`(chunks, dim)` vectors, which is why the pipeline starts with an aggregator, which reads the
mask of the `Padded` batch `DynamicPadding` returns. A cache with one vector per item drops
`MaskedMeanAggregator()` and passes `padder=torch.stack`.

The objective can use `Trainer` directly rather than hand-rolling the loop: `log_dir` is
computed but never created on disk unless something actually writes to it, and `progress=False`
drops the `tqdm` bars, which is what makes constructing dozens of `Trainer`s in a row — one per
trial — cheap:

```python
import time
from pathlib import Path

import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader

from vectormesh import VectorCache
from vectormesh.components import (
    DynamicPadding,
    Gate,
    Highway,
    MaskedMeanAggregator,
    MoE,
    NeuralNet,
    Serial,
)
from vectormesh.components.metrics import Accuracy
from vectormesh.data import Collate, OneHot
from vectormesh.training import Trainer, TrainerSettings

TRAIN_CACHE = Path("artefacts/my_dataset_train")  # one directory per split
TEST_CACHE = Path("artefacts/my_dataset_test")


def moe(dim: int, cfg: dict) -> MoE:
    experts = [NeuralNet([dim, cfg["expert_hidden"]], dim) for _ in range(cfg["n_experts"])]
    return MoE(experts, hidden_size=dim, out_size=dim)


MECHANISMS = {
    "plain": lambda dim, cfg: nn.Identity(),
    "gate": lambda dim, cfg: Gate(dim),
    "highway": lambda dim, cfg: Highway(NeuralNet(dim, dim), hidden_size=dim),
    "moe": moe,
}


def objective(trial: optuna.Trial) -> float:
    config = space(trial)
    train = VectorCache.load(TRAIN_CACHE)
    test = VectorCache.load(TEST_CACHE)
    dim, n_classes = train.dim, train.num_classes

    oh = OneHot(num_classes=n_classes, label_col="label", target_col="onehot")
    col = Collate(embedding_col="embed", target_col="onehot", padder=DynamicPadding())
    tr = DataLoader(train.dataset.map(oh), batch_size=64, shuffle=True, collate_fn=col)
    te = DataLoader(test.dataset.map(oh), batch_size=64, shuffle=False, collate_fn=col)

    torch.manual_seed(trial.number)  # a trial that repeats a configuration gets another seed
    mechanism = MECHANISMS[config["mechanism"]](dim, config)
    model = Serial([
        MaskedMeanAggregator(),
        mechanism,
        NeuralNet([dim, config["hidden"]], n_classes),
    ])

    settings = TrainerSettings(
        epochs=config["epochs"],  # a ceiling -- early stopping below decides the real length
        metrics=[Accuracy()],
        optimizer_kwargs={"lr": config["lr"]},
        logdir=Path("artefacts/trials").absolute(),  # never created unless save=True fires
        train_steps=len(tr),
        valid_steps=len(te),
        scheduler_kwargs={"factor": 0.5, "patience": 5},
        earlystop_kwargs={"save": False, "verbose": False, "patience": 15},
    )
    trainer = Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=tr,
        validdataloader=te,
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
        progress=False,  # optuna logs one line per finished trial
    )
    start = time.perf_counter()
    result = trainer.loop()
    trial.set_user_attr("train_seconds", time.perf_counter() - start)
    trial.set_user_attr("n_params", sum(p.numel() for p in model.parameters()))
    trial.set_user_attr("stopped_epoch", result.stopped_epoch)
    return result.metric_dict["Accuracy"]


study = optuna.create_study(
    study_name="mechanism-search",
    storage="sqlite:///artefacts/search.db",
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=0),
    load_if_exists=True,
)
if not study.trials:
    study.enqueue_trial(BASELINE, user_attrs={"role": "baseline"})
study.optimize(objective, n_trials=24)
```

`enqueue_trial` puts the baseline at the front of the queue: the first trial runs `BASELINE`
instead of a configuration the sampler picks, and carries the role `baseline`. After it, the
sampler (TPE, Optuna's default) picks each next configuration from what the finished trials
scored.

`result` is the trial's best epoch by validation loss, not its last one: `loop()` ends on that
epoch's weights and reports its metrics, and `result.stopped_epoch` says where the trial stopped.

Worth knowing: this `EarlyStopping` tracks *validation loss*, not the metric you return to Optuna
(`accuracy` here). For a classification head with `CrossEntropyLoss` the two move together
closely enough that this rarely changes which trial wins. Where your task's loss and headline
metric can diverge, stop on the metric itself:
`earlystop_kwargs={"monitor": "Accuracy", "mode": "max", "patience": 15}`
([§6.4](06-training.md#64-trainersettings-worth-knowing)).

The mechanism axis reads from `vectormesh.components` — `Skip → Gate → Highway → MoE` is
exactly the ladder of increasingly expressive conditional computation from
[Core concepts §1.6](01-core-concepts.md#16-composition-over-configuration) and
[Teaching path](08-teaching-path.md#notebook-3--3_moeipynb-conditional-computation). Searching
"which mechanism" is a direct instance of that ladder, not a special case.

**On the epoch budget:** set `epochs` in the search space to a generous *ceiling* (large enough
that no config would plausibly still be improving at that point), and let the
`ReduceLROnPlateau` scheduler plus `earlystop_kwargs` decide the *actual* stopping point per
trial. A fixed, guessed epoch count silently under-trains some configs and over-trains others —
and that difference then looks like an architecture effect when it is really a training-budget
artefact. [`docs/06-training.md §6.4`](06-training.md#64-trainersettings-worth-knowing) covers
the same pattern: early-stop patience must exceed the scheduler's patience, or you stop before a
reduced learning rate gets a chance to help.

Want to stop a trial that is clearly losing before it reaches its last epoch? Create the study
with a pruner (`pruner=optuna.pruners.MedianPruner()`) and report every epoch from a reporter
passed into the `Trainer(...)` call above:

```python
def to_optuna(epoch, train_loss, test_loss, metric_dict):
    trial.report(metric_dict["Accuracy"], step=epoch)
    if trial.should_prune():
        raise optuna.TrialPruned()

trainer = Trainer(..., reporters=[to_optuna])
```

The other reporters are in the [reporters cookbook](10-reporters.md).

## 9.6 Reading a search one axis at a time

The temptation is to read off the winning row and stop. Resist it — a single top row cannot tell
you *why* it won. Instead, look at how the metric varies along each axis separately:

```python
df = study.trials_dataframe()
for axis in ("mechanism", "hidden", "lr"):
    print(f"\n{axis}")
    print(df.groupby(f"params_{axis}")["value"].agg(["count", "min", "mean", "max"]))
```

An axis whose groups overlap heavily did not matter for this task — say so, rather than reporting
its "best" value as if it were meaningful. An axis that cleanly separates groups is the actual
finding. `optuna.visualization.plot_parallel_coordinate(study)` shows all axes at once,
`plot_slice(study)` one panel per axis, and
`optuna-dashboard sqlite:///artefacts/search.db` serves both in the browser while the search
still runs.

## 9.7 Reading a difference

Read the best trial against the baseline in points, against the no-training floor from §9.2
(which tells you whether there was any signal to find), and against what it costs:

```python
baseline = next(t for t in study.trials if t.user_attrs.get("role") == "baseline")
best = study.best_trial
print(f"baseline            : {baseline.value:.4f}")
print(f"best trial          : {best.value:.4f} ({best.value - baseline.value:+.4f})")
print(f"floor (no training) : {cosine_floor:.4f}")
for name in ("n_params", "train_seconds"):
    print(f"{name:<20}: {baseline.user_attrs[name]:.0f} -> {best.user_attrs[name]:.0f}")
```

The best of twenty-four trials is partly a lucky draw: the highest of many numbers sits a little
above what that configuration scores on another seed. How much that matters depends on the
difference. Three points over the baseline with every `moe` trial above every `plain` one is a
finding as it stands. A few tenths of a point is the size two runs of one configuration differ
by; there the honest reading is "about the same", and the cheaper model wins.

Running the winner again follows the rule of §9.3: when a run takes seconds, do it; when it
takes minutes, do it only if a decision hangs on it and you choose to spend the time. The same
configuration goes back into the queue and gets another seed, because the seed is the trial
number:

```python
for _ in range(2):
    study.enqueue_trial(best.params, user_attrs={"role": "rerun"})
study.optimize(objective, n_trials=2)
```

Report what you ran: one number where you ran once, the mean ± the standard deviation where
you repeated. Also weigh the cost: a mechanism that wins by a fraction of a point but adds
several times the parameters is not obviously worth adopting, even if the win is real.

## 9.8 Logging: the study is the log

The `storage` of the study is a sqlite file that holds every trial: its parameters, its score,
its state, and whatever `set_user_attr` added (the role, the seconds, the parameter count). There
is nothing to log beside it. A question you think of later is answered from
`study.trials_dataframe()`, as long as the trial logged what the question needs — so log more
than the objective.

The study is written by the one process that runs `study.optimize`. Several processes that write
to one sqlite file at once block or corrupt it; a search over several machines needs a database
server as its storage (a PostgreSQL or MySQL URL in place of the sqlite one).
`optuna-dashboard sqlite:///artefacts/search.db` only reads, so it runs beside the search.

`optuna` is not a `vectormesh` dependency — this is a plain script-level call, same as every
backend in the [reporters cookbook](10-reporters.md).

## 9.9 Stopping and going on

A budget in minutes is often easier to keep than a number of trials: `study.optimize(objective,
timeout=20 * 60)` stops after the trial that is running when twenty minutes are up. Ctrl-C stops
by hand. Either way every finished trial is in the storage, and because the study was created
with `load_if_exists=True`, running the script again goes on where it stopped: the sampler reads
the trials that are there, and the baseline is not queued a second time.

Changing the space under a study that already holds trials mixes two questions in one table.
A new space gets a new `study_name`.

## 9.10 Where to see this worked end-to-end

This chapter is deliberately independent of any one dataset or notebook, so it stays correct while
courses around it change. For a worked, currently-maintained walkthrough against real caches and
real search spaces, see `notebooks/1_representation_and_head/04_search.ipynb` and
`notebooks/3_scaling_and_search/03_search_on_a_budget.ipynb` in
[MADS-MachineLearning-course](https://github.com/raoulg/MADS-MachineLearning-course) — if a path
there has moved, search the repository for `optuna`.

---

Next: nowhere — this is the last chapter. Back to [Teaching path](08-teaching-path.md) for the
notebook-by-notebook map, or [README](README.md) for the full reading order.
