"""Tests for the training loop: Trainer, TrainerSettings, EarlyStopping, Reporter.

Covers:
  - constructing a Trainer touches no filesystem (log_dir is lazy)
  - a checkpoint save is the only thing that ever creates a directory
  - reporters are plain callables, called once per epoch, in order
  - Trainer.loop() returns a TrainResult
  - param_groups reach the optimizer, each with its own learning rate
  - scheduler_interval steps the scheduler per epoch or per optimizer step
"""

from typing import Any

import pytest
import torch
from pydantic import ValidationError
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vectormesh.training import EarlyStopping, Trainer, TrainerSettings, TrainResult
from vectormesh.types import VectorMeshError


def _dataloaders(
    n: int = 32, dim: int = 4, batch_size: int = 8
) -> tuple[DataLoader, DataLoader]:
    x = torch.randn(n, dim)
    y = torch.randint(0, 2, (n,))
    ds = TensorDataset(x, y)
    return (
        DataLoader(ds, batch_size=batch_size, shuffle=True),
        DataLoader(ds, batch_size=batch_size, shuffle=False),
    )


def _settings(tmp_path, **overrides: Any) -> TrainerSettings:
    train_dl, valid_dl = _dataloaders()
    kwargs: dict[str, Any] = {
        "epochs": 2,
        "metrics": [],
        "logdir": tmp_path,
        "train_steps": len(train_dl),
        "valid_steps": len(valid_dl),
        "earlystop_kwargs": None,
        "scheduler_kwargs": None,
    }
    kwargs.update(overrides)
    return TrainerSettings(**kwargs)


def _trainer(tmp_path, **trainer_kwargs: Any) -> Trainer:
    train_dl, valid_dl = _dataloaders()
    model = nn.Linear(4, 2)
    settings = _settings(tmp_path)
    trainer_kwargs.setdefault("progress", False)
    return Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        **trainer_kwargs,
    )


def test_loop_returns_trainresult(tmp_path):
    trainer = _trainer(tmp_path)
    result = trainer.loop()
    assert isinstance(result, TrainResult)
    assert result.epoch == 1  # 2 epochs, 0-indexed -> last is 1
    assert isinstance(result.train_loss, float)
    assert isinstance(result.test_loss, float)


def test_settings_construction_touches_no_filesystem(tmp_path):
    logdir = tmp_path / "does-not-exist-yet"
    _settings(logdir.parent, logdir=logdir)
    assert not logdir.exists()


def test_trainer_construction_creates_no_directory(tmp_path):
    """Constructing a Trainer -- even inside a loop that builds one per ray
    trial -- must not touch disk on its own."""
    trainer = _trainer(tmp_path)
    assert not trainer.log_dir.exists()
    before = list(tmp_path.iterdir())
    trainer.loop()
    after = list(tmp_path.iterdir())
    # no early stopping, no reporters that write files -> nothing appeared
    assert before == after == []


def test_early_stopping_creates_directory_only_on_save(tmp_path):
    train_dl, valid_dl = _dataloaders()
    model = nn.Linear(4, 2)
    settings = _settings(
        tmp_path,
        earlystop_kwargs={"save": True, "verbose": False, "patience": 10},
    )
    trainer = Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        progress=False,
    )
    assert not trainer.log_dir.exists()  # save=True alone doesn't create it
    trainer.loop()
    assert trainer.log_dir.exists()  # first improving epoch did
    assert (trainer.log_dir / "checkpoint.pt").exists()


def test_reporters_called_once_per_epoch_with_resolved_epoch(tmp_path):
    calls = []

    def collect(epoch, train_loss, test_loss, metric_dict):
        calls.append((epoch, train_loss, test_loss, metric_dict))

    trainer = _trainer(tmp_path, reporters=[collect])
    trainer.loop()

    assert len(calls) == 2  # settings.epochs
    assert [c[0] for c in calls] == [0, 1]
    for _, train_loss, test_loss, metric_dict in calls:
        assert isinstance(train_loss, float)
        assert isinstance(test_loss, float)
        assert metric_dict == {}


def test_multiple_reporters_all_called_in_order(tmp_path):
    order = []
    r1 = lambda epoch, tl, vl, m: order.append("first")
    r2 = lambda epoch, tl, vl, m: order.append("second")

    trainer = _trainer(tmp_path, reporters=[r1, r2])
    trainer.loop()

    assert order == ["first", "second"] * 2  # 2 epochs


def test_reporter_protocol_accepts_a_bare_function(tmp_path):
    """No import from vectormesh, no subclassing -- structural typing only."""
    from vectormesh.training.trainer import Reporter

    def to_ray_shaped(
        epoch: int, train_loss: float, test_loss: float, metric_dict: dict[str, float]
    ) -> None:
        pass

    assert isinstance(to_ray_shaped, Reporter)


def test_no_reporters_is_the_default(tmp_path):
    trainer = _trainer(tmp_path)
    assert trainer.reporters == []


def test_progress_false_disables_tqdm_bars(tmp_path):
    """progress=False must hand back the raw iterable, not a tqdm wrapper --
    the whole point is zero overhead per trial, not a silenced tqdm."""
    trainer = _trainer(tmp_path)
    bar = trainer._bar(range(3), colour="#1e4706")
    assert type(bar) is range


def test_progress_true_wraps_in_tqdm(tmp_path):
    from tqdm import tqdm

    trainer = _trainer(tmp_path, progress=True)
    bar = trainer._bar(range(3))
    assert isinstance(bar, tqdm)


def test_early_stopping_lazy_directory(tmp_path):
    """EarlyStopping itself never mkdirs at construction -- only save_checkpoint does."""
    log_dir = tmp_path / "run"
    es = EarlyStopping(log_dir, patience=1, save=True)
    assert not log_dir.exists()
    es.save_checkpoint(0.5, nn.Linear(2, 2))
    assert log_dir.exists()
    assert es.path.exists()


def test_default_optimizer_kwargs_adds_no_regularisation(tmp_path):
    """optimizer_kwargs defaults to {}: Adam gets its own PyTorch defaults."""
    settings = _settings(tmp_path)
    assert settings.optimizer_kwargs == {}
    trainer = _trainer(tmp_path)
    assert trainer.optimizer.defaults["lr"] == 1e-3  # torch.optim.Adam's own default
    assert (
        trainer.optimizer.defaults["weight_decay"] == 0
    )  # torch.optim.Adam's own default


def test_earlystop_kwargs_is_required(tmp_path):
    """No default: a Trainer must state whether it early-stops."""
    train_dl, valid_dl = _dataloaders()
    # built via **kwargs, not literal keywords, so the missing field is a runtime
    # check (the point of this test) rather than something the type checker would
    # also flag statically at the call site.
    kwargs: dict[str, Any] = {
        "epochs": 2,
        "metrics": [],
        "logdir": tmp_path,
        "train_steps": len(train_dl),
        "valid_steps": len(valid_dl),
    }
    with pytest.raises(ValidationError):
        TrainerSettings(**kwargs)


def test_default_step_is_one_forward_pass_per_batch(tmp_path):
    """No custom step: behaviour is unchanged from before Step existed."""
    calls: list[int] = []
    model = nn.Linear(4, 2)
    model.register_forward_hook(lambda *_: calls.append(1))
    train_dl, valid_dl = _dataloaders()
    settings = _settings(tmp_path)
    trainer = Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        progress=False,
    )
    calls.clear()
    trainer.evalbatches()
    assert len(calls) == len(valid_dl)  # exactly one forward pass per eval batch


def test_custom_step_governs_both_train_and_eval_loss(tmp_path):
    """A custom step replaces the loss computation in trainbatches AND
    evalbatches -- test_loss, not just train_loss, reflects it."""
    seen_in_step: list[str] = []

    def doubled_mse(model, x, y):
        seen_in_step.append("step")
        yhat = model(x)
        y_float = torch.nn.functional.one_hot(y, num_classes=2).float()
        return 2 * torch.nn.functional.mse_loss(yhat, y_float)

    def plain_mse(model, x, y):
        yhat = model(x)
        y_float = torch.nn.functional.one_hot(y, num_classes=2).float()
        return torch.nn.functional.mse_loss(yhat, y_float)

    train_dl, valid_dl = _dataloaders()
    model_a, model_b = nn.Linear(4, 2), nn.Linear(4, 2)
    model_b.load_state_dict(model_a.state_dict())  # identical weights

    settings_a = _settings(tmp_path)
    trainer_a = Trainer(
        model=model_a,
        settings=settings_a,
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        step=doubled_mse,
        progress=False,
    )
    settings_b = _settings(tmp_path)
    trainer_b = Trainer(
        model=model_b,
        settings=settings_b,
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        step=plain_mse,
        progress=False,
    )
    assert seen_in_step == []  # nothing ran yet -- both Trainers just constructed

    _, test_loss_a = trainer_a.evalbatches()
    _, test_loss_b = trainer_b.evalbatches()
    assert test_loss_a == pytest.approx(2 * test_loss_b)


def test_custom_step_with_metrics_pays_a_second_forward_pass(tmp_path):
    """Metrics need a plain model(x); a custom step doesn't expose its own
    yhat, so combining the two costs one extra forward pass per eval batch."""
    calls: list[int] = []
    model = nn.Linear(4, 2)
    model.register_forward_hook(lambda *_: calls.append(1))

    def step(model, x, y):
        return nn.functional.cross_entropy(model(x), y)

    train_dl, valid_dl = _dataloaders()
    settings = _settings(tmp_path, metrics=[lambda y, yhat: 0.0])
    trainer = Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        step=step,
        progress=False,
    )
    calls.clear()
    trainer.evalbatches()
    assert len(calls) == 2 * len(valid_dl)  # step's own call + the metrics call


def _scripted_trainer(
    tmp_path,
    losses: list[float],
    earlystop_kwargs: dict[str, Any] | None,
    accuracy: list[float] | None = None,
) -> Trainer:
    """A Trainer whose epoch `i` sets every weight to `i` and reports
    `losses[i]` as validation loss and `{"epoch": i}` as metrics (plus
    `"Accuracy": accuracy[i]` when given), so a test can read off which epoch
    a result or a set of weights belongs to."""
    trainer = _trainer(tmp_path)
    trainer.settings = _settings(
        tmp_path, epochs=len(losses), earlystop_kwargs=earlystop_kwargs
    )
    if earlystop_kwargs is not None:
        trainer.early_stopping = EarlyStopping(trainer.log_dir, **earlystop_kwargs)
    scripted = iter(enumerate(losses))
    current = {"epoch": -1}

    def trainbatches() -> float:
        epoch, _ = next(scripted)
        current["epoch"] = epoch
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.fill_(float(epoch))
        return 10.0 + epoch

    def evalbatches() -> tuple[dict[str, float], float]:
        epoch = current["epoch"]
        metrics = {"epoch": float(epoch)}
        if accuracy is not None:
            metrics["Accuracy"] = accuracy[epoch]
        return metrics, losses[epoch]

    vars(trainer).update(trainbatches=trainbatches, evalbatches=evalbatches)
    return trainer


def _weights_of(model: nn.Module) -> set[float]:
    return {float(v) for p in model.parameters() for v in p.detach().flatten()}


def test_early_stop_returns_the_best_epoch(tmp_path):
    """Stopping `patience` epochs after the best one reports the best one."""
    losses = [1.0, 0.5, 0.7, 0.8, 0.9, 0.1]  # epoch 5 never runs
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 3})
    result = trainer.loop()

    assert result.epoch == 1
    assert result.stopped_epoch == 4
    assert result.test_loss == 0.5
    assert result.train_loss == 11.0
    assert result.metric_dict == {"epoch": 1.0}
    assert trainer.last_epoch == 4


def test_early_stop_restores_the_best_weights_without_save(tmp_path):
    losses = [1.0, 0.5, 0.7, 0.8, 0.9]
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 3, "save": False})
    model = trainer.model
    trainer.loop()

    assert _weights_of(trainer.model) == {1.0}
    assert trainer.model is model  # restored in place: the optimizer still holds it
    assert not trainer.log_dir.exists()  # in memory, nothing written


def test_early_stop_with_save_restores_and_writes_checkpoint(tmp_path):
    losses = [1.0, 0.5, 0.7, 0.8, 0.9]
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 3, "save": True})
    model = trainer.model
    trainer.loop()

    assert trainer.model is model
    assert _weights_of(trainer.model) == {1.0}
    assert trainer.early_stopping is not None
    assert _weights_of(trainer.early_stopping.get_best()) == {1.0}


def test_early_stopping_on_without_a_stop_returns_the_best_epoch(tmp_path):
    """The budget runs out before patience does: the best epoch still wins."""
    losses = [1.0, 0.5, 0.7]
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 10})
    result = trainer.loop()

    assert (result.epoch, result.stopped_epoch, result.test_loss) == (1, 2, 0.5)
    assert _weights_of(trainer.model) == {1.0}


def test_no_early_stopping_returns_the_last_epoch(tmp_path):
    losses = [1.0, 0.5, 0.7, 0.8]
    trainer = _scripted_trainer(tmp_path, losses, None)
    result = trainer.loop()

    assert result.epoch == result.stopped_epoch == 3
    assert result.test_loss == 0.8
    assert result.metric_dict == {"epoch": 3.0}
    assert _weights_of(trainer.model) == {3.0}


def test_early_stopping_counts_delta_as_no_improvement(tmp_path):
    """An improvement smaller than delta does not move the best epoch."""
    losses = [1.0, 0.95, 0.5, 0.49, 0.6]
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 2, "delta": 0.1})
    result = trainer.loop()

    assert (result.epoch, result.stopped_epoch) == (2, 4)
    assert _weights_of(trainer.model) == {2.0}


def test_trainresult_stopped_epoch_defaults_to_epoch():
    assert TrainResult(3, 0.1, 0.2).stopped_epoch == 3


def _uneven_trainer(
    tmp_path, metrics: list
) -> tuple[Trainer, torch.Tensor, torch.Tensor]:
    """100 examples in batches of 32, 32, 32 and 4, for train and validation."""
    torch.manual_seed(11)
    x = torch.randn(100, 4)
    y = torch.nn.functional.one_hot(torch.randint(0, 2, (100,)), 2).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=False)
    settings = _settings(
        tmp_path, metrics=metrics, train_steps=len(loader), valid_steps=len(loader)
    )
    trainer = Trainer(
        model=nn.Linear(4, 2),
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=loader,
        validdataloader=loader,
        progress=False,
    )
    return trainer, x, y


def test_eval_metrics_and_loss_are_exact_with_an_uneven_last_batch(tmp_path):
    from vectormesh.components.metrics import Accuracy, F1Score

    trainer, x, y = _uneven_trainer(tmp_path, [Accuracy(), F1Score("macro")])
    metric_dict, test_loss = trainer.evalbatches()
    with torch.no_grad():
        yhat = trainer.model(x)
    assert metric_dict["Accuracy"] == pytest.approx(Accuracy()(y, yhat))
    assert metric_dict["F1-macro"] == pytest.approx(F1Score("macro")(y, yhat))
    assert test_loss == pytest.approx(float(nn.CrossEntropyLoss()(yhat, y)))


def test_train_loss_is_a_mean_per_example(tmp_path):
    trainer, x, y = _uneven_trainer(tmp_path, [])
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.0)
    train_loss = trainer.trainbatches()
    with torch.no_grad():
        full = float(nn.CrossEntropyLoss()(trainer.model(x), y))
    assert train_loss == pytest.approx(full)


def test_metrics_reach_tuple_outputs_concatenated(tmp_path):
    """A model that returns a tuple gets each element concatenated over batches."""
    seen: list[tuple[int, ...]] = []

    def shapes(y, yhat) -> float:
        seen.append(tuple(t.shape[0] for t in yhat))
        return 0.0

    class TwoHeads(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.inner(x)
            return out, out[:, :1]

    trainer, _, _ = _uneven_trainer(tmp_path, [shapes])
    trainer.model = TwoHeads(trainer.model)
    trainer.loss_fn = lambda yhat, y: nn.functional.cross_entropy(yhat[0], y)
    trainer.evalbatches()
    assert seen == [(100, 100)]


def test_early_stop_on_a_max_mode_metric_picks_its_best_epoch(tmp_path):
    """The loss is lowest at epoch 0 while accuracy keeps rising to epoch 3."""
    losses = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    accuracy = [0.50, 0.60, 0.65, 0.70, 0.69, 0.68, 0.90]  # epoch 6 never runs
    kwargs = {"monitor": "Accuracy", "mode": "max", "patience": 2}
    trainer = _scripted_trainer(tmp_path, losses, kwargs, accuracy=accuracy)
    result = trainer.loop()

    assert (result.epoch, result.stopped_epoch) == (3, 5)
    assert result.metric_dict["Accuracy"] == 0.70
    assert _weights_of(trainer.model) == {3.0}


def test_delta_is_a_minimum_increase_in_max_mode(tmp_path):
    accuracy = [0.50, 0.55, 0.58, 0.59, 0.60]
    kwargs = {"monitor": "Accuracy", "mode": "max", "patience": 10, "delta": 0.04}
    trainer = _scripted_trainer(tmp_path, [1.0] * 5, kwargs, accuracy=accuracy)
    result = trainer.loop()

    # 0.55 beats 0.50 by more than 0.04; 0.58, 0.59 do not beat 0.55 by that; 0.60 does
    assert result.epoch == 4
    assert _weights_of(trainer.model) == {4.0}


def test_a_metric_monitor_without_mode_raises(tmp_path):
    with pytest.raises(VectorMeshError, match="mode"):
        EarlyStopping(tmp_path, monitor="Accuracy")


def test_an_unknown_monitor_raises_when_the_trainer_is_built(tmp_path):
    from vectormesh.components.metrics import Accuracy

    train_dl, valid_dl = _dataloaders()
    settings = _settings(
        tmp_path,
        metrics=[Accuracy()],
        earlystop_kwargs={"monitor": "F1-micro", "mode": "max"},
    )
    with pytest.raises(VectorMeshError, match="F1-micro"):
        Trainer(
            model=nn.Linear(4, 2),
            settings=settings,
            loss_fn=nn.CrossEntropyLoss(),
            optimizer=torch.optim.Adam,
            traindataloader=train_dl,
            validdataloader=valid_dl,
            progress=False,
        )


def test_the_default_monitor_is_the_validation_loss_minimised(tmp_path):
    es = EarlyStopping(tmp_path)
    assert (es.monitor, es.mode) == ("test_loss", "min")
    losses = [1.0, 0.5, 0.7, 0.8, 0.9]
    accuracy = [0.1, 0.2, 0.3, 0.4, 0.5]  # rising, but not monitored
    trainer = _scripted_trainer(tmp_path, losses, {"patience": 3}, accuracy=accuracy)
    result = trainer.loop()
    assert (result.epoch, result.stopped_epoch) == (1, 4)


class _EncoderHead(nn.Module):
    """A pretrained part and a fresh head, for parameter groups."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def _two_lr_groups(model: nn.Module) -> list[dict[str, Any]]:
    assert isinstance(model, _EncoderHead)
    return [
        {"params": model.encoder.parameters(), "lr": 1e-5},
        {"params": model.head.parameters()},
    ]


def test_param_groups_reach_the_optimizer_with_their_own_lr(tmp_path):
    train_dl, valid_dl = _dataloaders()
    model = _EncoderHead()
    trainer = Trainer(
        model=model,
        settings=_settings(tmp_path, optimizer_kwargs={"lr": 1e-3}),
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        progress=False,
        param_groups=_two_lr_groups,
    )
    encoder, head = trainer.optimizer.param_groups
    assert encoder["lr"] == 1e-5
    assert head["lr"] == 1e-3  # optimizer_kwargs fill in what a group leaves out
    assert {id(p) for p in encoder["params"]} == {
        id(p) for p in model.encoder.parameters()
    }
    assert {id(p) for p in head["params"]} == {id(p) for p in model.head.parameters()}
    trainer.loop()


def test_without_param_groups_the_optimizer_gets_all_parameters(tmp_path):
    trainer = _trainer(tmp_path)
    (group,) = trainer.optimizer.param_groups
    assert {id(p) for p in group["params"]} == {
        id(p) for p in trainer.model.parameters()
    }
    assert group["lr"] == 1e-3


def test_empty_param_groups_raise(tmp_path):
    with pytest.raises(VectorMeshError, match="param_groups"):
        _trainer(tmp_path, param_groups=lambda model: [])


def _scheduled_trainer(tmp_path, interval: str, epochs: int) -> Trainer:
    """SGD at lr 1.0, halved by the scheduler at every step it takes."""
    train_dl, valid_dl = _dataloaders()
    settings = _settings(
        tmp_path,
        epochs=epochs,
        optimizer_kwargs={"lr": 1.0},
        scheduler_kwargs={"gamma": 0.5},
        scheduler_interval=interval,
    )
    return Trainer(
        model=nn.Linear(4, 2),
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.SGD,
        traindataloader=train_dl,
        validdataloader=valid_dl,
        scheduler=torch.optim.lr_scheduler.ExponentialLR,
        progress=False,
    )


def test_scheduler_interval_defaults_to_epoch(tmp_path):
    assert _settings(tmp_path).scheduler_interval == "epoch"


@pytest.mark.parametrize("interval", ["epoch", "step"])
def test_scheduler_steps_once_per_epoch_or_per_optimizer_step(tmp_path, interval):
    epochs = 3
    trainer = _scheduled_trainer(tmp_path, interval, epochs)
    steps = trainer.settings.train_steps
    trainer.loop()
    expected = epochs * steps if interval == "step" else epochs
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.5**expected)


def test_reduce_lr_on_plateau_with_step_interval_raises(tmp_path):
    train_dl, valid_dl = _dataloaders()
    settings = _settings(
        tmp_path,
        scheduler_kwargs={"factor": 0.5, "patience": 2},
        scheduler_interval="step",
    )
    with pytest.raises(VectorMeshError, match="ReduceLROnPlateau"):
        Trainer(
            model=nn.Linear(4, 2),
            settings=settings,
            loss_fn=nn.CrossEntropyLoss(),
            optimizer=torch.optim.Adam,
            traindataloader=train_dl,
            validdataloader=valid_dl,
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
            progress=False,
        )
