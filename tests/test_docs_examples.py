"""The examples in the docs run against the current API: the search of
docs/09-architecture-search.md, the convolution and recurrence examples in
docs/04-components.md (§4.5c, §4.5d), which are executed whole, their asserts included, and
the fine-tuning example of docs/06-training.md (§6.7).

What runs for chapter 9: the blocks of §9.3 (the baseline), §9.4 (the space) and §9.5 (the
objective and the study) are extracted from the markdown and executed against a tiny
synthetic cache pair, with a real Optuna study in a sqlite file. The blocks that read the
study (§9.6, §9.7) run on that study afterwards.
"""

import json
import re
from pathlib import Path

import pytest
from datasets import ClassLabel, Dataset, Features, Sequence, Value

DOCS = Path(__file__).parent.parent / "docs"
DOC = DOCS / "09-architecture-search.md"
COMPONENTS_DOC = DOCS / "04-components.md"
TRAINING_DOC = DOCS / "06-training.md"
DIM = 8
N_CLASSES = 3


def _section_code(heading: str) -> str:
    """The first python block under the heading that starts with ``heading``."""
    text = DOC.read_text(encoding="utf-8")
    start = text.index(f"\n## {heading}")
    match = re.search(r"```python\n(.*?)```", text[start:], re.DOTALL)
    assert match is not None, f"no python block under {heading}"
    return match.group(1)


def _write_cache(path: Path, n: int, seed: int) -> None:
    """A chunked cache on disk: each item is a ``(chunks, DIM)`` block of vectors."""
    import random

    rng = random.Random(seed)
    labels = [i % N_CLASSES for i in range(n)]
    embeds = [
        [[rng.random() + label for _ in range(DIM)] for _ in range(rng.randint(1, 4))]
        for label in labels
    ]
    features = Features(
        {
            "label": ClassLabel(num_classes=N_CLASSES),
            "embed": Sequence(Sequence(Value("float32"))),
        }
    )
    Dataset.from_dict(
        {"label": labels, "embed": embeds}, features=features
    ).save_to_disk(path)
    metadata = {
        "embed": {
            "vectormesh_version": "test",
            "model_tag": "org/stub",
            "vectorizer_type": "StubVectorizer",
            "tensordtype": 2,
            "hidden_size": DIM,
        },
        "features": ["label", "embed"],
        "created_at": "2026-01-01T00:00:00",
        "num_observations": n,
    }
    (path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _chapter_code(tmp_path: Path, n_trials: int) -> str:
    """The blocks of §9.3 to §9.5 as one script, on the synthetic caches of `tmp_path`."""
    code = "\n".join(_section_code(h) for h in ("9.3", "9.4", "9.5"))
    swaps = {
        'Path("artefacts/my_dataset_train")': f"Path({str(tmp_path / 'train')!r})",
        'Path("artefacts/my_dataset_test")': f"Path({str(tmp_path / 'test')!r})",
        '"sqlite:///artefacts/search.db"': repr(f"sqlite:///{tmp_path / 'search.db'}"),
        "MAX_EPOCHS = 200": "MAX_EPOCHS = 2",
        "n_trials=24": f"n_trials={n_trials}",
    }
    for old, new in swaps.items():
        assert old in code, old
        code = code.replace(old, new)
    return code


@pytest.fixture
def chapter(tmp_path, monkeypatch) -> dict:
    """§9.3 to §9.5 executed with a study of three trials."""
    monkeypatch.chdir(tmp_path)  # the objective's logdir is relative to the cwd
    _write_cache(tmp_path / "train", n=24, seed=0)
    _write_cache(tmp_path / "test", n=12, seed=1)
    namespace: dict = {"__name__": "docs_example"}
    exec(compile(_chapter_code(tmp_path, 3), str(DOC), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("mechanism", ["plain", "gate", "highway", "moe"])
def test_objective_runs_one_trial(chapter, mechanism):
    import optuna

    params = {"mechanism": mechanism, "hidden": 64, "lr": 1e-3}
    if mechanism == "moe":
        params |= {"n_experts": 2, "expert_hidden": 64}
    score = chapter["objective"](optuna.trial.FixedTrial(params))

    assert 0.0 <= score <= 1.0


def test_every_searched_mechanism_has_a_builder(chapter):
    doc_choices = re.search(
        r'"mechanism", (\[.*?\])\)', DOC.read_text(encoding="utf-8")
    )
    assert doc_choices is not None
    assert set(json.loads(doc_choices.group(1))) == set(chapter["MECHANISMS"])


def test_the_first_trial_is_the_baseline(chapter):
    study = chapter["study"]
    first = study.trials[0]
    assert first.user_attrs["role"] == "baseline"
    assert first.params == chapter["BASELINE"]
    assert len(study.trials) == 3
    assert {"train_seconds", "n_params", "stopped_epoch"} <= set(first.user_attrs)


def test_a_conditional_axis_is_sampled_only_with_its_mechanism(chapter):
    for trial in chapter["study"].trials:
        assert ("n_experts" in trial.params) == (trial.params["mechanism"] == "moe")


def test_the_blocks_that_read_the_study_run(chapter, capsys):
    chapter["cosine_floor"] = 0.5
    for heading in ("9.6", "9.7"):
        for block in _section_blocks(DOC, heading):
            exec(compile(block, str(DOC), "exec"), chapter)  # noqa: S102
    out = capsys.readouterr().out
    assert "params_mechanism" in out
    assert "best trial" in out
    roles = [t.user_attrs.get("role") for t in chapter["study"].trials]
    assert roles.count("rerun") == 2


def test_running_the_script_again_goes_on_without_a_second_baseline(chapter, tmp_path):
    namespace: dict = {"__name__": "docs_example"}
    exec(compile(_chapter_code(tmp_path, 1), str(DOC), "exec"), namespace)  # noqa: S102
    trials = namespace["study"].trials
    assert len(trials) == 4
    assert [t.user_attrs.get("role") for t in trials].count("baseline") == 1


def _section_blocks(doc: Path, heading: str) -> list[str]:
    """Every python block in the section whose heading starts with ``## heading``."""
    text = doc.read_text(encoding="utf-8")
    start = text.index(f"\n## {heading}")
    end = text.find("\n## ", start + 1)
    section = text[start:end] if end != -1 else text[start:]
    return re.findall(r"```python\n(.*?)```", section, re.DOTALL)


@pytest.mark.parametrize("heading", ["4.5c Convolution", "4.5d Recurrence"])
def test_component_examples_run(heading):
    import torch

    from vectormesh import components

    blocks = _section_blocks(COMPONENTS_DOC, heading)
    assert blocks, f"no python block under {heading}"
    for code in blocks:
        namespace = {
            "torch": torch,
            **{n: getattr(components, n) for n in components.__all__},
        }
        exec(compile(code, str(COMPONENTS_DOC), "exec"), namespace)  # noqa: S102


def test_fine_tuning_example_runs(tmp_path, monkeypatch):
    """§6.7 trains with two learning rates and steps its schedule per optimizer step."""
    monkeypatch.chdir(tmp_path)  # the example's logdir is relative to the cwd
    (code,) = _section_blocks(TRAINING_DOC, "6.7 Fine-tuning")
    namespace: dict = {"__name__": "docs_example"}
    exec(compile(code, str(TRAINING_DOC), "exec"), namespace)  # noqa: S102
    trainer = namespace["trainer"]
    encoder, head = trainer.optimizer.param_groups
    assert encoder["initial_lr"] == 1e-5
    assert head["initial_lr"] == 1e-3
    assert trainer.scheduler.last_epoch == namespace["total_steps"]
