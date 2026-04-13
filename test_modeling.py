"""Minimal Transformer modeling tests using the EML operator from EML.tex.

The paper's useful implementation idea is that elementary functions can be
represented with one binary primitive:

    eml(x, y) = exp(x) - log(y)

For optimizer schedules, this gives a compact way to build smooth elementary
curves while keeping the expression auditable.  The tests below use a tiny
Transformers model created from config only, so no network download or pretrained
checkpoint is required.
"""

from __future__ import annotations

import copy
import logging
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


LOGGER = logging.getLogger(__name__)
SCHEDULE_NAMES = ("eml", "cosine", "linear", "inverse_sqrt", "constant")
TRACE_WARMUP_STEPS = 8
TRACE_TOTAL_STEPS = 32
TRAIN_WARMUP_STEPS = 4
TRAIN_TOTAL_STEPS = 32


def eml(left: torch.Tensor, right: torch.Tensor, *, clamp: float = 12.0) -> torch.Tensor:
    """Stable real-valued EML node for positive schedule inputs."""

    safe_left = torch.clamp(left, min=-clamp, max=clamp)
    safe_right = torch.clamp(right, min=torch.finfo(right.dtype).eps)
    return torch.exp(safe_left) - torch.log(safe_right)


def eml_log(value: torch.Tensor) -> torch.Tensor:
    """Compute log(value) using the EML identity from EML.tex."""

    one = torch.ones_like(value)
    return eml(one, eml(eml(one, value), one))


def eml_lr_lambda(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.05,
) -> float:
    """EML-shaped warmup followed by EML-shaped decay.

    The schedule uses log(z), implemented through EML, on z in [1, e].  That
    keeps the multiplier finite and normalized to [0, 1] without a direct
    torch.log schedule formula.
    """

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be in [0, 1]")

    step = max(0, min(step, total_steps))
    dtype = torch.float64

    if warmup_steps and step < warmup_steps:
        progress = torch.tensor(step / warmup_steps, dtype=dtype)
        z = 1.0 + (math.e - 1.0) * progress
        return float(eml_log(z).item())

    decay_steps = max(1, total_steps - warmup_steps)
    progress = torch.tensor((step - warmup_steps) / decay_steps, dtype=dtype)
    z = 1.0 + (math.e - 1.0) * (1.0 - progress)
    decay = float(eml_log(z).item())
    return min_ratio + (1.0 - min_ratio) * max(0.0, decay)


def build_eml_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: eml_lr_lambda(
            step,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_ratio=min_ratio,
        ),
    )


def linear_warmup_lambda(step: int, *, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, max(0.0, step / warmup_steps))


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    return transformers.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


def build_linear_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    return transformers.get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


def build_inverse_sqrt_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    del total_steps
    scale = max(1, warmup_steps) ** 0.5

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return linear_warmup_lambda(step, warmup_steps=warmup_steps)
        return scale / max(step, 1) ** 0.5

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_constant_with_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    del total_steps
    return transformers.get_constant_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
    )


def build_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    builders = {
        "eml": build_eml_scheduler,
        "cosine": build_cosine_scheduler,
        "linear": build_linear_scheduler,
        "inverse_sqrt": build_inverse_sqrt_scheduler,
        "constant": build_constant_with_warmup_scheduler,
    }
    return builders[name](
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )


def trace_lrs(
    name: str,
    *,
    warmup_steps: int = TRACE_WARMUP_STEPS,
    total_steps: int = TRACE_TOTAL_STEPS,
    base_lr: float = 1.0,
) -> list[float]:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = build_scheduler(
        name,
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )

    lrs = []
    for _ in range(total_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def build_tiny_classifier() -> torch.nn.Module:
    config = transformers.BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=64,
        num_labels=2,
    )
    return transformers.BertForSequenceClassification(config)


def sample_batch(*, offset: int = 0, batch_size: int = 16, seq_len: int = 16) -> dict[str, torch.Tensor]:
    labels = ((torch.arange(batch_size) + offset) % 2).long()
    input_ids = torch.arange(batch_size * seq_len).reshape(batch_size, seq_len)
    input_ids = ((input_ids * 7 + offset * 13) % 120) + 5
    input_ids[:, 0] = labels + 5
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }


def should_log_step(step: int, total_steps: int) -> bool:
    return step < 3 or (step + 1) % 8 == 0 or step + 1 == total_steps


def evaluate_loss(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> float:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        loss = model(**batch).loss
    if was_training:
        model.train()
    assert torch.isfinite(loss)
    return float(loss)


def train_tiny_classifier(
    schedule_name: str,
    *,
    initial_state: dict[str, torch.Tensor],
    steps: int = TRAIN_TOTAL_STEPS,
    base_lr: float = 1e-3,
) -> dict[str, list[float]]:
    model = build_tiny_classifier()
    model.load_state_dict(copy.deepcopy(initial_state))
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = build_scheduler(
        schedule_name,
        optimizer,
        warmup_steps=TRAIN_WARMUP_STEPS,
        total_steps=steps,
    )
    train_batch = sample_batch(offset=0)
    validation_batch = sample_batch(offset=97)

    train_losses = []
    validation_losses = []
    for step in range(steps):
        outputs = model(**train_batch)
        loss = outputs.loss
        assert torch.isfinite(loss)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        loss_value = float(loss.detach())
        validation_loss = evaluate_loss(model, validation_batch)
        lr_value = optimizer.param_groups[0]["lr"]
        train_losses.append(loss_value)
        validation_losses.append(validation_loss)
        if should_log_step(step, steps):
            LOGGER.info(
                "schedule=%s step=%d train_loss=%.6f val_loss=%.6f lr=%.8f",
                schedule_name,
                step,
                loss_value,
                validation_loss,
                lr_value,
            )

    return {"train": train_losses, "validation": validation_losses}


def test_eml_log_identity_matches_torch_log() -> None:
    x = torch.linspace(0.25, 4.0, steps=16, dtype=torch.float64)

    expected = torch.log(x)
    actual = eml_log(x)

    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


def test_eml_lr_schedule_warms_then_decays() -> None:
    lrs = trace_lrs("eml")
    peak_step = lrs.index(max(lrs))

    assert lrs[0] == pytest.approx(0.0, abs=1e-12)
    assert lrs[1] > lrs[0]
    assert peak_step == TRACE_WARMUP_STEPS
    assert lrs[peak_step] > lrs[peak_step - 1]
    assert lrs[peak_step + 1] < lrs[peak_step]
    assert lrs[-1] > 0.0
    assert lrs[-1] < lrs[peak_step + 1]


@pytest.mark.parametrize("schedule_name", SCHEDULE_NAMES)
def test_lr_schedule_trace_is_finite(schedule_name: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=__name__)

    lrs = trace_lrs(schedule_name)
    LOGGER.info(
        "schedule=%s lr_trace_start=%s lr_trace_end=%s peak=%.6f final=%.6f",
        schedule_name,
        [round(lr, 6) for lr in lrs[:10]],
        [round(lr, 6) for lr in lrs[-5:]],
        max(lrs),
        lrs[-1],
    )

    assert len(lrs) == TRACE_TOTAL_STEPS
    assert all(math.isfinite(lr) for lr in lrs)
    assert lrs[0] == pytest.approx(0.0, abs=1e-12)
    assert max(lrs) <= 1.0 + 1e-12
    assert max(lrs) > 0.0


def test_tiny_transformer_trains_with_eml_lr_schedule() -> None:
    torch.manual_seed(7)
    model = build_tiny_classifier()
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_eml_scheduler(
        optimizer,
        warmup_steps=TRAIN_WARMUP_STEPS,
        total_steps=TRAIN_TOTAL_STEPS,
    )

    batch = sample_batch(offset=0)

    losses = []
    for _ in range(TRAIN_TOTAL_STEPS):
        outputs = model(**batch)
        loss = outputs.loss
        assert torch.isfinite(loss)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))

    assert len(losses) == TRAIN_TOTAL_STEPS
    assert optimizer.param_groups[0]["lr"] > 0.0


def test_tiny_transformer_logs_scheduler_comparison(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=__name__)
    torch.manual_seed(7)
    initial_model = build_tiny_classifier()
    initial_state = copy.deepcopy(initial_model.state_dict())

    schedule_metrics = {
        name: train_tiny_classifier(name, initial_state=initial_state)
        for name in SCHEDULE_NAMES
    }

    for name, metrics in schedule_metrics.items():
        train_losses = metrics["train"]
        validation_losses = metrics["validation"]
        LOGGER.info(
            (
                "schedule=%s initial_train_loss=%.6f best_train_loss=%.6f "
                "final_train_loss=%.6f best_val_loss=%.6f final_val_loss=%.6f"
            ),
            name,
            train_losses[0],
            min(train_losses),
            train_losses[-1],
            min(validation_losses),
            validation_losses[-1],
        )

    assert set(schedule_metrics) == set(SCHEDULE_NAMES)
    for metrics in schedule_metrics.values():
        assert set(metrics) == {"train", "validation"}
        for losses in metrics.values():
            assert len(losses) == TRAIN_TOTAL_STEPS
            assert all(math.isfinite(loss) for loss in losses)
