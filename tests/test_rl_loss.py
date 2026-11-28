"""Analytical objective checks, with real Torch autograd when available."""

import math

import pytest

from nlop.rl_lora.loss import clipped_policy_loss, normalized_advantages


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_population_advantages_have_known_scale_and_order():
    advantages, signal = normalized_advantages([0, 1, 2])
    assert signal
    assert advantages == pytest.approx([-math.sqrt(1.5), 0, math.sqrt(1.5)])
    assert math.fsum(advantages) == pytest.approx(0)
    assert math.fsum(value * value for value in advantages) / 3 == pytest.approx(1)


def test_advantages_are_invariant_to_positive_affine_reward_changes():
    expected, _ = normalized_advantages([0, 0.2, 0.8, 1])
    observed, signal = normalized_advantages([10, 12, 18, 20])
    assert signal
    assert observed == pytest.approx(expected)


@pytest.mark.parametrize("rewards", [[0, 0], [0.7, 0.7, 0.7], [1, 1 + 1e-13]])
def test_constant_groups_explicitly_have_no_update(rewards):
    advantages, signal = normalized_advantages(rewards)
    assert not signal
    assert advantages == [0] * len(rewards)


@pytest.mark.parametrize("rewards", [[], [0.5], [0, math.nan], [math.inf, 0]])
def test_bad_group_rewards_fail_closed(rewards):
    with pytest.raises(ValueError):
        normalized_advantages(rewards)


def test_large_finite_rewards_do_not_overflow_normalization():
    assert normalized_advantages([-1e308, 1e308]) == ([-1, 1], True)


def test_on_policy_zero_loss_has_nonzero_policy_gradients(torch):
    new = torch.tensor([[-2.0], [-2.0]], requires_grad=True)
    old = new.detach().clone().requires_grad_()
    advantages = torch.tensor([1.0, -1.0], requires_grad=True)
    loss, metrics = clipped_policy_loss(new, old, advantages, torch.ones_like(new))
    assert loss.item() == pytest.approx(0)
    loss.backward()
    assert new.grad.tolist() == [[-0.5], [0.5]]
    assert old.grad is None
    assert advantages.grad is None
    assert metrics["approx_kl"] == 0
    assert metrics["ratio_mean"] == 1
    assert metrics["clip_fraction"] == 0
    assert all(isinstance(value, float) for value in metrics.values())


@pytest.mark.parametrize(
    "ratio,advantage,expected_loss,expected_gradient",
    [
        (1.5, 1.0, -1.2, 0.0),
        (0.5, 1.0, -0.5, -0.5),
        (1.5, -1.0, 1.5, 1.5),
        (0.5, -1.0, 0.8, 0.0),
    ],
)
def test_clipping_uses_the_correct_branch_for_each_advantage_sign(
    torch, ratio, advantage, expected_loss, expected_gradient
):
    old = torch.tensor([[math.log(0.1)]], dtype=torch.float64)
    new = torch.tensor([[math.log(0.1 * ratio)]], dtype=torch.float64, requires_grad=True)
    loss, metrics = clipped_policy_loss(new, old, [advantage], torch.ones_like(new))
    loss.backward()
    assert loss.item() == pytest.approx(expected_loss)
    assert new.grad.item() == pytest.approx(expected_gradient)
    assert metrics["clip_fraction"] == 1
    assert metrics["approx_kl"] == pytest.approx(ratio - 1 - math.log(ratio))


def test_each_sequence_has_equal_weight_and_eos_gets_credit_but_padding_does_not(torch):
    # Row 0 contains one completion token; row 1 has two tokens plus sampled EOS.
    new = torch.full((2, 3), -2.0, dtype=torch.float64, requires_grad=True)
    old = new.detach().clone()
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    loss, metrics = clipped_policy_loss(new, old, [1, -1], mask)
    loss.backward()
    assert loss.item() == pytest.approx(0)
    assert new.grad[0].tolist() == [-0.5, 0, 0]
    assert new.grad[1].tolist() == pytest.approx([1 / 6, 1 / 6, 1 / 6])
    assert metrics["completion_tokens"] == 4
    assert metrics["mean_sequence_tokens"] == 2


def test_excluded_padding_cannot_overflow_exp_or_get_gradients(torch):
    new = torch.tensor([[-2.0, 1000.0]], requires_grad=True)
    old = torch.tensor([[-2.0, -1000.0]])
    loss, _ = clipped_policy_loss(new, old, [1], torch.tensor([[1, 0]]))
    loss.backward()
    assert loss.item() == -1
    assert new.grad.tolist() == [[-1, 0]]


@pytest.mark.parametrize("bad_mask", [[[0, 0]], [[1, 0.5]], [[1, math.nan]]])
def test_empty_fractional_and_nonfinite_masks_are_rejected(torch, bad_mask):
    probabilities = torch.tensor([[-2.0, -3.0]])
    with pytest.raises(ValueError):
        clipped_policy_loss(probabilities, probabilities, [1], torch.tensor(bad_mask))


@pytest.mark.parametrize("field", ["new", "old", "advantage"])
def test_nonfinite_inputs_do_not_become_zero_rewards(torch, field):
    new = torch.tensor([[-2.0]])
    old = new.clone()
    advantage = [1.0]
    if field == "new":
        new[0, 0] = math.nan
    elif field == "old":
        old[0, 0] = -math.inf
    else:
        advantage = [math.nan]
    with pytest.raises(ValueError, match="finite"):
        clipped_policy_loss(new, old, advantage, torch.ones_like(new))


@pytest.mark.parametrize("epsilon", [0, -0.1, 1, math.inf, math.nan])
def test_invalid_clip_interval_is_rejected(torch, epsilon):
    values = torch.tensor([[-2.0]])
    with pytest.raises(ValueError, match="clip_epsilon"):
        clipped_policy_loss(values, values, [1], torch.ones_like(values), epsilon)


def test_advantage_shape_must_not_broadcast_silently(torch):
    values = torch.tensor([[-2.0], [-3.0]])
    with pytest.raises(ValueError, match="advantages.*shape"):
        clipped_policy_loss(values, values, torch.tensor([[1.0], [-1.0]]), values == values)


def test_active_importance_ratio_overflow_fails(torch):
    with pytest.raises(ValueError, match="overflowed"):
        clipped_policy_loss(
            torch.tensor([[1000.0]]), torch.tensor([[-2.0]]), [1], torch.tensor([[1]])
        )


def test_half_precision_inputs_keep_differentiable_float32_ratio_math(torch):
    new = torch.tensor([[-2.0]], dtype=torch.bfloat16, requires_grad=True)
    loss, _ = clipped_policy_loss(new, new.detach(), [1], torch.ones_like(new))
    assert loss.dtype == torch.float32
    loss.backward()
    assert new.grad.item() == -1
