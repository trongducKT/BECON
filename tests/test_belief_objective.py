"""CPU regression checks for both belief objectives; no simulator is required."""

import importlib.util
import math
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

# Trainer imports Gym for environment creation. These tests only run updates
# on synthetic replay batches, so a missing simulator API can be stubbed here.
if importlib.util.find_spec("gymnasium") is None and importlib.util.find_spec("gym") is None:
    sys.modules["gymnasium"] = types.ModuleType("gymnasium")
    try:
        from BECON.trainer import LatentConstrainedMoETrainer, TrainerConfig
    finally:
        sys.modules.pop("gymnasium", None)
        sys.modules.pop("gym", None)
else:
    from BECON.trainer import LatentConstrainedMoETrainer, TrainerConfig

from BECON.data import ReplayBatch
from BECON.models import BeliefConditionedConstrainedModel


def make_trainer(mode, hidden_offset=0.0, use_feasibility=True):
    torch.manual_seed(17)
    trainer = object.__new__(LatentConstrainedMoETrainer)
    trainer.wandb_run = None
    trainer._wandb_finished = True
    trainer.config = TrainerConfig(
        belief_objective=mode, batch_size=3, num_atoms=5, num_cost_atoms=5,
        latent_dim=8, intent_dim=8, history_length=2, use_feasibility=use_feasibility,
        contrastive_coef=0.0, active_query_coef=0.0, intent_transition_coef=0.0,
    )
    trainer.model = BeliefConditionedConstrainedModel(
        state_dim=3, action_dim=2, reward_dim=2, latent_dim=8, intent_dim=8,
        history_feature_dim=11, history_length=2, actor_hidden_dims=(16,16),
        critic_hidden_dims=(16,16), num_atoms=5, num_cost_atoms=5,
        belief_objective=mode,
    )
    trainer.target_model = trainer.model.frozen_copy()
    trainer.context_active = True
    trainer.constraint_active = True
    trainer.probe_active = False
    trainer.total_env_steps = 20000
    trainer.total_updates = 0
    trainer.device = torch.device("cpu")
    trainer.main_params = list(trainer.model.parameters())
    trainer.main_optimizer = torch.optim.Adam(trainer.main_params, lr=3e-4)
    trainer.actor_optimizer = torch.optim.Adam(trainer.model.policy_head.parameters(), lr=3e-4)
    trainer.lagrange_optimizer = torch.optim.Adam(trainer.model.lagrange_parameters(), lr=1e-4)
    batch = ReplayBatch(
        states=torch.randn(3,3), next_states=torch.randn(3,3),
        actions=torch.randn(3,2).tanh(), rewards=torch.randn(3,2), dones=torch.zeros(3,1),
        preferences=torch.tensor([[.2,.8],[.7,.3],[.4,.6]]),
        hidden_preferences=torch.tensor([[.8,.2],[.3,.7],[.6,.4]]) + hidden_offset,
        constraints=torch.tensor([[.001],[.003],[.007]]), budgets=torch.full((3,1),.01),
        hidden_budgets=torch.full((3,1),.005 + hidden_offset),
        histories=torch.randn(3,2,11), next_histories=torch.randn(3,2,11),
        history_lengths=torch.tensor([[0],[1],[2]]), next_history_lengths=torch.tensor([[1],[2],[2]]),
        transition_features=torch.randn(3,11), objective_masks=torch.ones(3,2),
        action_masks=torch.ones(3,2), weights=torch.ones(3,1), indices=np.arange(3),
    )
    trainer.replay = types.SimpleNamespace(sample=lambda _: batch, update_priorities=lambda *_: None)
    return trainer


class BeliefObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_observed_update_ignores_hidden_labels(self):
        first = make_trainer("observed")
        second = make_trainer("observed", hidden_offset=100.0)
        before = first.model.belief_auxiliary_head[0].weight.detach().clone()
        torch.manual_seed(29)
        a = first.update_step()
        torch.manual_seed(29)
        b = second.update_step()
        for metric in ("main_loss", "context_loss", "actor_loss", "belief_reward_loss", "belief_cost_loss"):
            self.assertTrue(math.isfinite(a[metric]))
            self.assertEqual(a[metric], b[metric])
        for key, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
        self.assertFalse(torch.equal(before, first.model.belief_auxiliary_head[0].weight))
        self.assertGreater(first.model.context_encoder.mean_head.weight.grad.abs().sum().item(), 0)

    def test_hidden_mode_keeps_supervision_and_no_auxiliary_parameters(self):
        first = make_trainer("hidden")
        second = make_trainer("hidden", hidden_offset=1.0)
        self.assertIsNone(first.model.belief_auxiliary_head)
        self.assertFalse(any("belief_auxiliary" in key for key in first.model.state_dict()))
        torch.manual_seed(29)
        a = first.update_step()
        torch.manual_seed(29)
        b = second.update_step()
        self.assertNotEqual(a["context_loss"], b["context_loss"])
        self.assertEqual(a["belief_reward_loss"], 0.0)
        self.assertEqual(a["belief_cost_loss"], 0.0)

    def test_observed_prediction_without_feasibility(self):
        trainer = make_trainer("observed", use_feasibility=False)
        metrics = trainer.update_step()
        self.assertTrue(math.isfinite(metrics["main_loss"]))
        self.assertGreater(metrics["belief_cost_loss"], 0)

    def test_checkpoint_config_roundtrip_both_modes(self):
        from dataclasses import asdict
        for mode in ("hidden", "observed"):
            trainer = make_trainer(mode)
            restored = TrainerConfig(**asdict(trainer.config))
            self.assertEqual(restored.belief_objective, mode)
            clone = make_trainer(restored.belief_objective)
            clone.model.load_state_dict(trainer.model.state_dict(), strict=True)
        self.assertEqual(TrainerConfig().belief_objective, "hidden")

    def test_cli_default_and_opt_in(self):
        from BECON.main import parse_args, build_config
        for extra, expected in (([], "hidden"), (["--belief-objective", "observed"], "observed")):
            with patch.object(sys, "argv", ["BECON/main.py", "--env-id", "dummy", *extra]):
                config = build_config(parse_args(), "cpu")
            self.assertEqual(config.belief_objective, expected)


if __name__ == "__main__":
    unittest.main()
