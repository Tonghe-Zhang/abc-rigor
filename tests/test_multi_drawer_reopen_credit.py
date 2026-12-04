"""Per-drawer credit revocation through chronological physics observations."""

import unittest

import numpy as np

from tests.test_multi_drawer_rewards import DrawerRewardsTest as _DrawerFixture


class ReopenCreditTest(unittest.TestCase):
    setUp = _DrawerFixture.setUp
    make_evaluator = _DrawerFixture.make_evaluator
    score = _DrawerFixture.score
    open = _DrawerFixture.open
    deposit = _DrawerFixture.deposit

    def close(self, index, travel=0.0):
        self.data.qpos[self.model.joint(f"drawer{index}").qposadr[0]] = travel
        return self.score()

    def test_unnecessary_reopen_revokes_only_its_credit_permanently(self):
        self.open(0)
        self.open(1)
        self.close(0)
        result = self.open(0)
        self.assertAlmostEqual(result.metrics["drawer_opening_bonus"][0], 0.05)
        self.assertFalse(result.metrics["credited_drawers"][0, 0])
        self.assertTrue(result.metrics["credited_drawers"][0, 1])
        for _ in range(3):
            self.close(0)
            result = self.open(0)
            self.assertAlmostEqual(result.metrics["drawer_opening_bonus"][0], 0.05)
            self.assertEqual(result.metrics["revoked_drawer_credit_count"][0], 1)

    def test_current_target_reopen_keeps_credit_then_changes_with_prompt(self):
        self.open(4)
        self.close(4)
        self.assertAlmostEqual(self.open(4).reward[0], 0.05)
        self.deposit("drawer_search_target_joint")
        self.close(4)
        result = self.open(4)
        self.assertAlmostEqual(result.metrics["drawer_opening_bonus"][0], 0)
        self.assertAlmostEqual(result.reward[0], 0.375)

    def test_threshold_chatter_and_held_open_drawer_do_not_revoke(self):
        self.open(0)
        for travel in (0.107, 0.109, 0.08, 0.15, 0.15):
            self.assertAlmostEqual(
                self.close(0, travel).metrics["drawer_opening_bonus"][0], 0.05
            )
        self.close(0, 0.05)
        self.assertEqual(self.open(0).metrics["drawer_opening_bonus"][0], 0)

    def test_revocation_does_not_refill_the_four_opening_budget(self):
        for index in range(4):
            self.open(index)
        self.close(0)
        self.open(0)
        result = self.open(4)
        self.assertAlmostEqual(result.metrics["drawer_opening_bonus"][0], 0.15)
        self.assertFalse(result.metrics["credited_drawers"][0, 4])

    def test_credit_revocation_is_independent_between_worlds_and_resets(self):
        self.evaluator.reset(nworld=2)
        batch = np.stack([self.model.qpos0.copy(), self.model.qpos0.copy()])
        address = self.model.joint("drawer0").qposadr[0]
        batch[:, address] = 0.15
        self.evaluator.evaluate_qpos_batch(batch)
        batch[0, address] = 0
        self.evaluator.evaluate_qpos_batch(batch)
        batch[0, address] = 0.15
        result = self.evaluator.evaluate_qpos_batch(batch)
        np.testing.assert_allclose(result.metrics["drawer_opening_bonus"], [0, 0.05])
        self.evaluator.reset(nworld=2)
        result = self.evaluator.evaluate_qpos_batch(batch)
        np.testing.assert_allclose(result.metrics["drawer_opening_bonus"], [0.05, 0.05])
        np.testing.assert_array_equal(result.metrics["revoked_drawer_credit_count"], 0)

    def test_recall_floor_loses_revoked_exploration_credit(self):
        self.evaluator.record_observed_targets(["second"])
        self.open(0)
        self.open(4)
        self.deposit("drawer_search_target_joint")
        self.assertAlmostEqual(self.evaluator._first_retrieval_credit[0], 0.475)
        self.close(0)
        result = self.open(0)
        self.assertAlmostEqual(self.evaluator._first_retrieval_credit[0], 0.425)
        self.assertAlmostEqual(result.reward[0], 0.425)
        self.assertEqual(result.metrics["revoked_drawer_credit_count"][0], 1)

    def test_replay_reconstructs_revocation(self):
        states, rewards = [], []
        for index, travel in (
            (0, 0.15),
            (1, 0.15),
            (0, 0),
            (0, 0.15),
            (0, 0),
            (0, 0.15),
        ):
            result = self.close(index, travel)
            states.append(self.data.qpos.copy())
            rewards.append(result.reward.copy())
        replay = self.make_evaluator(type(self.evaluator))
        actual = [replay.evaluate_qpos_batch(state[None]).reward for state in states]
        np.testing.assert_array_equal(actual, rewards)
        np.testing.assert_array_equal(
            replay._revoked_drawer_credit, self.evaluator._revoked_drawer_credit
        )


if __name__ == "__main__":
    unittest.main()
