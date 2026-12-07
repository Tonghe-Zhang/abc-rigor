"""Portable reset fixture checks without a training runtime."""

import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from abc_sim.randomization.requests import (
    BallTrayMixtureRequest,
    BallTrayPrintRequest,
    BallTrayResetRequest,
)

RESET_JSON = Path(__file__).with_name("fixtures") / "ball_tray_focused_reset.json"


class MixtureConfigTest(unittest.TestCase):
    def test_explicit_portable_reset_fixture(self):
        raw = json.loads(RESET_JSON.read_text())
        request = BallTrayResetRequest.from_value(raw)
        self.assertEqual(
            request,
            BallTrayResetRequest(
                None, mixture=BallTrayMixtureRequest(tray_print=BallTrayPrintRequest())
            ),
        )
        self.assertEqual(
            BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(request)))),
            request,
        )
        for key, value in raw.items():
            self.assertEqual(json.loads(json.dumps(asdict(request)))[key], value)

    def test_color_profile_round_trip_preserves_print_request(self):
        request = BallTrayResetRequest.from_value(json.loads(RESET_JSON.read_text()))
        request = replace(
            request,
            mixture=replace(request.mixture, revision="focused_ball_profiles_v2"),
        )
        self.assertEqual(
            BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(request)))),
            request,
        )
        self.assertEqual(request.mixture.tray_print, BallTrayPrintRequest())


if __name__ == "__main__":
    unittest.main()
