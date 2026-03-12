from __future__ import annotations

import json
import unittest
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
GOLDEN_DIR = Path(__file__).resolve().parent


class DocumentedExampleGoldenTests(unittest.TestCase):
    maxDiff = None

    def test_mismatch_example_reuses_shipped_grounded_response_contract(self) -> None:
        # Arrange
        example_payload = json.loads((EXAMPLES_DIR / "mismatch.json").read_text(encoding="utf-8"))
        expected_response = json.loads(
            (GOLDEN_DIR / "mismatch_response.json").read_text(encoding="utf-8")
        )

        # Act
        actual_response = example_payload["response"]

        # Assert
        self.assertEqual(expected_response, actual_response)


if __name__ == "__main__":
    unittest.main()
