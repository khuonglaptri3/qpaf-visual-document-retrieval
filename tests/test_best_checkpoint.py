from pathlib import Path
import unittest

import numpy as np

from qpaf.features import build_features
from qpaf.fusion import FusionGate

try:
    import torch
except (ImportError, OSError):
    torch = None


class TestBestCheckpoint(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch extra not available")
    def test_best_checkpoint_can_score_pages(self):

        path = Path(__file__).resolve().parents[1] / "checkpoints" / "best_checkpoint.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertTrue(hasattr(FusionGate, "from_checkpoint"))
        gate = FusionGate.from_checkpoint(path)
        batch = build_features(
            np.array([[[2.0, 2.0, 3.0], [1.0, 3.0, 1.0]]]),
            ["revenue"], [["a_page_0001", "b_page_0001"]],
        )
        state = checkpoint["model_state"]
        features = torch.from_numpy(batch.values)
        weights = torch.softmax(features @ state["gate.weight"].T + state["gate.bias"], dim=-1)
        expected = (weights * torch.from_numpy(batch.scores)).sum(dim=-1).numpy()
        np.testing.assert_allclose(gate.forward(batch).scores, expected)
