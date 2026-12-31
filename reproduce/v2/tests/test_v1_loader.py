import sys
import tempfile
import unittest
from pathlib import Path

import torch

FASTAPI_ROOT = Path(__file__).resolve().parents[3]
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

from reproduce.v2.data_utils import V1_PREDICT_SHA256, load_v1_model
from reproduce.v2.model_def import CombinedModel


class V1LoaderTests(unittest.TestCase):
    def test_wrong_hash_fails_before_unpickling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.pth"
            torch.save({"model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_v1_model(path)

    def test_pinned_v1_checkpoint_loads(self):
        model = load_v1_model(FASTAPI_ROOT / "predict/model/best_model_Oct13.pth")
        self.assertIsInstance(model, CombinedModel)
        self.assertEqual(
            V1_PREDICT_SHA256,
            "f6fe42e27ab48e0d1cc2247d79405136b7a07e1c2469fb1c85f907864be35576",
        )


if __name__ == "__main__":
    unittest.main()
