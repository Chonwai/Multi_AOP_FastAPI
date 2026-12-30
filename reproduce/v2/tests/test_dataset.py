import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

FASTAPI_ROOT = Path(__file__).resolve().parents[3]
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

from reproduce.v2.prepare_data import (
    DEFAULT_COMBINED,
    DEFAULT_EXTERNAL,
    EXPECTED_COMBINED_SHA256,
    EXPECTED_EXTERNAL_SHA256,
    prepare_all,
    sha256_file,
)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.tmp.name)
        cls.manifest = prepare_all(output_dir=cls.output)
        cls.clean = pd.read_csv(cls.output / "combined_v2_clean.csv")
        cls.folds = json.loads((cls.output / "folds.json").read_text())
        cls.external = pd.read_csv(cls.output / "external_aop_audit.csv")
        cls.committed = FASTAPI_ROOT / "data/v2"
        cls.original = pd.read_csv(DEFAULT_COMBINED)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_immutable_input_hashes(self):
        self.assertEqual(sha256_file(DEFAULT_COMBINED), EXPECTED_COMBINED_SHA256)
        self.assertEqual(sha256_file(DEFAULT_EXTERNAL), EXPECTED_EXTERNAL_SHA256)
        self.assertEqual(self.manifest["immutable_inputs"]["combined_sha256"], EXPECTED_COMBINED_SHA256)
        self.assertEqual(self.manifest["immutable_inputs"]["external_sha256"], EXPECTED_EXTERNAL_SHA256)

    def test_input_audit_and_conflict_rule(self):
        audit = self.manifest["input"]
        self.assertEqual(audit["rows"], 5235)
        self.assertEqual(audit["unique_sequences"], 3249)
        self.assertEqual(audit["multi_row_sequences"], 1596)
        self.assertEqual(audit["conflict_sequences"], 156)
        self.assertEqual(audit["conflict_rows"], 402)
        self.assertEqual(audit["excess_rows"], 1986)
        self.assertEqual(audit["pure_sequences"], 3093)
        self.assertEqual(audit["pure_positive"], 1262)
        self.assertEqual(audit["pure_negative"], 1831)
        self.assertEqual(self.manifest["conflict_rule"]["policy"], "exclude_all_conflicts")
        self.assertEqual(self.manifest["conflict_rule"]["alternatives"]["exclude_all_conflicts"], {
            "total": 3093, "positive": 1262, "negative": 1831
        })
        self.assertEqual(self.manifest["conflict_rule"]["alternatives"]["majority_ties_excluded"], {
            "total": 3179, "positive": 1347, "negative": 1832
        })
        conflicts = set(
            self.original.groupby("SEQUENCE")["label"].nunique().loc[lambda s: s > 1].index
        )
        self.assertEqual(len(conflicts), 156)
        self.assertFalse(set(self.clean["SEQUENCE"]) & conflicts)

    def test_clean_dataset_counts_and_columns(self):
        self.assertEqual(len(self.clean), 3093)
        self.assertEqual(int((self.clean["label"] == 1).sum()), 1262)
        self.assertEqual(int((self.clean["label"] == 0).sum()), 1831)
        self.assertEqual(self.clean["SEQUENCE"].nunique(), 3093)
        self.assertEqual(self.clean["fold"].nunique(), 5)
        self.assertIn(0, set(self.clean["cluster_id"]))
        self.assertGreaterEqual(int(self.clean["cluster_id"].min()), 0)
        self.assertTrue(self.clean["cluster_size"].ge(1).all())
        self.assertTrue(self.clean["sources"].str.len().gt(0).all())

    def test_identity_clusters_and_leakage(self):
        identity = self.manifest["identity"]
        self.assertEqual(identity["clusters"], 3063)
        self.assertEqual(identity["singletons"], 3045)
        self.assertEqual(identity["multi_member"], 18)
        self.assertEqual(identity["largest"], 5)
        self.assertEqual(identity["pairs_checked"], 97200)
        self.assertEqual(identity["links"], 31)
        self.assertEqual(identity["mixed_label_clusters"], 0)
        self.assertEqual(self.folds["clusters"], 3063)
        self.assertEqual(self.folds["cluster_overlap"], [0, 0, 0, 0, 0])
        self.assertTrue(self.folds["leakage_pass"])
        for fold in range(5):
            test_clusters = set(self.clean.loc[self.clean["fold"] == fold, "cluster_id"])
            train_clusters = set(self.clean.loc[self.clean["fold"] != fold, "cluster_id"])
            self.assertEqual(test_clusters & train_clusters, set(), f"fold {fold}")
        self.assertEqual(self.clean.groupby("cluster_id")["fold"].nunique().max(), 1)
        self.assertEqual(
            [int((self.clean["fold"] == fold).sum()) for fold in range(5)],
            [619, 619, 618, 619, 618],
        )
        self.assertEqual(
            [int(self.clean.loc[self.clean["fold"] == fold, "label"].sum()) for fold in range(5)],
            [253, 253, 252, 252, 252],
        )

    def test_external_audit_and_truncation(self):
        ext = self.external
        self.assertEqual(len(ext), 53)
        self.assertEqual(ext["SEQUENCE"].nunique(), 53)
        self.assertEqual(set(ext["label"]), {1})
        self.assertEqual(int(ext["length"].min()), 11)
        self.assertEqual(int(ext["length"].max()), 68)
        self.assertEqual(int((ext["length"] <= 50).sum()), 49)
        self.assertEqual(int((ext["length"] > 50).sum()), 4)
        long_rows = ext[ext["length"] > 50].sort_values("length", ascending=False)
        self.assertEqual(long_rows["name"].tolist(), ["AP01373", "FMDB728", "FMDB722", "FMDB729"])
        self.assertEqual(long_rows["windows"].tolist(), [
            "0:50|18:68", "0:50|7:57", "0:50|3:53", "0:50|2:52"
        ])
        self.assertEqual(len(set(ext["SEQUENCE"]) & set(self.original["SEQUENCE"])), 0)
        self.assertEqual(self.manifest["external"]["recall_only"], True)
        self.assertEqual(self.manifest["external"]["gt50"], 4)
        self.assertEqual(self.manifest["external"]["frozen_sha256"], EXPECTED_EXTERNAL_SHA256)
        self.assertEqual(sha256_file(self.output / "external_aop_frozen.csv"), EXPECTED_EXTERNAL_SHA256)

    def test_committed_artifacts_match_generated(self):
        committed_manifest = json.loads((self.committed / "manifest.json").read_text())
        self.assertEqual(committed_manifest["clean"]["sha256"], self.manifest["clean"]["sha256"])
        self.assertEqual(committed_manifest["identity"], self.manifest["identity"])
        self.assertEqual(committed_manifest["cv"], self.manifest["cv"])
        self.assertEqual(committed_manifest["external"], self.manifest["external"])
        self.assertEqual(
            sha256_file(self.committed / "combined_v2_clean.csv"),
            self.manifest["clean"]["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
