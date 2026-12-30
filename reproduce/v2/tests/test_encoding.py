import sys
import unittest
from pathlib import Path

FASTAPI_ROOT = Path(__file__).resolve().parents[3]
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

from rdkit import Chem

from reproduce.v2.encoding import (
    AA_ORDER,
    AA_TO_INDEX,
    AA_TO_SMILES,
    PAD_IDX,
    VOCAB_SIZE,
    decode_indices,
    encode_sequence,
    free_aa_smiles,
    peptide_smiles,
    sequence_smiles,
    sequence_to_graph,
    window_spans,
    sliding_windows,
)


class EncodingTests(unittest.TestCase):
    def test_vocab_contract(self):
        self.assertEqual(PAD_IDX, 0)
        self.assertEqual(VOCAB_SIZE, 21)
        self.assertEqual(len(AA_ORDER), 20)
        self.assertEqual(set(AA_TO_INDEX.values()), set(range(1, 21)))
        self.assertEqual(AA_TO_INDEX["A"], 1)
        self.assertEqual(AA_TO_INDEX["V"], 20)

    def test_alanine_is_not_padding(self):
        ids = encode_sequence("A")
        self.assertEqual(ids[0], 1)
        self.assertNotEqual(ids[0], PAD_IDX)
        self.assertEqual(ids[1:], [0] * 49)
        self.assertEqual(decode_indices(ids), "A")

    def test_invalid_and_truncation(self):
        with self.assertRaises(ValueError):
            encode_sequence("ACX")
        with self.assertRaises(ValueError):
            encode_sequence("A" * 51)
        truncated = encode_sequence("A" * 51, truncate=True)
        self.assertEqual(len(truncated), 50)
        self.assertEqual(truncated, [1] * 50)

    def test_smiles_table_and_i_leucine_fix(self):
        self.assertEqual(AA_TO_SMILES["I"], "CCC(C)C(N)C(=O)O")
        self.assertEqual(AA_TO_SMILES["L"], "CC(C)CC(N)C(=O)O")
        for aa in AA_ORDER:
            self.assertIsNotNone(Chem.MolFromSmiles(AA_TO_SMILES[aa]), aa)
        i_mol = Chem.MolFromSmiles(AA_TO_SMILES["I"])
        l_mol = Chem.MolFromSmiles(AA_TO_SMILES["L"])
        self.assertNotEqual(Chem.MolToSmiles(i_mol), Chem.MolToSmiles(l_mol))

    def test_free_vs_peptide_bond_smiles(self):
        free = free_aa_smiles("AG")
        peptide = peptide_smiles("AG")
        self.assertIn(".", free)
        self.assertNotIn(".", peptide)
        free_mol = Chem.MolFromSmiles(free)
        peptide_mol = Chem.MolFromSmiles(peptide)
        self.assertIsNotNone(free_mol)
        self.assertIsNotNone(peptide_mol)
        self.assertEqual(len(Chem.GetMolFrags(free_mol)), 2)
        self.assertEqual(len(Chem.GetMolFrags(peptide_mol)), 1)
        amide = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
        self.assertEqual(len(free_mol.GetSubstructMatches(amide)), 0)
        self.assertEqual(len(peptide_mol.GetSubstructMatches(amide)), 1)

        long_seq = "ACDEFGHIKLMNPQRSTVWY"
        self.assertEqual(sequence_smiles(long_seq, "free_aa"), free_aa_smiles(long_seq))
        self.assertEqual(sequence_smiles(long_seq, "peptide_bond"), peptide_smiles(long_seq))
        self.assertIsNotNone(Chem.MolFromSmiles(sequence_smiles(long_seq, "peptide_bond")))

    def test_all_aa_single_residue_smiles(self):
        for aa in AA_ORDER:
            self.assertIsNotNone(Chem.MolFromSmiles(free_aa_smiles(aa)), aa)
            self.assertIsNotNone(Chem.MolFromSmiles(peptide_smiles(aa)), aa)

    def test_windowing_is_explicit_and_end_anchored(self):
        self.assertEqual(window_spans("A" * 49), [(0, 49)])
        self.assertEqual(window_spans("A" * 50), [(0, 50)])
        self.assertEqual(window_spans("A" * 53), [(0, 50), (3, 53)])
        self.assertEqual(window_spans("A" * 68), [(0, 50), (18, 68)])
        self.assertEqual(window_spans("A" * 100), [(0, 50), (25, 75), (50, 100)])
        windows = sliding_windows("A" * 68)
        self.assertEqual([len(item) for item in windows], [50, 50])

    def test_graph_conversion(self):
        free_graph = sequence_to_graph("AG", "free_aa")
        peptide_graph = sequence_to_graph("AG", "peptide_bond")
        self.assertEqual(tuple(free_graph.x.shape)[1], 12)
        self.assertEqual(tuple(free_graph.edge_attr.shape)[1], 3)
        self.assertGreater(free_graph.x.shape[0], 0)
        self.assertGreater(peptide_graph.x.shape[0], 0)
        self.assertGreater(peptide_graph.edge_index.shape[1], 0)


if __name__ == "__main__":
    unittest.main()
