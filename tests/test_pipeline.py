import csv
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestCrossIRTPipeline(unittest.TestCase):
    def test_model_panel_matches_publication_spec(self):
        panel_path = REPO_ROOT / "schemas" / "model_panel.csv"
        with open(panel_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 48)
        families = {r["family"] for r in rows}
        self.assertEqual(len(families), 13)
        dense = [r for r in rows if r["coverage_role"] == "dense_anchor"]
        sparse = [r for r in rows if r["coverage_role"] == "sparse_expansion"]
        self.assertEqual(len(dense), 13)
        self.assertEqual(len(sparse), 35)

        adapter_mod = _load_module("_model_adapter_test", "scripts/rollout/_model_adapter.py")
        specs = adapter_mod.load_model_specs(REPO_ROOT / "configs" / "models.example.yaml")
        panel_ids = {r["model_id"] for r in rows}
        for sp in specs:
            self.assertIn(sp.model_id, panel_ids)

    def test_pluggable_model_adapter_contract(self):
        adapter_mod = _load_module("_model_adapter_contract", "scripts/rollout/_model_adapter.py")
        fake_backend = types.ModuleType("_fake_crossirt_backend")
        fake_backend.chat = lambda **kwargs: {
            "text": f"echo:{kwargs['model']}:{kwargs['purpose']}",
            "usage": {"total_tokens": 12},
        }
        sys.modules["_fake_crossirt_backend"] = fake_backend
        prev = os.environ.get("CROSSIRT_BACKEND")
        os.environ["CROSSIRT_BACKEND"] = "_fake_crossirt_backend"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                spec = adapter_mod.ModelSpec(model_id="qwen3-max", family="Alibaba Qwen", invoke_model="qwen3-max")
                client = adapter_mod.ModelAdapterClient(spec, trace_log=Path(tmp) / "trace.jsonl")
                out = client.chat(messages=[{"role": "user", "content": "ping"}])
                txt = out["choices"][0]["message"]["content"]
                self.assertEqual(txt, "echo:qwen3-max:rollout")
                self.assertTrue((Path(tmp) / "trace.jsonl").exists())
        finally:
            if prev is None:
                os.environ.pop("CROSSIRT_BACKEND", None)
            else:
                os.environ["CROSSIRT_BACKEND"] = prev
            sys.modules.pop("_fake_crossirt_backend", None)

    def test_quarantine_and_blinded_judge_scrubber(self):
        cand_mod = _load_module("_cand_test", "scripts/reconstruction/03_build_candidate_items.py")
        q_mod = _load_module("_queue_test", "scripts/reconstruction/04_prepare_judge_queue.py")
        j_mod = _load_module("_judge_test", "scripts/reconstruction/_judge_client.py")

        self.assertIn("final_score", cand_mod.QUARANTINE_KEYS)
        self.assertIn("reward", cand_mod.QUARANTINE_KEYS)
        self.assertIn("overall_similarity", cand_mod.QUARANTINE_KEYS)
        self.assertNotIn("func_match", cand_mod.QUARANTINE_KEYS)

        scrubbed = q_mod._scrub("Assistant response by gpt-5.2 with reward: 1.0 and final_score=0.9 on step check.")
        self.assertNotIn("gpt-5.2", scrubbed.lower())
        self.assertIn("[MODEL_REDACTED]", scrubbed)
        self.assertIn("[SCORE_REDACTED]", scrubbed)

        snippet = "Agent called search_order(order_id='104') and verified status."
        raw = json.dumps({
            "category": "uses_evidence",
            "score": 0.9,
            "evidence_quote": "called search_order(order_id='104')",
            "confidence": 0.85,
            "rationale": "Grounded tool call.",
        })
        parsed, err = j_mod.parse_and_validate(raw, "evidence_use", snippet)
        self.assertIsNone(err)
        self.assertTrue(parsed["quote_verified"])

    def test_strict_in_fold_ridge_and_metrics(self):
        core = _load_module("_core_test", "scripts/fixed_crossirt/_crossirt_core.py")
        const_metrics = core.evaluate_predictions(
            {"m1": 0.1, "m2": 0.3, "m3": 0.7, "m4": 0.9},
            {"m1": 0.5, "m2": 0.5, "m3": 0.5, "m4": 0.5},
        )
        self.assertTrue(math.isnan(const_metrics["spearman"]))

        # Intercept-only leave-one-out artifact: y_hat_m = (N*y_bar - y_m)/(N-1) -> marked NA
        yt = np.array([0.1, 0.25, 0.4, 0.65, 0.8, 0.9])
        yp_loo_intercept = (yt.sum() - yt) / (len(yt) - 1)
        deg_metrics = core.evaluate_predictions(
            {f"m{i}": float(v) for i, v in enumerate(yt)},
            {f"m{i}": float(v) for i, v in enumerate(yp_loo_intercept)},
            mask_intercept_artifact=True,
        )
        self.assertTrue(math.isnan(deg_metrics["spearman"]))

        rng = np.random.default_rng(7)
        x_tr = rng.normal(size=(16, 4))
        w = np.array([0.8, -0.4, 0.2, 0.0])
        y_tr = x_tr @ w + 0.5
        x_te = rng.normal(size=(3, 4))
        pred_a = core._fit_predict_fold_np(x_tr, y_tr, x_te, alpha=1.0)
        x_te_perturbed = x_te.copy()
        x_te_perturbed[1:] += 100.0
        pred_b = core._fit_predict_fold_np(x_tr, y_tr, x_te_perturbed, alpha=1.0)
        np.testing.assert_allclose(pred_a[0], pred_b[0], atol=1e-10)

    def test_frozen_panel_integrity_and_zero_nans(self):
        frozen_dir = REPO_ROOT / "artifacts" / "frozen_panel"
        if not frozen_dir.exists():
            self.skipTest("Frozen panel artifacts not present")
        core = _load_module("_core_frozen_test", "scripts/fixed_crossirt/_crossirt_core.py")
        panel_ids = set(pd.read_csv(REPO_ROOT / "schemas" / "model_panel.csv")["model_id"])
        final_df = core.load_final_scores(frozen_dir / "clean_master_48x7_scores.jsonl")
        self.assertEqual(final_df.shape, (48, 7))
        self.assertEqual(int(final_df.isna().sum().sum()), 0)
        self.assertEqual(set(final_df.index), panel_ids)

        items = pd.read_parquet(frozen_dir / "process_items_merged.parquet", columns=["marker", "benchmark", "score_source", "leakage_risk", "score01", "process_family"])
        self.assertEqual(len(items), 946667)
        self.assertEqual(set(items["marker"].unique()), panel_ids)
        benches = sorted(final_df.columns.tolist())
        for fam in ("native_process", "reconstructed_process"):
            blk = core.build_family_feature_block(items, fam, benches)
            self.assertEqual(int(blk.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
