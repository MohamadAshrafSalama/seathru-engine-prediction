"""Unit tests for model forward passes and ensemble logic.

Verifies that XGBoost and LSTM models accept correctly shaped inputs,
return probability arrays in [0, 1], and that the ensemble combines
outputs as expected. All tests use synthetic data.
"""

import numpy as np
import pandas as pd
import pytest


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def tabular_data():
    """Simple tabular feature matrix for XGBoost tests."""
    rng = np.random.default_rng(42)
    n, d = 400, 20
    X = pd.DataFrame(rng.standard_normal((n, d)), columns=[f"feat_{i}" for i in range(d)])
    y = rng.integers(0, 2, n)
    y[:10] = 1  # ensure at least some positives
    return X, y.astype(np.float32)


@pytest.fixture
def sequence_data():
    """Time-series feature array for LSTM tests."""
    rng = np.random.default_rng(7)
    n, d = 300, 10
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = rng.integers(0, 2, n).astype(np.float32)
    y[:20] = 1
    return X, y


# ------------------------------------------------------------------
# XGBoost model
# ------------------------------------------------------------------

class TestFailureXGBoost:
    def test_fit_predict_shape(self, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        model = FailureXGBoost(n_estimators=20, max_depth=3)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X),)

    def test_proba_in_unit_interval(self, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        model = FailureXGBoost(n_estimators=20, max_depth=3)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert (proba >= 0.0).all() and (proba <= 1.0).all()

    def test_predict_binary(self, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        model = FailureXGBoost(n_estimators=20, max_depth=3)
        model.fit(X, y)
        preds = model.predict(X, threshold=0.5)
        assert set(preds).issubset({0, 1})

    def test_feature_importance_shape(self, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        model = FailureXGBoost(n_estimators=20, max_depth=3)
        model.fit(X, y)
        fi = model.get_feature_importance()
        assert "feature" in fi.columns and "importance" in fi.columns
        assert len(fi) > 0

    def test_scale_pos_weight_auto(self, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        # Imbalanced: only 10 positives out of 400
        model = FailureXGBoost(n_estimators=10, max_depth=2)
        model.fit(X, y)
        spw = model.model.scale_pos_weight
        assert spw > 1.0  # should upweight positives

    def test_save_load_roundtrip(self, tmp_path, tabular_data):
        from src.models.xgboost_model import FailureXGBoost

        X, y = tabular_data
        model = FailureXGBoost(n_estimators=15, max_depth=2)
        model.fit(X, y)
        proba_before = model.predict_proba(X)

        path = str(tmp_path / "xgb.pkl")
        model.save(path)
        loaded = FailureXGBoost.load(path)
        proba_after = loaded.predict_proba(X)

        np.testing.assert_allclose(proba_before, proba_after, rtol=1e-5)


# ------------------------------------------------------------------
# LSTM model
# ------------------------------------------------------------------

class TestLSTMFailurePredictor:
    def test_forward_pass_shape(self, sequence_data):
        from src.models.lstm_model import FailureLSTM
        import torch

        X, _ = sequence_data
        seq_len, n_features = 20, X.shape[1]
        net = FailureLSTM(input_size=n_features, hidden_size=32, num_layers=1)
        batch = torch.from_numpy(X[:seq_len]).unsqueeze(0)  # (1, seq_len, n_feat)
        out = net(batch)
        assert out.shape == (1,)

    def test_predict_proba_range(self, sequence_data):
        from src.models.lstm_model import LSTMFailurePredictor

        X, y = sequence_data
        model = LSTMFailurePredictor(
            input_size=X.shape[1],
            hidden_size=16,
            num_layers=1,
            seq_length=20,
            max_epochs=2,
            patience=2,
        )
        model.fit(X[:200], y[:200], X[200:], y[200:])
        proba = model.predict_proba(X[200:])
        assert (proba >= 0.0).all() and (proba <= 1.0).all()

    def test_output_length(self, sequence_data):
        from src.models.lstm_model import LSTMFailurePredictor

        X, y = sequence_data
        seq_len = 30
        model = LSTMFailurePredictor(
            input_size=X.shape[1], hidden_size=16, num_layers=1,
            seq_length=seq_len, max_epochs=1, patience=1,
        )
        model.fit(X[:200], y[:200])
        proba = model.predict_proba(X[200:])
        expected_len = len(X[200:]) - seq_len + 1
        assert len(proba) == expected_len


# ------------------------------------------------------------------
# Ensemble
# ------------------------------------------------------------------

class TestFailureEnsemble:
    def _make_probas(self, n=200):
        rng = np.random.default_rng(99)
        xgb_p = np.clip(rng.beta(2, 5, n), 0, 1)
        lstm_p = np.clip(rng.beta(2, 5, n), 0, 1)
        y = (xgb_p + rng.normal(0, 0.1, n) > 0.4).astype(int)
        return xgb_p, lstm_p, y

    def test_predict_proba_shape(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p, lstm_p, _ = self._make_probas()
        ens = FailureEnsemble(xgb_weight=0.6, lstm_weight=0.4)
        out = ens.predict_proba(xgb_p, lstm_p)
        assert out.shape == xgb_p.shape

    def test_predict_proba_unit_interval(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p, lstm_p, _ = self._make_probas()
        ens = FailureEnsemble()
        out = ens.predict_proba(xgb_p, lstm_p)
        assert (out >= 0.0).all() and (out <= 1.0).all()

    def test_weighted_average_values(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p = np.array([0.8, 0.2])
        lstm_p = np.array([0.6, 0.4])
        ens = FailureEnsemble(xgb_weight=0.5, lstm_weight=0.5, platt_scaling=False)
        result = ens.predict_proba(xgb_p, lstm_p)
        np.testing.assert_allclose(result, np.array([0.7, 0.3]), atol=1e-6)

    def test_grid_weight_optimisation(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p, lstm_p, y = self._make_probas()
        ens = FailureEnsemble()
        w_xgb, w_lstm = ens.optimize_weights_grid(xgb_p, lstm_p, y)
        assert 0.0 < w_xgb < 1.0
        assert abs(w_xgb + w_lstm - 1.0) < 1e-6

    def test_threshold_optimisation(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p, lstm_p, y = self._make_probas()
        ens = FailureEnsemble()
        t = ens.optimize_threshold(xgb_p, lstm_p, y, target_precision=0.70)
        assert 0.0 < t < 1.0

    def test_disagreement_rate_range(self):
        from src.models.ensemble import FailureEnsemble

        xgb_p, lstm_p, _ = self._make_probas()
        ens = FailureEnsemble()
        rate = ens.disagreement_rate(xgb_p, lstm_p)
        assert 0.0 <= rate <= 1.0
