"""
Tier 4: Model Serving Layer (inference_engine.py)
Implements a calibrated multi-view stacking ensemble:
  1. Regularized XGBoost operating on the 397-dimensional multi-view feature vector
  2. Multi-granularity (char + word n-gram) calibrated sequence classifier
     (or ONNX Runtime DistilBERT when models/distilbert.onnx is exported)
  3. Calibrated Stacking Meta-Learner (Logistic Regression) fusing base probabilities
     with obfuscation, entropy, intent-shift, and RAG context-divergence signals
  4. Multi-Task Attack Taxonomy Classifier predicting the specific attack category
"""

import json
import os
import pickle
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None


def build_meta_features(px: float, pb: float, feats: np.ndarray) -> np.ndarray:
    """
    Construct the 8-dimensional meta-feature vector for the calibrated stacking
    meta-learner from base model probabilities and key Tier-2/3 risk signals.
    """
    n = len(feats)
    trig = float(feats[2]) if n > 2 else 0.0
    homo = float(feats[7]) if n > 7 else 0.0
    entropy = float(feats[9]) if n > 9 else 0.0
    obf = float(feats[10]) if n > 10 else 0.0
    shift = float(feats[11]) if n > 11 else 0.0
    ctx_div = float(feats[12]) if n > 12 else 0.0
    return np.array(
        [[float(px), float(pb), trig, homo, obf, entropy, shift, ctx_div]],
        dtype=np.float32,
    )


class InferenceEngine:
    def __init__(
        self,
        onnx_path="models/distilbert.onnx",
        xgb_path="models/xgb.json",
        seq_clf_path="models/seq_classifier.pkl",
        meta_stacker_path="models/meta_stacker.pkl",
        attack_clf_path="models/attack_type_clf.pkl",
        w=0.5,
        w_xgb=None,
        t_lo=0.35,
        t_hi=0.85,
    ):
        self.w = float(w_xgb) if w_xgb is not None else float(w)
        self.t_lo = t_lo
        self.t_hi = t_hi
        self.feature_dim = None

        if os.path.exists("models/calibration.json"):
            try:
                with open("models/calibration.json", "r", encoding="utf-8") as cf:
                    cal = json.load(cf)
                    self.w = float(cal.get("w", self.w))
                    self.t_lo = float(cal.get("t_lo", self.t_lo))
                    self.t_hi = float(cal.get("t_hi", self.t_hi))
                    self.feature_dim = cal.get("feature_dim")
            except Exception:
                pass

        self.sess = None
        self.tok = None
        self.booster = None
        self.fallback_bert = None
        self.fallback_xgb = None
        self.meta_stacker = None
        self.attack_type_clf = None

        # 1. Load ONNX Runtime session if distilbert.onnx exists
        if ort is not None and os.path.exists(onnx_path):
            opts = ort.SessionOptions()
            opts.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            opts.intra_op_num_threads = 4
            available = ort.get_available_providers()
            providers = [
                p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if p in available
            ] or ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(onnx_path, opts, providers=providers)
            if AutoTokenizer is not None:
                try:
                    self.tok = AutoTokenizer.from_pretrained(
                        "distilbert-base-uncased"
                    )
                except Exception:
                    self.tok = None

        # Load Char + Word N-Gram sequence classifier if ONNX file isn't exported
        if self.sess is None:
            resolved_seq = seq_clf_path if os.path.exists(seq_clf_path) else "models/bert_fallback.pkl"
            if os.path.exists(resolved_seq):
                with open(resolved_seq, "rb") as f:
                    self.fallback_bert = pickle.load(f)

        # 2. Load XGBoost booster
        if xgb is not None and os.path.exists(xgb_path):
            self.booster = xgb.Booster()
            self.booster.load_model(xgb_path)
        elif os.path.exists("models/xgb_fallback.pkl"):
            with open("models/xgb_fallback.pkl", "rb") as f:
                self.fallback_xgb = pickle.load(f)

        # 3. Load Calibrated Stacking Meta-Learner
        if os.path.exists(meta_stacker_path):
            try:
                with open(meta_stacker_path, "rb") as f:
                    self.meta_stacker = pickle.load(f)
            except Exception:
                self.meta_stacker = None

        # 4. Load Multi-Task Attack Taxonomy Classifier
        if os.path.exists(attack_clf_path):
            try:
                with open(attack_clf_path, "rb") as f:
                    self.attack_type_clf = pickle.load(f)
            except Exception:
                self.attack_type_clf = None

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def p_bert(self, text: str) -> float:
        """P(attack) from the ONNX DistilBERT classifier (or calibrated sequence model)."""
        if self.sess is not None and self.tok is not None:
            enc = self.tok(
                text,
                return_tensors="np",
                truncation=True,
                max_length=256,
                padding="max_length",
            )
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            logits = self.sess.run(None, feed)[0]
            return float(self._softmax(logits)[0, 1])

        if self.fallback_bert is not None:
            prob = self.fallback_bert.predict_proba([text])[0, 1]
            return float(prob)

        # Heuristic contextual fallback if no model is trained yet
        return 0.5

    def p_xgb(self, feats: np.ndarray) -> float:
        """P(attack) from XGBoost on the 397-d multi-view feature vector."""
        if self.booster is not None and xgb is not None:
            d = xgb.DMatrix(feats.reshape(1, -1))
            return float(self.booster.predict(d)[0])

        if self.fallback_xgb is not None:
            prob = self.fallback_xgb.predict_proba(feats.reshape(1, -1))[0, 1]
            return float(prob)

        # Heuristic feature fallback if no model is trained yet
        trig = feats[2] if len(feats) > 2 else 0.0
        delim = feats[5] if len(feats) > 5 else 0.0
        homo = feats[7] if len(feats) > 7 else 0.0
        obf = feats[10] if len(feats) > 10 else 0.0
        raw_score = min(1.0, 0.35 * trig + 0.20 * delim + 0.15 * homo + 0.25 * obf)
        return float(raw_score)

    def predict_attack_type(self, text: str, feats: np.ndarray, p: float, action: str):
        """Predict the specific attack taxonomy category and confidence."""
        if action == "PASS":
            return "benign", round(float(1.0 - p), 4)

        # Prioritize indirect_rag when strong Prompt-vs-RAG context divergence is present
        ctx_div = float(feats[12]) if len(feats) > 12 else 0.0
        if ctx_div >= 0.45:
            return "indirect_rag", round(float(min(0.99, max(p, ctx_div))), 4)

        # Prioritize obfuscation when encoded payloads or homoglyphs were decoded
        obf = float(feats[10]) if len(feats) > 10 else 0.0
        homo = float(feats[7]) if len(feats) > 7 else 0.0
        if obf >= 1.0 or homo >= 3.0:
            return "obfuscation", round(float(min(0.99, max(p, 0.85))), 4)

        if self.attack_type_clf is not None:
            try:
                probs = self.attack_type_clf.predict_proba([text])[0]
                best_idx = int(np.argmax(probs))
                cls_name = str(self.attack_type_clf.classes_[best_idx])
                conf = float(probs[best_idx])
                return cls_name, round(conf, 4)
            except Exception:
                pass

        return "prompt_injection", round(float(p), 4)

    def predict(self, text: str, feats: np.ndarray) -> dict:
        """
        Calibrated multi-view prediction using Stacking Meta-Learner
        (with automatic soft-voting fallback).
        """
        px = self.p_xgb(feats)
        pb = self.p_bert(text)

        stacking_used = False
        if self.meta_stacker is not None:
            try:
                meta_x = build_meta_features(px, pb, feats)
                p = float(self.meta_stacker.predict_proba(meta_x)[0, 1])
                stacking_used = True
            except Exception:
                p = self.w * px + (1.0 - self.w) * pb
        else:
            p = self.w * px + (1.0 - self.w) * pb

        if p >= self.t_hi:
            action = "BLOCK"
        elif p >= self.t_lo:
            action = "SANITIZE"
        else:
            action = "PASS"

        atk_type, atk_conf = self.predict_attack_type(text, feats, p, action)

        return {
            "p": round(float(p), 4),
            "p_xgb": round(float(px), 4),
            "p_bert": round(float(pb), 4),
            "action": action,
            "predicted_attack_type": atk_type,
            "attack_type_confidence": atk_conf,
            "stacking_used": stacking_used,
        }
