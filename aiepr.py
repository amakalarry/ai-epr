#!/usr/bin/env python3
"""
aiepr.py — AI-EPR reference engine (v2, real model).

Upgrades the earlier mock into:
  * a REAL small generative-triage model (numpy): real weight matrices, a real
    forward pass, and temperature-scaled softmax sampling with a seed, so the
    non-determinism AI-EPR records is genuine, not simulated;
  * a mapping that captures the inference parameters and the exact model-weight
    hash FROM the model at call time and emits CASE/UCO + AI-EPR JSON-LD with an
    inline context (so it parses to RDF for SHACL validation);
  * canonical signing over the record.

Pairs with aiepr.ttl (ontology) and aiepr_shapes.ttl (SHACL).
"""
from __future__ import annotations
import hashlib, json, numpy as np
from dataclasses import dataclass, asdict

AIEPR = "https://amakalarry.github.io/ai-epr/ns#"
CASE   = "https://ontology.caseontology.org/case/investigation#"
UCO    = "https://ontology.unifiedcyberontology.org/uco/core#"
LABELS = ["benign", "needs-review", "csam-suspect"]

def sha256_hex(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()

def canonical_hash(obj) -> str:
    return sha256_hex(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())

# ----------------------------------------------------------- the real model
class TriageModel:
    """A small but real 2-layer neural classifier over a 256-dim byte-histogram
    feature. Weights are actual numpy arrays; inference is a real forward pass
    with temperature-scaled softmax sampling."""
    def __init__(self, model_seed: int = 7, hidden: int = 32,
                 d_in: int = 256, n_out: int = len(LABELS)):
        r = np.random.default_rng(model_seed)
        # real learned-style weights (randomly initialised stand-in for a trained model)
        self.W1 = r.standard_normal((d_in, hidden)).astype(np.float32) * 0.1
        self.W2 = r.standard_normal((hidden, n_out)).astype(np.float32) * 0.1
        self.version = f"triage-mlp-h{hidden}-s{model_seed}"

    def weight_hash(self) -> str:
        return sha256_hex(self.W1.tobytes() + self.W2.tobytes())

    @staticmethod
    def _features(data: bytes) -> np.ndarray:
        h = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float32)
        return h / (h.sum() + 1e-9)

    def logits(self, data: bytes) -> np.ndarray:
        x = self._features(data)
        h = np.tanh(x @ self.W1)
        return h @ self.W2

    def infer(self, data: bytes, params: "InferenceParameters") -> tuple[str, float]:
        lg = self.logits(data)
        if params.decoding == "greedy" or params.temperature == 0.0:
            i = int(np.argmax(lg)); p = _softmax(lg)
        else:
            p = _softmax(lg / params.temperature)
            i = int(np.random.default_rng(params.seed).choice(len(p), p=p))
        return LABELS[i], round(float(p[i]), 4)

def _softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

# ----------------------------------------------------------- parameters
@dataclass
class InferenceParameters:
    temperature: float
    top_p: float | None
    top_k: int | None
    seed: int
    decoding: str
    quantization: str

# ----------------------------------------------------------- the mapping
def emit_record(*, model: TriageModel, input_bytes: bytes, custody_ref: str,
                prompt: str, params: InferenceParameters,
                examiner="", decision="", rationale="") -> dict:
    value, confidence = model.infer(input_bytes, params)
    rec = {
        "@context": {
            "aiepr": AIEPR, "case": CASE, "uco-core": UCO,
            "temperature": "aiepr:temperature", "top_p": "aiepr:topP",
            "top_k": "aiepr:topK", "seed": "aiepr:seed",
            "decoding": "aiepr:decoding", "quantization": "aiepr:quantization",
        },
        "@type": "case:InvestigativeAction",
        "aiepr:name": "ai-assisted-triage",
        "aiepr:hasModelIdentity": {
            "@type": "aiepr:ModelIdentityFacet",
            "aiepr:tool": "triage-classifier",
            "aiepr:modelVersion": model.version,
            "aiepr:modelWeightHash": model.weight_hash(),   # captured from the real model
        },
        "aiepr:hasInferenceParameters": {
            "@type": "aiepr:InferenceParametersFacet",
            **asdict(params),
        },
        "aiepr:hasTaskContext": {
            "@type": "aiepr:TaskContextFacet",
            "aiepr:promptHash": sha256_hex(prompt.encode()),
        },
        "aiepr:hasInputBinding": {
            "@type": "aiepr:InputBindingFacet",
            "uco-core:hash": sha256_hex(input_bytes),
            "aiepr:custodyRef": custody_ref,
        },
        "aiepr:hasOutput": {
            "@type": "aiepr:OutputFacet",
            "aiepr:value": value, "aiepr:confidence": confidence,
        },
        "aiepr:hasAdjudication": {
            "@type": "aiepr:AdjudicationFacet",
            "aiepr:examiner": examiner, "aiepr:decision": decision,
            "aiepr:rationale": rationale,
        },
    }
    rec["aiepr:recordSignature"] = canonical_hash(rec)
    return rec

# ----------------------------------------------------------- verification helpers
def verify_signature(rec: dict) -> bool:
    body = {k: v for k, v in rec.items() if k != "aiepr:recordSignature"}
    return rec.get("aiepr:recordSignature") == canonical_hash(body)

def verify_reproduction(rec: dict, model: TriageModel, input_bytes: bytes) -> bool:
    ip = {k: rec["aiepr:hasInferenceParameters"][k]
          for k in ["temperature","top_p","top_k","seed","decoding","quantization"]}
    value, _ = model.infer(input_bytes, InferenceParameters(**ip))
    return value == rec["aiepr:hasOutput"]["aiepr:value"]

def detect_weight_change(rec: dict, current_hash: str) -> bool:
    return rec["aiepr:hasModelIdentity"]["aiepr:modelWeightHash"] != current_hash

if __name__ == "__main__":
    model = TriageModel(model_seed=7)
    params = InferenceParameters(0.8, 1.0, None, 42, "sample", "fp32")
    evidence = b"\x89PNG\r\n...simulated media artifact bytes..." * 4
    rec = emit_record(model=model, input_bytes=evidence, custody_ref="case:coc/item-004",
                      prompt="classify media artifact", params=params,
                      examiner="examiner-07", decision="escalate",
                      rationale="corroborated by file-system timeline")
    print(json.dumps(rec, indent=2)[:700], "...\n")
    print("real model weight hash :", model.weight_hash()[:26], "...")
    print("output                 :", rec["aiepr:hasOutput"])
    print("signature valid        :", verify_signature(rec))
    print("reproduces (same seed) :", verify_reproduction(rec, model, evidence))
    print("weight-change flagged  :", detect_weight_change(rec, TriageModel(model_seed=8).weight_hash()))
    rec["aiepr:hasInferenceParameters"]["seed"] = 99
    print("tamper detected        :", not verify_signature(rec))
