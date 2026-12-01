#!/usr/bin/env python3
"""Validate AI-EPR records against the SHACL shapes with pySHACL (real)."""
import json
from rdflib import Graph
from pyshacl import validate
from aiepr import TriageModel, InferenceParameters, emit_record

SHAPES = "aiepr_shapes.ttl"
ONT = "aiepr.ttl"

def shacl_check(record: dict):
    data = Graph().parse(data=json.dumps(record), format="json-ld")
    conforms, _, text = validate(
        data, shacl_graph=Graph().parse(SHAPES, format="turtle"),
        ont_graph=Graph().parse(ONT, format="turtle"), inference="none")
    return conforms, text

if __name__ == "__main__":
    model = TriageModel(model_seed=7)
    params = InferenceParameters(0.8, 1.0, None, 42, "sample", "fp32")
    rec = emit_record(model=model, input_bytes=b"media-artifact-bytes"*8,
                      custody_ref="case:coc/item-004", prompt="classify media artifact",
                      params=params, examiner="examiner-07", decision="escalate",
                      rationale="corroborated by timeline")

    print("=== 1. Valid AI-EPR record ===")
    ok, _ = shacl_check(rec)
    print("SHACL conforms:", ok)

    print("\n=== 2. Non-conformant record (InferenceParameters removed) ===")
    broken = json.loads(json.dumps(rec))
    del broken["aiepr:hasInferenceParameters"]
    ok2, text = shacl_check(broken)
    print("SHACL conforms:", ok2)
    for line in text.splitlines():
        if "Message" in line or "Focus" in line:
            print("  ", line.strip())
