"""
onnx_reranker.py — the cross-encoder scored by onnxruntime instead of torch.

Opt-in: retrieval.cross_encoder_backend: onnx. It loads an ONNX export that
already sits in the model's own Hugging Face repo (retrieval.cross_encoder_onnx_file),
so there is no export step, and onnxruntime is already installed (a chromadb
dependency). CPU only.

predict() mirrors sentence-transformers' CrossEncoder.predict: longest pairs
first in batches of 32, the same tokenizer call, and raw logits returned in
input order. Raw logits equal the torch scores only for a model that declares
an Identity activation (ms-marco MiniLM does; sentence-transformers applies
Sigmoid to a one-label model that declares none), so any other model is refused
rather than scored on a different scale.
"""
from __future__ import annotations

import numpy as np
from huggingface_hub import hf_hub_download
from onnxruntime import InferenceSession
from transformers import AutoConfig, AutoTokenizer

IDENTITY = "torch.nn.modules.linear.Identity"


class OnnxCrossEncoder:
    def __init__(self, model_name: str, onnx_file: str, max_length: int):
        self.onnx_file = onnx_file
        self.max_length = int(max_length)
        # The activation sentence-transformers puts on top of the logits, read the
        # way it reads it: sentence_transformers.activation_fn, else the pre-4.0
        # sbert_ce_default_activation_function. Checked before the file is fetched.
        # ponytail: config.json only; a model saved by sentence-transformers 5+ that declares
        # its activation only in config_sentence_transformers.json is refused (the safe side).
        # Read that file too if such a model ever needs the onnx backend.
        config = AutoConfig.from_pretrained(model_name)
        st = getattr(config, "sentence_transformers", None)
        if st is not None and "activation_fn" in st:
            activation = st["activation_fn"]
        else:
            activation = getattr(config, "sbert_ce_default_activation_function", None)
        if config.num_labels != 1 or activation != IDENTITY:
            raise ValueError(
                "retrieval.cross_encoder_backend: onnx returns raw logits, so it supports "
                "only cross-encoders that declare an Identity activation, such as ms-marco "
                f"MiniLM; retrieval.cross_encoder_model {model_name!r} declares "
                f"{activation!r} with num_labels={config.num_labels}: use backend torch "
                "for this model")
        path = hf_hub_download(repo_id=model_name, filename=onnx_file)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.session = InferenceSession(path, providers=["CPUExecutionProvider"])
        # Exports differ (some take no token_type_ids) and onnxruntime refuses an
        # input it does not declare, so only the declared ones are fed.
        self.input_names = {i.name for i in self.session.get_inputs()}

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Raw logits, shape (n,), in the order of `pairs`."""
        order = np.argsort([-(len(q) + len(p)) for q, p in pairs])
        scores = np.empty(len(pairs), dtype=np.float32)
        # ponytail: batch 32 fixed to match sentence-transformers; make it a key only if a measurement asks.
        for start in range(0, len(order), 32):
            idx = order[start:start + 32]
            enc = self.tokenizer([pairs[i][0] for i in idx], [pairs[i][1] for i in idx],
                                 padding=True, truncation="longest_first",
                                 max_length=self.max_length, return_tensors="np")
            feed = {name: arr for name, arr in enc.items() if name in self.input_names}
            out = self.session.run(None, feed)[0]
            if out.shape != (len(idx), 1):
                raise ValueError(
                    f"retrieval.cross_encoder_onnx_file {self.onnx_file!r} returned an output "
                    f"of shape {out.shape} for {len(idx)} pair(s), not ({len(idx)}, 1): it "
                    "must be the model's single-label cross-encoder export")
            scores[idx] = out[:, 0]
        return scores
