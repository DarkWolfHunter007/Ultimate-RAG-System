"""Local CPU inference for benchmark fixtures only."""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class Model:
    def __init__(self, path, max_tokens, filename="model_quint8_avx2.onnx"):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=max_tokens)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path / filename), opts,
                                            providers=["CPUExecutionProvider"])

    def predict(self, texts, embed=False, cls=False):
        parts = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch(texts[start:start+16])
            inputs = {key: np.asarray([getattr(t, attr) for t in batch], dtype=np.int64)
                      for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                        ("token_type_ids", "type_ids"))}
            output = self.session.run(None, {i.name: inputs[i.name] for i in self.session.get_inputs()})[0]
            if embed:
                mask = inputs["attention_mask"][:, :, None].astype(np.float32)
                output = output[:, 0] if cls else (output * mask).sum(axis=1) / mask.sum(axis=1)
                output /= np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
            parts.append(output)
        return np.concatenate(parts)
