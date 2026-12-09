"""Posel's 3-architecture Human-vs-AI detector super-ensemble (ModernBERT-base + DeBERTa-v3-large + RoBERTa-base),
loaded from the weights he published in poseljacob/Inkling-2-Mini-tweet-v5/human_detector_v5. 92.6% held-out AUC on tweets.

Weights: 0.40 ModernBERT + 0.35 DeBERTa + 0.25 RoBERTa, exactly as in train_writer_v5.SuperEnsembleV5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

import os

ROOT = Path(__file__).resolve().parent
POSEL_ROOT = ROOT / "detector" / "human_detector_v5"
DET_ROOT = POSEL_ROOT  # kept for reference; SuperEnsemble resolves per-model dirs below
MAX_LEN = 320
MODELS = ("modernbert_base", "roberta_base", "deberta_v3_large")


def _done(d: Path) -> bool:
    return (d / "DONE").exists()


def resolve_dirs(version: str | None = None) -> dict[str, Path]:
    """Newest finished multi-format fine-tune per architecture, falling back to Posel's tweet weights."""
    version = version or os.environ.get("HW_DETECTOR")
    order = [version] if version else ["detector_v2", "detector_v1"]
    out = {}
    for m in MODELS:
        out[m] = POSEL_ROOT / m
        if version == "posel":
            continue
        for v in order:
            if v and _done(ROOT / v / m):
                out[m] = ROOT / v / m
                break
    return out
DB_BASE = "desklib/ai-text-detector-v1.01"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DebertaMeanPoolDetector(nn.Module):
    def __init__(self, base_id: str = DB_BASE):
        super().__init__()
        self.cfg = AutoConfig.from_pretrained(base_id)
        self.model = AutoModel.from_config(self.cfg)
        self.classifier = nn.Linear(self.cfg.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).expand(h.size()).float()
        pooled = (h * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)
        return self.classifier(pooled).view(-1)


@torch.no_grad()
def predict_cls_p_human(model, tok, texts, device, batch_size=32, is_deberta=False):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        if is_deberta:
            probs = torch.sigmoid(model(**enc)).detach().float().cpu().tolist()
        else:
            probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].detach().float().cpu().tolist()
        out.extend(round(float(p), 4) for p in probs)
    return out


class SuperEnsemble:
    def __init__(self, device: torch.device | None = None, version: str | None = None):
        self.device = device or get_device()
        d = resolve_dirs(version)
        self.dirs = {k: str(v.relative_to(ROOT)) for k, v in d.items()}
        self.mb_tok = AutoTokenizer.from_pretrained(POSEL_ROOT / "modernbert_base")
        self.mb_mod = AutoModelForSequenceClassification.from_pretrained(d["modernbert_base"]).to(self.device).eval()
        self.rb_tok = AutoTokenizer.from_pretrained(POSEL_ROOT / "roberta_base")
        self.rb_mod = AutoModelForSequenceClassification.from_pretrained(d["roberta_base"]).to(self.device).eval()
        self.db_tok = AutoTokenizer.from_pretrained(POSEL_ROOT / "deberta_v3_large")
        self.db_mod = DebertaMeanPoolDetector(DB_BASE)
        self.db_mod.load_state_dict(torch.load(d["deberta_v3_large"] / "state_dict.pt", map_location="cpu"))
        self.db_mod.to(self.device).eval()

    def predict_parts(self, texts: list[str], batch_size: int = 24) -> dict[str, list[float]]:
        if not texts:
            return {"mb": [], "rb": [], "db": [], "ens": []}
        p_mb = predict_cls_p_human(self.mb_mod, self.mb_tok, texts, self.device, batch_size)
        p_rb = predict_cls_p_human(self.rb_mod, self.rb_tok, texts, self.device, batch_size)
        p_db = predict_cls_p_human(self.db_mod, self.db_tok, texts, self.device, 16, is_deberta=True)
        ens = [round(0.40 * a + 0.35 * c + 0.25 * b, 4) for a, b, c in zip(p_mb, p_rb, p_db)]
        return {"mb": p_mb, "rb": p_rb, "db": p_db, "ens": ens}

    def predict_p_human(self, texts: list[str], batch_size: int = 24) -> list[float]:
        return self.predict_parts(texts, batch_size)["ens"]


def load_detector():
    """The light multi-format probe ensemble if one has been fitted (see probe.py), else Posel's tweet-only ensemble."""
    import os as _os
    from probe import PROBE_ROOT, ProbeEnsemble
    if _os.environ.get("HW_DETECTOR") != "posel" and any(PROBE_ROOT.glob("*/DONE")):
        return ProbeEnsemble(_os.environ.get("HW_PROBE"))
    return SuperEnsemble()


if __name__ == "__main__":
    import json
    ens = SuperEnsemble()
    texts = [l for l in sys.stdin.read().split("\n\n") if l.strip()] if not sys.stdin.isatty() else [
        "had to do it, meme was too good, periodic table live now in @GoogleAIStudio : )",
        "Couldn't resist the meme 🧪\n\nThe periodic table is now live in @GoogleAIStudio. Go break it.",
    ]
    for t, parts in zip(texts, zip(*ens.predict_parts(texts).values())):
        print(json.dumps({"mb": parts[0], "rb": parts[1], "db": parts[2], "ens": parts[3]}), "|", t[:80].replace("\n", " "))
