"""Modal worker for training QPAF, QARF, QPAF-SA, and QARF-SA fusion gates (Report §3.4, §4.3–4.4).

Uses ``qpaf.features.build_features`` and ``qpaf.fusion.{FusionGate, AnchoredFusionGate}``
directly so training and offline evaluation share one implementation.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

from qpaf.features import build_features
from qpaf.fusion import LOG_TAU_BOUNDS, AnchoredFusionGate, FusionGate
from qpaf.metrics import query_metrics, rank_items

MODAL_SPEC = {
    "app_name": "qpaf-train-gates",
    "gpu": "L4",
    "report_section": "§3.4, §4.3–4.4",
    "default_seeds": (20260820, 20260821, 20260822),
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py",
}


def make_gate(kind: str, granularity: str, *, anchor=(0.0, 0.1, 0.9), seed: int = 20260820):
    """Instantiate a fusion gate matching Report §3.3–3.4."""
    if kind == "original":
        return FusionGate(granularity=granularity, seed=seed)
    if kind == "anchored":
        return AnchoredFusionGate(anchor=anchor, granularity=granularity)
    raise ValueError(f"Unsupported gate kind: {kind!r}")


def pairwise_training_loss(scores, labels, mask):
    """Average logistic loss over positive-negative pairs, then over queries."""
    import torch
    from torch.nn.functional import softplus

    losses = []
    for row, labels_row, active in zip(scores, labels, mask):
        positive = row[active & (labels_row == 1)]
        negative = row[active & (labels_row == 0)]
        if positive.numel() and negative.numel():
            losses.append(softplus(negative[None, :] - positive[:, None]).mean())
    if not losses:
        raise ValueError("No query has both a positive and a negative candidate")
    return torch.stack(losses).mean()


def _prepare_queries(queries, device):
    import torch

    batch = build_features(queries["raw_scores"], queries["query_texts"], queries["page_ids"], queries.get("mask"))
    inputs = tuple(torch.as_tensor(array, device=device) for array in (batch.values, batch.scores, batch.mask))
    labels = torch.as_tensor(queries["labels"], device=device)
    if labels.shape != inputs[2].shape or not (((labels == 0) | (labels == 1)) | ~inputs[2]).all():
        raise ValueError("Active candidate labels must be binary and align with the query scores")
    return inputs, labels


def _validation_ndcg(scores, page_ids, labels, mask, relevant_totals):
    total = 0.0
    for row, ids, label_row, active, relevant in zip(scores, page_ids, labels, mask, relevant_totals):
        ids = [page_id for page_id, valid in zip(ids, active) if valid]
        labels_ranked = label_row[active][rank_items(ids, row[active])]
        total += query_metrics(labels_ranked, min(10, relevant))["ndcg_at_10"]
    return total / len(scores)


def train_gate(
    training: dict,
    validation: dict | None = None,
    *,
    kind: str = "original",
    granularity: str = "page",
    anchor: tuple[float, float, float] = (0.0, 0.1, 0.9),
    epochs: int = 20,
    lr: float = 1e-2,
    seed: int = 20260820,
    device: str = "cpu",
) -> dict:
    """Fit a gate on training queries and select its state by validation nDCG@10.

    Both splits supply rectangular raw_scores, query_texts, page_ids and labels,
    with an optional boolean padding mask. Validation also supplies relevant_totals
    counting all qrels positives, including pages absent from the candidates.
    """
    import torch

    original = kind == "original"
    if original and validation is None:
        raise ValueError("Original gate training requires held-out validation queries")
    if epochs < 1:
        raise ValueError("epochs must be positive")

    inputs, labels = _prepare_queries(training, device)
    mask = inputs[2]
    learnable = ((labels == 1) & mask).any(dim=1)
    if original:
        learnable &= ((labels == 0) & mask).any(dim=1)
    if not learnable.any():
        raise ValueError("No training query has the labels required by the loss")

    if validation is not None:
        val_inputs, val_labels = _prepare_queries(validation, device)
        val_mask = val_inputs[2].cpu().numpy()
        val_labels = val_labels.cpu().numpy()
        relevant_totals = list(validation["relevant_totals"])
        if len(relevant_totals) != len(val_labels) or any(
            isinstance(total, bool) or not isinstance(total, Integral) or total < max(1, positives)
            for total, positives in zip(relevant_totals, ((val_labels == 1) & val_mask).sum(axis=1))
        ):
            raise ValueError("Validation relevant_totals must cover all positive candidates in each query")
        relevant_totals = [int(total) for total in relevant_totals]

    with torch.random.fork_rng(devices=[]):
        module = make_gate(kind, granularity, anchor=anchor, seed=seed).to_torch_module()
        if original:
            # The archived trainer seeds a float32 linear layer before converting to float64.
            torch.random.default_generator.manual_seed(seed)
            module.linear = torch.nn.Linear(
                module.linear.in_features, module.linear.out_features, dtype=torch.float32, device="cpu"
            ).double()
    module.to(device)
    optimizer = torch.optim.Adam(module.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    batch_size = 16 if original else len(labels)
    best_epoch, best_state, validation_history = None, None, []
    for epoch in range(1, epochs + 1):
        module.train()
        order = torch.randperm(len(labels), generator=generator) if original else torch.arange(len(labels))
        losses = []
        for rows in order.split(batch_size):
            rows = rows.to(device)
            rows = rows[learnable[rows]]
            if rows.numel() == 0:
                continue
            active = mask[rows]
            optimizer.zero_grad()
            _, scores = module(*(array[rows] for array in inputs))
            if original:
                loss = pairwise_training_loss(scores, labels[rows], active)
            else:
                logits = scores / module.log_tau.clamp(*LOG_TAU_BOUNDS).exp()
                log_z = logits.masked_fill(~active, -torch.inf).logsumexp(dim=1)
                log_pos = logits.masked_fill(~(active & (labels[rows] == 1)), -torch.inf).logsumexp(dim=1)
                loss = (log_z - log_pos).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())

        if validation is not None:
            module.eval()
            with torch.inference_mode():
                _, val_scores = module(*val_inputs)
            ndcg = _validation_ndcg(val_scores.cpu().numpy(), validation["page_ids"], val_labels, val_mask, relevant_totals)
            validation_history.append(ndcg)
            if best_epoch is None or ndcg > validation_history[best_epoch - 1]:
                best_epoch = epoch
                best_state = {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}

    return {
        "kind": kind,
        "granularity": granularity,
        "seed": seed,
        "final_loss": sum(losses) / len(losses),
        "best_epoch": best_epoch,
        "validation_ndcg_at_10": validation_history,
        "state_dict": best_state if best_state is not None else {n: v.cpu() for n, v in module.state_dict().items()},
    }


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5")
        .add_local_dir(str(repo_src), remote_path="/root/src")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def train_single_gate(
        raw_scores: list,
        query_texts: list[str],
        page_ids: list[list[str]],
        labels: list[list[int]],
        *,
        kind: str = "anchored",
        granularity: str = "page",
        anchor: tuple[float, float, float] = (0.0, 0.1, 0.9),
        epochs: int = 20,
        lr: float = 1e-2,
        seed: int = 20260820,
        validation: dict | None = None,
        mask: list[list[bool]] | None = None,
    ) -> dict:
        import sys

        sys.path.insert(0, "/root/src")
        training = dict(raw_scores=raw_scores, query_texts=query_texts, page_ids=page_ids, labels=labels, mask=mask)
        return train_gate(
            training, validation, kind=kind, granularity=granularity, anchor=anchor, epochs=epochs,
            lr=lr, seed=seed, device="cuda",
        )

    return app
