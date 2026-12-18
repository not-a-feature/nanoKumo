import argparse
import json
from pathlib import Path

import numpy as np
import openml
import torch
from sklearn.metrics import log_loss, roc_auc_score

from nanokumotabular.classifier import NanoKumoTabularClassifier
from nanokumotabular.model import resolve_checkpoint


def subsample_support(train: np.ndarray, y, max_support: int, seed: int) -> np.ndarray:
    """Keep the training rows up to `max_support`; above it, draw that many, one of each class first."""
    if len(train) <= max_support:
        return np.asarray(train)
    shuffled = np.random.default_rng(seed).permutation(train)
    _, first = np.unique(y.iloc[shuffled], return_index=True)
    mandatory = shuffled[first]
    remainder = shuffled[~np.isin(shuffled, mandatory)]
    return np.concatenate((mandatory, remainder[: max_support - len(mandatory)]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a nanoKumoTabular checkpoint on TabArena-Lite v0.1"
    )
    parser.add_argument("--checkpoint", default="m")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--max-support", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--task-id", type=int, action="append")
    args = parser.parse_args()
    assert args.query_batch_size > 0 and args.threads > 0 and args.max_support >= 2
    torch.set_num_threads(args.threads)

    suite = openml.study.get_suite(457)
    task_ids = args.task_id or suite.tasks
    assert set(task_ids) <= set(suite.tasks), (
        "All task IDs must belong to TabArena v0.1"
    )
    checkpoint = resolve_checkpoint(args.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    max_classes = state["model_kwargs"]["num_classes"]

    with args.output.open("x", encoding="utf-8") as output:
        for task_id in task_ids:
            task = openml.tasks.get_task(task_id, download_data=False)
            result = {"task_id": task_id, "repeat": 0, "fold": 0}
            if not isinstance(task, openml.tasks.OpenMLClassificationTask):
                result.update(status="skipped", reason="regression")
            elif len(task.class_labels) > min(max_classes, args.max_support):
                result.update(
                    status="skipped",
                    reason="too many classes for checkpoint or support cap",
                )
            else:
                train, test = task.get_train_test_split_indices(
                    repeat=0, fold=0, sample=0
                )
                dataset = task.get_dataset()
                X, y, _, _ = dataset.get_data(
                    target=task.target_name, dataset_format="dataframe"
                )
                selected = subsample_support(train, y, args.max_support, args.seed)
                estimator = NanoKumoTabularClassifier(
                    checkpoint, args.device, args.query_batch_size
                )
                estimator.fit(X.iloc[selected], y.iloc[selected])
                probabilities = estimator.predict_proba(X.iloc[test])
                target = y.iloc[test]
                if len(estimator.classes_) == 2:
                    metric = "roc_auc"
                    score = roc_auc_score(target, probabilities[:, 1])
                else:
                    metric = "log_loss"
                    score = log_loss(target, probabilities, labels=estimator.classes_)
                result.update(
                    status="pass",
                    dataset=dataset.name,
                    metric=metric,
                    score=score,
                    official_train_rows=len(train),
                    support_rows=len(selected),
                    query_rows=len(test),
                )
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
