"""Shared validation for LISA-RS and all ablation variants.

The evaluator uses the same logit threshold and metric implementation as the
standalone test script. In distributed runs each rank evaluates its own shard,
then count dictionaries are gathered and merged before metrics are reported.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.distributed as dist
import tqdm

from utils.LISA_4C.metrics import (
    COUNT_KEYS,
    confusion_counts,
    mask_from_logits,
    merge_counts,
    metrics_from_counts,
    summarize_classes,
)
from utils.utils import dict_to_cuda


def _as_classname(raw) -> str:
    if isinstance(raw, list):
        return str(raw[0]) if raw else "Unknown"
    return "Unknown" if raw is None else str(raw)


def _load_original_image(img_path: str, rgb_indices=(0, 1, 2)):
    """Load an RGB/NIR patch as a BGR image for visualization only."""

    if img_path.endswith(".npy"):
        arr = np.load(img_path)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = arr.transpose(1, 2, 0)
        arr = arr.astype(np.float32)
        if arr.size and arr.max() > 1.0:
            arr /= 255.0
        rgb = (np.clip(arr[:, :, list(rgb_indices)], 0.0, 1.0) * 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.imread(img_path)


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _gather_payload(payload: dict) -> list[dict]:
    if not (dist.is_available() and dist.is_initialized()):
        return [payload]
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, payload)
    return gathered


def _merge_payloads(payloads: list[dict]):
    class_counts = defaultdict(lambda: {key: 0 for key in COUNT_KEYS})
    sample_iou_sum = 0.0
    sample_count = 0

    for payload in payloads:
        sample_iou_sum += float(payload["sample_iou_sum"])
        sample_count += int(payload["sample_count"])
        for class_name, counts in payload["class_counts"].items():
            for key in COUNT_KEYS:
                class_counts[class_name][key] += int(counts.get(key, 0))

    return dict(class_counts), sample_iou_sum, sample_count


def _save_overlay(
    img_path: str,
    class_name: str,
    pred_mask: np.ndarray,
    iou: float,
    path: str,
    rgb_indices=(0, 1, 2),
):
    """Save one lightweight prediction overlay for qualitative inspection."""

    original = _load_original_image(img_path, rgb_indices)
    if original is None:
        return

    height, width = original.shape[:2]
    pred_vis = cv2.resize(
        pred_mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    canvas = original.copy()
    color_mask = np.zeros_like(canvas)
    color_mask[pred_vis] = [0, 255, 0]
    if pred_vis.any():
        canvas[pred_vis] = cv2.addWeighted(
            canvas[pred_vis], 0.5, color_mask[pred_vis], 0.5, 0
        )

    cv2.rectangle(canvas, (5, 5), (400, 45), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        f"{class_name} | IoU: {iou:.2f}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )
    stem = os.path.splitext(os.path.basename(img_path))[0]
    safe_class = class_name.replace(" ", "_")
    cv2.imwrite(os.path.join(path, f"{stem}_{safe_class}.jpg"), canvas)


def enhanced_validate(val_loader, model_engine, epoch, writer, args):
    """Evaluate a validation shard and return globally aggregated gIoU/cIoU."""

    primary = _rank() == 0
    max_visualizations = max(0, int(getattr(args, "max_val_visualizations", 32)))
    saved_visualizations = 0
    vis_dir = os.path.join(args.vis_save_path, f"epoch_{epoch}")
    if primary and max_visualizations:
        os.makedirs(vis_dir, exist_ok=True)

    local_class_counts = defaultdict(lambda: {key: 0 for key in COUNT_KEYS})
    local_sample_iou_sum = 0.0
    local_sample_count = 0
    forward_seconds = []

    model_engine.eval()
    iterator = tqdm.tqdm(val_loader, disable=not primary)

    for input_dict in iterator:
        image_paths = input_dict.get("image_paths", [])
        batch_classes = input_dict.get("sampled_classes_list", [])

        input_dict = dict_to_cuda(input_dict)
        if args.precision == "fp16":
            input_dict["images"] = input_dict["images"].half()
            input_dict["images_clip"] = input_dict["images_clip"].half()
        elif args.precision == "bf16":
            input_dict["images"] = input_dict["images"].bfloat16()
            input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
        else:
            input_dict["images"] = input_dict["images"].float()
            input_dict["images_clip"] = input_dict["images_clip"].float()

        input_dict["inference"] = True
        torch.cuda.synchronize()
        forward_start = time.perf_counter()
        with torch.no_grad():
            output_dict = model_engine(**input_dict)
        torch.cuda.synchronize()
        forward_seconds.append(time.perf_counter() - forward_start)

        for index, (pred_mask, gt_mask) in enumerate(
            zip(output_dict["pred_masks"], output_dict["gt_masks"])
        ):
            if index >= len(image_paths):
                continue

            class_name = _as_classname(
                batch_classes[index] if index < len(batch_classes) else "Unknown"
            )
            pred = mask_from_logits(pred_mask.detach().float().cpu().numpy()).squeeze()
            target = (gt_mask.detach().float().cpu().numpy() > 0.5).squeeze()
            valid = None
            labels = input_dict.get("label_list", [])
            if index < len(labels):
                valid = (labels[index].detach().cpu().numpy() != 255).squeeze()

            if pred.shape != target.shape:
                pred = cv2.resize(
                    pred.astype(np.uint8),
                    (target.shape[1], target.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            if valid is not None and valid.shape != target.shape:
                valid = cv2.resize(
                    valid.astype(np.uint8),
                    (target.shape[1], target.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            counts = confusion_counts(pred, target, valid_mask=valid)
            metrics = metrics_from_counts(counts)
            for key in COUNT_KEYS:
                local_class_counts[class_name][key] += counts[key]
            local_sample_iou_sum += float(metrics["iou"])
            local_sample_count += 1

            if primary:
                img_path = image_paths[index]
                print(
                    f"   -> [Val] Class: {class_name:<20} | "
                    f"IoU: {metrics['iou']:.4f} | Img: {os.path.basename(img_path)}"
                )
                if saved_visualizations < max_visualizations:
                    try:
                        _save_overlay(
                            img_path,
                            class_name,
                            pred,
                            float(metrics["iou"]),
                            vis_dir,
                            args.rgb_indices,
                        )
                        saved_visualizations += 1
                    except Exception as exc:
                        print(f"Visualization error for {img_path}: {exc}")

    local_payload = {
        "class_counts": dict(local_class_counts),
        "sample_iou_sum": local_sample_iou_sum,
        "sample_count": local_sample_count,
    }
    class_counts, sample_iou_sum, sample_count = _merge_payloads(
        _gather_payload(local_payload)
    )

    overall_counts = merge_counts(class_counts.values())
    overall_metrics = metrics_from_counts(overall_counts)
    per_class, macro = summarize_classes(class_counts)
    giou = sample_iou_sum / sample_count if sample_count else 0.0
    ciou = float(overall_metrics["iou"])

    if primary:
        print("\n=============================================")
        print(
            f"Validation complete. Visualizations: {vis_dir} "
            f"({saved_visualizations}/{max_visualizations} saved)"
        )
        print(f"gIoU: {giou:.4f} | cIoU: {ciou:.4f}")
        print(f"Overall Pixel Acc: {overall_metrics['pixel_accuracy']:.4f}")
        print("\n---------- Class-wise Metrics ----------")
        print(f"{'Class':<20}{'IoU':>9}{'Acc':>9}{'Prec':>9}{'Recall':>9}{'F1':>9}")
        for class_name, item in per_class.items():
            print(
                f"{class_name:<20}{item['iou']:>9.4f}{item['recall']:>9.4f}"
                f"{item['precision']:>9.4f}{item['recall']:>9.4f}{item['f1']:>9.4f}"
            )
        print("---------- Mean Metrics ----------")
        for key in ("mIoU", "mAcc", "mF1", "mPrecision", "mRecall"):
            print(f"{key:<10}: {macro[key]:.4f}")
        print("=============================================\n")

        if writer is not None:
            writer.add_scalar("val/gIoU", giou, epoch)
            writer.add_scalar("val/cIoU", ciou, epoch)
            writer.add_scalar("val/PixelAcc", overall_metrics["pixel_accuracy"], epoch)
            for key, value in macro.items():
                writer.add_scalar(f"val/{key}", value, epoch)
            for class_name, item in per_class.items():
                for key in ("iou", "recall", "f1", "precision"):
                    writer.add_scalar(
                        f"val_per_class_{key}/{class_name}", item[key], epoch
                    )

        log_path = getattr(args, "log_txt_path", None)
        if log_path:
            lines = [
                "",
                f"*** Epoch {epoch} Validation Metrics ***",
                f"gIoU : {giou:.4f}",
                f"cIoU : {ciou:.4f}",
                *(f"{key:<10}: {value:.4f}" for key, value in macro.items()),
                f"PixelAcc: {overall_metrics['pixel_accuracy']:.4f}",
                "--- per class ---",
            ]
            for class_name, item in per_class.items():
                lines.append(
                    f"  {class_name:<20} IoU={item['iou']:.4f} "
                    f"Acc={item['recall']:.4f} Prec={item['precision']:.4f} "
                    f"Rec={item['recall']:.4f} F1={item['f1']:.4f}"
                )
            lines.append("*************************************\n")
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines))

        log_dir = getattr(args, "log_dir", None)
        if log_dir:
            metrics_record = {
                "epoch": int(epoch),
                "latency": {
                    "interface": "reference-response-conditioned mask forward; excludes H2D, data loading and metrics",
                    "batch_size": int(args.val_batch_size),
                    "warmup_batches_excluded": min(10, len(forward_seconds)),
                    "measured_batches": max(0, len(forward_seconds)-10),
                    "mean_s": float(np.mean(forward_seconds[10:])) if len(forward_seconds)>10 else None,
                    "p95_s": float(np.percentile(forward_seconds[10:],95)) if len(forward_seconds)>10 else None,
                },
                "gIoU": float(giou),
                "cIoU": float(ciou),
                "pixel_accuracy": float(overall_metrics["pixel_accuracy"]),
                "sample_count": int(sample_count),
                "macro": {key: float(value) for key, value in macro.items()},
                "per_class": {
                    class_name: {
                        key: float(value) if isinstance(value, (float, np.floating)) else int(value)
                        for key, value in item.items()
                    }
                    for class_name, item in per_class.items()
                },
            }
            with open(
                os.path.join(log_dir, "validation_metrics.jsonl"),
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(json.dumps(metrics_record, sort_keys=True) + "\n")

    return float(giou), float(ciou)
