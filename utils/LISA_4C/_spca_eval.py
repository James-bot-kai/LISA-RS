"""
共享的验证逻辑增强模块：基于 train_spca.validate 的原始流程，新增
    mIoU  (mean IoU across classes)
    mAcc  (mean per-class pixel accuracy, 取前景召回率 TP/(TP+FN))
    mF1   (mean per-class F1)
    mPrecision / mRecall (辅助指标)

同时保留原有 gIoU / cIoU / 每类 cIoU 的输出，返回值仍为 (giou, ciou)，
完全兼容 train_spca.main 中 `giou, ciou = validate(...)` 的调用约定。

为什么需要单独一个文件：
    train_spca_no_aspp.py 和 train_spca_no_sca.py 两个消融脚本都需要完全一致
    的评估代码，以保证三组实验（baseline / no_aspp / no_sca）指标可比。
    把增强版 validate 抽成共享模块，避免复制 130 行代码两次带来的漂移风险。

实现要点：
    1. 对每张验证图按它所属的 class_name 累加 TP / FP / FN / TN；
    2. 逐类先算 IoU / Precision / Recall / Accuracy(=Recall) / F1，再取均值；
    3. 所有新指标仅在 local_rank == 0 的进程上汇总，避免重复计算；
    4. TensorBoard / 控制台 / log_txt 三路同步写入，方便后续做表。

说明 mAcc 的约定：
    在二值 mask 的 per-class 评估里，"mAcc" 常见有两种定义：
        (a) 每类像素准确率 (TP+TN)/Total  —— 易被大量背景像素主导，看起来虚高；
        (b) 每类前景召回率 TP/(TP+FN)    —— 更能反映目标区域覆盖情况，
            与 mmsegmentation 等主流框架的 mAcc 定义一致。
    本文件采用 (b)，同时额外输出 overall pixel accuracy 便于对照。
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import tqdm

from utils.utils import AverageMeter, Summary, dict_to_cuda


def _as_classname(raw):
    """把 sampled_classes_list 里的各种花样统一成单个字符串 class 名。"""
    if isinstance(raw, list):
        return raw[0] if len(raw) > 0 else "Unknown"
    if raw is None:
        return "Unknown"
    return str(raw)


def _load_original_image(img_path):
    """按 train_spca 的原始逻辑读回 BGR 原图，供可视化使用。"""
    if img_path.endswith(".npy"):
        arr = np.load(img_path)
        if arr.shape[0] in [3, 4]:
            arr = arr.transpose(1, 2, 0)
        return cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    return cv2.imread(img_path)


def enhanced_validate(val_loader, model_engine, epoch, writer, args):
    """
    完全复刻 train_spca.validate 的可视化 / 日志行为，外加 mIoU / mAcc / mF1 输出。

    返回:
        giou (float), ciou (float)   —— 与 train_spca.validate 保持一致
    """
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    # 每类 TP / FP / FN / TN / 总像素
    class_tp, class_fp, class_fn, class_tn, class_total = {}, {}, {}, {}, {}

    vis_dir = os.path.join(args.vis_save_path, f"epoch_{epoch}")
    heatmap_base_dir = "/root/autodl-tmp/vis_heatmaps"
    if args.local_rank == 0:
        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(heatmap_base_dir, exist_ok=True)

    model_engine.eval()

    for batch_idx, input_dict in enumerate(tqdm.tqdm(val_loader)):
        image_paths = input_dict.get("image_paths", [])
        batch_classes = input_dict.get("sampled_classes_list", [])

        torch.cuda.empty_cache()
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
        input_dict["vis_save_path"] = (
            os.path.join(heatmap_base_dir, f"epoch_{epoch}_batch_{batch_idx}")
            if batch_idx < 5
            else None
        )

        with torch.no_grad():
            output_dict = model_engine(**input_dict)

        pred_masks = output_dict["pred_masks"]
        gt_masks = output_dict["gt_masks"]

        for i, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            if args.local_rank != 0:
                continue
            if i >= len(image_paths):
                continue

            img_path = image_paths[i]
            cls_name = _as_classname(
                batch_classes[i] if i < len(batch_classes) else "Unknown"
            )

            try:
                ori_image = _load_original_image(img_path)
                if ori_image is None:
                    continue
                h_ori, w_ori = ori_image.shape[0], ori_image.shape[1]

                pred_np = (pred_mask > 0).float().cpu().numpy().squeeze()
                gt_np = (gt_mask > 0.5).float().cpu().numpy().squeeze()

                pred_vis = cv2.resize(
                    (pred_np * 255).astype(np.uint8),
                    (w_ori, h_ori),
                    interpolation=cv2.INTER_NEAREST,
                )
                gt_vis = cv2.resize(
                    (gt_np * 255).astype(np.uint8),
                    (w_ori, h_ori),
                    interpolation=cv2.INTER_NEAREST,
                )

                pred_bin = pred_vis > 0
                gt_bin = gt_vis > 0

                # 基础四元组
                tp = int(np.logical_and(pred_bin, gt_bin).sum())
                fp = int(np.logical_and(pred_bin, np.logical_not(gt_bin)).sum())
                fn = int(np.logical_and(np.logical_not(pred_bin), gt_bin).sum())
                tn = int(
                    np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum()
                )
                total = tp + fp + fn + tn

                union = tp + fp + fn
                this_iou = tp / (union + 1e-6)

                intersection_meter.update(tp)
                union_meter.update(union)
                acc_iou_meter.update(this_iou, n=1)

                if cls_name not in class_tp:
                    class_tp[cls_name] = 0
                    class_fp[cls_name] = 0
                    class_fn[cls_name] = 0
                    class_tn[cls_name] = 0
                    class_total[cls_name] = 0
                class_tp[cls_name] += tp
                class_fp[cls_name] += fp
                class_fn[cls_name] += fn
                class_tn[cls_name] += tn
                class_total[cls_name] += total

                print(
                    f"   -> [Val] Class: {cls_name:<10} | IoU: {this_iou:.4f} "
                    f"| Img: {os.path.basename(img_path)}"
                )

                # ---------- 可视化（与原 validate 完全一致） ----------
                vis_img = ori_image.copy()
                color_mask = np.zeros_like(vis_img)
                color_mask[pred_bin] = [0, 255, 0]
                if pred_bin.any():
                    vis_img[pred_bin] = cv2.addWeighted(
                        vis_img[pred_bin], 0.5, color_mask[pred_bin], 0.5, 0
                    )
                cv2.rectangle(vis_img, (5, 5), (400, 45), (0, 0, 0), -1)
                cv2.putText(
                    vis_img,
                    f"{cls_name} | IoU: {this_iou:.2f}",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )
                if img_path.endswith(".npy"):
                    save_name = os.path.basename(img_path).replace(
                        ".npy", f"_{cls_name}.jpg"
                    )
                else:
                    save_name = (
                        os.path.splitext(os.path.basename(img_path))[0]
                        + f"_{cls_name}.jpg"
                    )
                cv2.imwrite(os.path.join(vis_dir, save_name), vis_img)

            except Exception as e:
                print(f"Visualization / Metric Error: {e}")
                continue

    # ---------- 汇总 ----------
    giou = float(acc_iou_meter.avg) if acc_iou_meter.count > 0 else 0.0
    ciou = float(intersection_meter.sum) / (float(union_meter.sum) + 1e-6)

    if args.local_rank == 0:
        per_iou, per_acc, per_f1, per_prec, per_rec = {}, {}, {}, {}, {}
        for c in sorted(class_tp.keys()):
            tp, fp, fn = class_tp[c], class_fp[c], class_fn[c]
            prec = tp / (tp + fp + 1e-6)
            rec = tp / (tp + fn + 1e-6)
            per_iou[c] = tp / (tp + fp + fn + 1e-6)
            per_prec[c] = prec
            per_rec[c] = rec
            per_acc[c] = rec  # 采用 TP/(TP+FN) 作为 mAcc 定义
            per_f1[c] = 2 * prec * rec / (prec + rec + 1e-6)

        if len(per_iou) > 0:
            miou = float(np.mean(list(per_iou.values())))
            macc = float(np.mean(list(per_acc.values())))
            mf1 = float(np.mean(list(per_f1.values())))
            mprec = float(np.mean(list(per_prec.values())))
            mrec = float(np.mean(list(per_rec.values())))
        else:
            miou = macc = mf1 = mprec = mrec = 0.0

        total_pixels = sum(class_total.values())
        total_correct = sum(class_tp[c] + class_tn[c] for c in class_tp)
        overall_acc = total_correct / (total_pixels + 1e-6)

        print("\n=============================================")
        print(f"Validation Done. Images saved to: {vis_dir}")
        print(f"Overall gIoU: {giou:.4f} | Overall cIoU: {ciou:.4f}")
        print(f"Overall Pixel Acc: {overall_acc:.4f}")
        print("\n---------- Class-wise Metrics ----------")
        print(
            f"{'Class':<20}{'IoU':>9}{'Acc':>9}{'Prec':>9}{'Recall':>9}{'F1':>9}"
        )
        for c in sorted(per_iou.keys()):
            print(
                f"{c:<20}{per_iou[c]:>9.4f}{per_acc[c]:>9.4f}"
                f"{per_prec[c]:>9.4f}{per_rec[c]:>9.4f}{per_f1[c]:>9.4f}"
            )
        print("---------- Mean Metrics ----------")
        print(f"mIoU : {miou:.4f}")
        print(f"mAcc : {macc:.4f}")
        print(f"mF1  : {mf1:.4f}")
        print(f"mPrec: {mprec:.4f}")
        print(f"mRec : {mrec:.4f}")
        print("=============================================\n")

        # TensorBoard
        if writer is not None:
            writer.add_scalar("val/gIoU", giou, epoch)
            writer.add_scalar("val/cIoU", ciou, epoch)
            writer.add_scalar("val/mIoU", miou, epoch)
            writer.add_scalar("val/mAcc", macc, epoch)
            writer.add_scalar("val/mF1", mf1, epoch)
            writer.add_scalar("val/mPrecision", mprec, epoch)
            writer.add_scalar("val/mRecall", mrec, epoch)
            writer.add_scalar("val/PixelAcc", overall_acc, epoch)
            for c in per_iou:
                writer.add_scalar(f"val_per_class_IoU/{c}", per_iou[c], epoch)
                writer.add_scalar(f"val_per_class_Acc/{c}", per_acc[c], epoch)
                writer.add_scalar(f"val_per_class_F1/{c}", per_f1[c], epoch)
                writer.add_scalar(f"val_per_class_Prec/{c}", per_prec[c], epoch)
                writer.add_scalar(f"val_per_class_Recall/{c}", per_rec[c], epoch)

        # 文本日志
        try:
            log_msg_lines = [
                "",
                f"*** Epoch {epoch} Validation Metrics ***",
                f"gIoU : {giou:.4f}",
                f"cIoU : {ciou:.4f}",
                f"mIoU : {miou:.4f}",
                f"mAcc : {macc:.4f}",
                f"mF1  : {mf1:.4f}",
                f"mPrec: {mprec:.4f}",
                f"mRec : {mrec:.4f}",
                f"PixelAcc: {overall_acc:.4f}",
                "--- per class ---",
            ]
            for c in sorted(per_iou.keys()):
                log_msg_lines.append(
                    f"  {c:<20} IoU={per_iou[c]:.4f} "
                    f"Acc={per_acc[c]:.4f} Prec={per_prec[c]:.4f} "
                    f"Rec={per_rec[c]:.4f} F1={per_f1[c]:.4f}"
                )
            log_msg_lines.append("*************************************\n")
            log_msg = "\n".join(log_msg_lines)
            log_path = getattr(args, "log_txt_path", None)
            if log_path:
                with open(log_path, "a") as f:
                    f.write(log_msg)
        except Exception as e:
            print(f"Log write error: {e}")

    return giou, ciou
