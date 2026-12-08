#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO 文件夹批量推理，并将检测结果保存为 JSON。

输出格式:
{
  "image_name": [
 [x, y, w, h, conf, clas_id],[],[]
  ]
}
"""
import json
import os

from ultralytics import YOLO

MULTI_INFER_MODE = False

# ============== 配置 ==============
model_pretrain = "/root/paddlejob/workspace/env_run/yangkun/ultralytics-main/ultralytics-main/save_checkpoints/chexin_add_biaopai/14w_part/last.pt"
# model_pretrain = "/root/paddlejob/workspace/env_run/yangkun/VLG/ultralytics-main/ultralytics-main/save_checkpoints/train_coco_clas_17_chexin_v2/weights/epoch75.pt"
# pic_pth = "/root/paddlejob/workspace/env_run/yangkun/VLG/all_det_datas/dataset/images/train_2/P_0aa9d18affedae0ee523d0eafecd685b_1746571877204.jpg"
pic_dir = "/root/paddlejob/workspace/env_run/yangkun/chexin/datasets/images/val_images_more"
output_json = "/root/paddlejob/workspace/env_run/yangkun/chexin/infer_res/16w_arrange/infer_res_val_coco_val_more.json"

if MULTI_INFER_MODE:
    all_epochs = range(84,93,3)
    model_pretrain = "/root/paddlejob/workspace/env_run/yangkun/VLG/ultralytics-main/ultralytics-main/save_checkpoints/train_coco_clas_17_chexin_v4_add_8k_datas_6_26/weights"
    pic_dir = "/root/paddlejob/workspace/env_run/yangkun/VLG/test_data/all_mark_images.txt"
    output_json = "/root/paddlejob/workspace/env_run/yangkun/VLG/test_data/clas_17_chexin_v4_e{}_val_images_more_pred_results.json"



img_size = [608,928]
rect_flag = True
conf_thres = 0.2
# ==================================


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(image_dir):
    """递归获取文件夹内所有图片路径。"""
    image_paths = []
    for root, _, files in os.walk(image_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTS:
                image_paths.append(os.path.join(root, fname))
    return sorted(image_paths)


def result_to_dict(result):
    """将单张图片的 YOLO result 转成 [[x, y, w, h, conf, cls_id], ...] 格式。"""
    items = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return items

    xywh_list = boxes.xywh.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()

    for xywh, conf, cls_id in zip(xywh_list, conf_list, cls_list):
        x, y, w, h = xywh
        items.append([
            round(float(x), 2),
            round(float(y), 2),
            round(float(w), 2),
            round(float(h), 2),
            round(float(conf), 6),
            int(cls_id),
        ])
    return items


def get_image_paths(pic_dir):
    """
    根据 pic_dir 类型获取所有图片路径：
    - txt 文件：每行一个图片路径
    - 单张图片：直接返回
    - 文件夹：递归获取所有图片
    """
    if pic_dir.endswith('.txt') and os.path.isfile(pic_dir):
        # txt 文件，每行一个图片路径
        paths = []
        with open(pic_dir, 'r', encoding='utf-8') as f:
            for line in f:
                p = line.strip()
                if p and os.path.splitext(p)[1].lower() in IMAGE_EXTS:
                    paths.append(p)
        return sorted(paths)
    elif os.path.isfile(pic_dir):
        # 单张图片
        ext = os.path.splitext(pic_dir)[1].lower()
        if ext in IMAGE_EXTS:
            return [pic_dir]
        return []
    elif os.path.isdir(pic_dir):
        # 文件夹，递归获取
        return list_images(pic_dir)
    else:
        print(f"[警告] pic_dir 不存在: {pic_dir}")
        return []


def predict_folder(model_path, image_dir, save_json, imgsz=800, rect=True, conf=0.25):
    """推理文件夹内所有图片，并将结果保存为 JSON。"""
    model = YOLO(model_path)
    image_paths = get_image_paths(image_dir)
    print(f"共找到 {len(image_paths)} 张图片")

    all_results = {}
    for i, image_path in enumerate(image_paths, start=1):
        results = model.predict(image_path, imgsz=imgsz, rect=rect, conf=conf, verbose=False)
        result = results[0]
        rel_path = os.path.splitext(os.path.basename(image_path))[0]
        all_results[rel_path] = result_to_dict(result)

        if i % 100 == 0:
            print(f"已处理 {i}/{len(image_paths)} 张")

    os.makedirs(os.path.dirname(save_json), exist_ok=True)
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"推理完成，结果已保存到: {save_json}")
    return all_results


def predict_single_image(model_path, image_path, imgsz=800, rect=True, conf=0.25):
    """推理单张图片，返回检测结果。"""
    model = YOLO(model_path)
    results = model.predict(image_path, imgsz=imgsz, rect=rect, conf=conf)
    return result_to_dict(results[0])


def predict_batch(model_path, pic_dir, save_json=None, imgsz=800, rect=True, conf=0.25):
    """
    批量推理，自动识别 pic_dir 为 txt/图片/文件夹。
    pic_dir 为单张图片时直接返回结果，否则保存 JSON。
    """
    model = YOLO(model_path)
    image_paths = get_image_paths(pic_dir)
    print(f"共找到 {len(image_paths)} 张图片")

    # 单张图片直接返回结果
    if len(image_paths) == 1 and os.path.isfile(pic_dir) and not pic_dir.endswith('.txt'):
        results = model.predict(image_paths[0], imgsz=imgsz, rect=rect, conf=conf)
        return result_to_dict(results[0])

    # 多张图片批量推理并保存 JSON
    all_results = {}
    base_dir = pic_dir if os.path.isdir(pic_dir) else os.path.dirname(pic_dir)
    for i, image_path in enumerate(image_paths, start=1):
        results = model.predict(image_path, imgsz=imgsz, rect=rect, conf=conf, verbose=False)
        result = results[0]
        rel_path = os.path.splitext(os.path.basename(image_path))[0]
        all_results[rel_path] = result_to_dict(result)

        if i % 100 == 0:
            print(f"已处理 {i}/{len(image_paths)} 张")

    if save_json:
        os.makedirs(os.path.dirname(save_json), exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"推理完成，结果已保存到: {save_json}")

    return all_results


def main():
    if not MULTI_INFER_MODE:
        predict_folder(
            model_path=model_pretrain,
            image_dir=pic_dir,
            save_json=output_json,
            imgsz=img_size,
            rect=rect_flag,
            conf=conf_thres,
        )
    else:
        for epoch in all_epochs:
            tmp_model_pth = os.path.join(model_pretrain, f"epoch{epoch}.pt")
            tmp_output_pth = output_json.format(epoch)
            if not os.path.exists(tmp_model_pth):
                print(f"模型文件不存在: {tmp_model_pth}")
                continue
            predict_folder(
                model_path=tmp_model_pth,
                image_dir=pic_dir,
                save_json=tmp_output_pth,
                imgsz=img_size,
                rect=rect_flag,
                conf=conf_thres,
            )
            print(f"Epoch:{epoch} 推理完成!!!")

if __name__ == "__main__":
    main()
