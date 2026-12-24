# Checkpoints

Model checkpoints are not included in this repository.

For the model comparison, rename the following checkpoints:
- YOLO (model_5-1): best.pt → yolo_best.pt
- RF-DETR (1,250 queries): checkpoint_best_total.pth → rfdetr_best.pth
SAM requires the official ViT-H checkpoint sam_vit_h_4b8939.pth.

For the RF-DETR hybrid and Mask R-CNN experiments, refer to the checkpoint paths specified in the corresponding notebooks.
