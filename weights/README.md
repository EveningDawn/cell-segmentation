# Checkpoints

For the comparison, supply the final YOLO model_5-1 best.pt and RF-DETR 1250-query checkpoint_best_total.pth as `yolo_best.pt` and `rfdetr_best.pth`.

For SAM, obtain the official ViT-H checkpoint `sam_vit_h_4b8939.pth`. RF-DETR hybrid and Mask R-CNN notebooks require their experiment-specific checkpoints; inspect the notebook configuration.

The source uploads also contain `livecell_yolo_weights.pt`, `livecell_mask_model_final.pth`, and `cellpose_model_weights.pth`. They are excluded from Git; their correspondence to final reported runs was not verified. Retain them privately until provenance and redistribution permissions are confirmed.
