# Dataset
Use LIVECell images and COCO annotations. The comparison expects `LIVECell_rfdetr/train/_annotations.coco.json` and `LIVECell_rfdetr/test/_annotations.coco.json`, with test images under the test directory. Dataset conversion is not supplied for RF-DETR.

Other notebooks use COCO, YOLO instance-label and curated patch dataset layouts. See their preparation cells. The SAM script defaults to `data/LIVECell_dataset/images/livecell_test_images` and `data/LIVECell_dataset/annotations/LIVECell/livecell_coco_test.json`. Error analysis requires saved model predictions, not supplied here.
