# IoU threshold analysis

Agentic Cell Segmentation

Supplement 7.1

Eileen Wu

November 11, 2026

7.1 Analyzing Performance at Different IoU Thresholds

We further evaluate the segmentation performance of the three systems across different Intersection over Union (IoU) thresholds, running from 0.50 to 0.95. The Average Precision (AP) and Average Recall (AR) at each threshold are presented in Figure 7. Evaluating performance across multiple IoU thresholds provides a more comprehensive assessment of segmentation quality, as higher thresholds impose stricter requirements on the spatial overlap between predicted masks and ground-truth annotations.

As shown in Figure 7, all three systems exhibit a decreasing trend in both AP and AR as the IoU threshold increases. This behavior is expected because higher IoU thresholds require more precise segmentation boundaries for a prediction to be considered correct. At relatively low and moderate thresholds (0.50 to 0.75), the proposed agentic framework and the hybrid system consistently outperform the end-to-end model, particularly in terms of average precision. This suggests that both systems are more effective at generating segmentation masks that closely match the ground-truth regions. At higher IoU thresholds (0.80-0.95), the performance of all three systems declines more noticeably, reflecting the increasing difficulty of achieving near-perfect spatial overlap.

Furthermore, the convergence of AP and AR values at very high IoU thresholds does not necessarily indicate equivalent segmentation abilities. Rather, it reflects how the increasingly restrictive evaluation criterion, under which relatively few predictions from any system satisfy the required overlap. Consequently, differences in segmentation quality that are apparent at lower thresholds become less distinguishable when evaluated at higher ones, but this does not mean the models perform similarly overall.

These results demonstrate that the proposed agentic framework and the hybrid system achieve substantially stronger segmentation performance than the end-to-end baseline across a broad range of IoU thresholds. The proposed framework is particularly competitive in maintaining recall at moderate thresholds, highlighting its effectiveness in identifying target regions while preserving reasonable segmentation accuracy.