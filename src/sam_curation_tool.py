import os
import json
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import pycocotools.mask as mask_util
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from curation_tool import multi_stage_curation
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ==============================================================================
#                                CONFIGURATION
# ==============================================================================

# --- PATHS ---
TEST_IMAGES_DIR = os.environ.get("LIVECELL_TEST_IMAGES", "data/LIVECell_dataset/images/livecell_test_images") 
TEST_JSON_PATH = os.environ.get("LIVECELL_TEST_JSON", "data/LIVECell_dataset/annotations/LIVECell/livecell_coco_test.json")
OUTPUT_DIR = os.environ.get("SAM_OUTPUT_DIR", "outputs/sam_vit_h_curation_hybrid")
VIS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "stitched_visualizations")

# SAM Model Configuration
SAM_CHECKPOINT = os.environ.get("SAM_CHECKPOINT", "weights/sam_vit_h_4b8939.pth")
MODEL_TYPE = "vit_h"

# Pipeline Settings
FG_THRESHOLD = 6.0
PATCH_PADDING = 15  
GRID_SIZE = 4 
LOW_THRESHOLD, MAYBE_THRESHOLD, HIGH_THRESHOLD = 20, 50, 200
CONTAINMENT_THRESHOLD = 0.2  

# SAM Filtering Settings (Smart Exclusion of Giant Artifacts/Background)
RELATIVE_SIZE_FACTOR = 4.0

# --- NMS CONFIGURATION ---
USE_GLOBAL_NMS = True    
NMS_THRESHOLD = 0.4      

CELL_TYPES = ["A172", "BT474", "BV2", "Huh7", "MCF7", "RatC6", "SHSY5Y", "SkBr3", "SKOV3"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIS_OUTPUT_DIR, exist_ok=True)

# ==============================================================================
#                               HELPER FUNCTIONS
# ==============================================================================

def apply_global_nms(results, threshold=0.4):
    """Suppresses duplicate and overlapping predicted masks across patches."""
    if not results: 
        return []
    
    # Sort detections by confidence score descending
    results = sorted(results, key=lambda x: x['score'], reverse=True)
    rles = []
    for r in results:
        rle = r['segmentation'].copy()
        if isinstance(rle['counts'], str):
            rle['counts'] = rle['counts'].encode('utf-8')
        rles.append(rle)
    
    ious = mask_util.iou(rles, rles, [0] * len(rles))
    keep_indices = []
    ignored_indices = set()
    
    for i in range(len(results)):
        if i in ignored_indices: 
            continue
        keep_indices.append(i)
        for j in range(i + 1, len(results)):
            if j not in ignored_indices and ious[i, j] > threshold:
                ignored_indices.add(j)
                
    return [results[idx] for idx in keep_indices]

def get_foreground_percentage(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    max_freq_pixel_value = np.argmax(hist)
    background = np.full(gray.shape, max_freq_pixel_value, dtype=np.uint8)
    foreground = cv2.absdiff(gray, background)
    _, binary = cv2.threshold(foreground, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (np.count_nonzero(binary == 255) / binary.size) * 100

def get_image_path(base_dir, file_name):
    path = os.path.join(base_dir, file_name)
    if os.path.exists(path): 
        return path
    for cell_type in CELL_TYPES:
        path = os.path.join(base_dir, cell_type, file_name)
        if os.path.exists(path): 
            return path
    return None

def binary_mask_to_rle(binary_mask):
    rle = mask_util.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle['counts'] = rle['counts'].decode('utf-8')
    return rle

def filter_sam_masks(masks, relative_size_factor=4.0):
    """
    Applies the smart exclusion check: drops the largest mask if it disproportionately
    covers the patch background compared to the second largest candidate.
    """
    if not masks:
        return []
    
    sorted_masks = sorted(masks, key=lambda ann: ann['area'], reverse=True)
    largest_area = sorted_masks[0]['area']
    second_largest_area = sorted_masks[1]['area'] if len(sorted_masks) > 1 else 0

    exclude_largest = (largest_area >= relative_size_factor * second_largest_area)
    
    if exclude_largest:
        return sorted_masks[1:]
    return sorted_masks

def process_curation_batch_sam(contours, mask_generator, source_image, image_id, img_results):
    """
    Infers on sparse curation contour patches using SAM and applies the local
    containment test before shifting to full-image coordinate space.
    """
    img_h, img_w = source_image.shape[:2]
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w == 0 or h == 0: 
            continue
        
        x_pad, y_pad = max(0, x - PATCH_PADDING), max(0, y - PATCH_PADDING)
        x2_pad, y2_pad = min(img_w, x + w + PATCH_PADDING), min(img_h, y + h + PATCH_PADDING)
        w_pad, h_pad = x2_pad - x_pad, y2_pad - y_pad
        
        patch_bgr = source_image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
        patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
        
        # Automatic mask generation via SAM
        raw_masks = mask_generator.generate(patch_rgb)
        filtered_masks = filter_sam_masks(raw_masks, RELATIVE_SIZE_FACTOR)
        if not filtered_masks:
            continue

        # Create trigger mask for containment check
        contour_local = contour.copy()
        contour_local[:, 0, 0] -= x_pad
        contour_local[:, 0, 1] -= y_pad
        trigger_mask = np.zeros((h_pad, w_pad), dtype=np.uint8)
        cv2.drawContours(trigger_mask, [contour_local], -1, 1, cv2.FILLED)
        trigger_bool = trigger_mask.astype(bool)

        for ann in filtered_masks:
            mask = ann['segmentation']
            if mask.shape[:2] != (h_pad, w_pad):
                mask = cv2.resize(mask.astype(np.uint8), (w_pad, h_pad), interpolation=cv2.INTER_NEAREST).astype(bool)
            
            mask_sum = mask.sum()
            if mask_sum == 0:
                continue

            intersection = np.logical_and(trigger_bool, mask).sum()
            containment = intersection / mask_sum
            
            if containment > CONTAINMENT_THRESHOLD:
                full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                full_mask[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad] = mask.astype(np.uint8)
                
                # Shift local SAM bbox [x, y, w, h] to full image space
                lx, ly, lw, lh = ann['bbox']
                global_bbox = [float(lx + x_pad), float(ly + y_pad), float(lw), float(lh)]
                confidence_score = float(ann.get('predicted_iou', ann.get('stability_score', 1.0)))

                img_results.append({
                    "image_id": int(image_id),
                    "category_id": 1,
                    "segmentation": binary_mask_to_rle(full_mask),
                    "bbox": global_bbox,
                    "score": confidence_score
                })

# ==============================================================================
#                                MAIN PIPELINE
# ==============================================================================

def run_full_evaluation():
    print("=== 1. Loading Test Dataset ===")
    with open(TEST_JSON_PATH, 'r') as f:
        dataset_data = json.load(f)

    for key in ['annotations', 'images']:
        if isinstance(dataset_data.get(key), dict):
            dataset_data[key] = list(dataset_data[key].values())
    
    for img in dataset_data.get('images', []):
        try: 
            img['id'] = int(img['id'])
        except Exception: 
            pass
    for ann in dataset_data.get('annotations', []):
        try: 
            ann['id'] = int(ann['id'])
            ann['image_id'] = int(ann['image_id'])
        except Exception: 
            pass

    coco_gt = COCO()
    coco_gt.dataset = dataset_data
    coco_gt.createIndex()
    image_ids = coco_gt.getImgIds()

    print(f"\n=== 2. Loading Segment Anything Model ({MODEL_TYPE}) ===")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=DEVICE)
    mask_generator = SamAutomaticMaskGenerator(sam)

    all_results = []

    print("\n=== 3. Running Strategy-Based Inference with SAM ===")
    for img_id in tqdm(image_ids):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = get_image_path(TEST_IMAGES_DIR, img_info['file_name'])
        if img_path is None: 
            continue

        image = cv2.imread(img_path)
        if image is None: 
            continue
        h, w = image.shape[:2]

        fg_percent = get_foreground_percentage(image)
        image_results = []

        if fg_percent <= FG_THRESHOLD:
            # --- Sparse Strategy (Mid & High Curation, Raw Image Domain) ---
            try:
                _, low_c, maybe_c, mid_c, high_c = multi_stage_curation(
                    img_path, LOW_THRESHOLD, MAYBE_THRESHOLD, HIGH_THRESHOLD
                )
                process_curation_batch_sam(mid_c, mask_generator, image, img_id, image_results)
                process_curation_batch_sam(high_c, mask_generator, image, img_id, image_results)
            except Exception as e:
                print(f"Error in sparse curation for {img_info['file_name']}: {e}")
                continue
        else:
            # --- Dense Strategy (Grid Matrix) ---
            patch_h, patch_w = h // GRID_SIZE, w // GRID_SIZE
            for i in range(GRID_SIZE):
                for j in range(GRID_SIZE):
                    y1, y2 = i * patch_h, (i + 1) * patch_h if i < GRID_SIZE - 1 else h
                    x1, x2 = j * patch_w, (j + 1) * patch_w if j < GRID_SIZE - 1 else w
                    
                    patch_bgr = image[y1:y2, x1:x2]
                    patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
                    
                    raw_masks = mask_generator.generate(patch_rgb)
                    filtered_masks = filter_sam_masks(raw_masks, RELATIVE_SIZE_FACTOR)
                    if not filtered_masks:
                        continue

                    for ann in filtered_masks:
                        mask = ann['segmentation']
                        full_mask = np.zeros((h, w), dtype=np.uint8)
                        full_mask[y1:y2, x1:x2] = mask.astype(np.uint8)

                        lx, ly, lw, lh = ann['bbox']
                        global_bbox = [float(lx + x1), float(ly + y1), float(lw), float(lh)]
                        confidence_score = float(ann.get('predicted_iou', ann.get('stability_score', 1.0)))

                        image_results.append({
                            "image_id": int(img_id), 
                            "category_id": 1,
                            "segmentation": binary_mask_to_rle(full_mask),
                            "bbox": global_bbox,
                            "score": confidence_score
                        })

        # --- Apply Global NMS per Image ---
        if USE_GLOBAL_NMS and image_results:
            image_results = apply_global_nms(image_results, NMS_THRESHOLD)
        
        # --- Generate Stitched RGBA Visualization ---
        stitched_mask_rgba = np.zeros((h, w, 4), dtype=np.float32)
        for pred in image_results:
            rle = pred['segmentation'].copy()
            if isinstance(rle['counts'], str):
                rle['counts'] = rle['counts'].encode('utf-8')
            binary_mask = mask_util.decode(rle).astype(bool)
            
            # Semi-transparent random color overlay per cell
            color_mask = np.concatenate([np.random.random(3), [0.5]])
            stitched_mask_rgba[binary_mask] = color_mask

        vis_filename = os.path.splitext(img_info['file_name'])[0] + "_stitched.png"
        vis_save_path = os.path.join(VIS_OUTPUT_DIR, vis_filename)
        plt.imsave(vis_save_path, stitched_mask_rgba)

        all_results.extend(image_results)

        # Free GPU cache between images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 4. Finalize & COCO Evaluation ---
    res_file = os.path.join(OUTPUT_DIR, "sam_hybrid_test_results.json")
    with open(res_file, 'w') as f:
        json.dump(all_results, f)
    
    print(f"\nSaved {len(all_results)} total predictions to {res_file}.")
    print(f"Stitched visual maps saved to: {VIS_OUTPUT_DIR}")
    print("Running COCO Evaluation...")
    
    if all_results:
        coco_dt = coco_gt.loadRes(res_file)
        coco_eval = COCOeval(coco_gt, coco_dt, 'segm')
        coco_eval.params.maxDets = [1, 100, 1000]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    else:
        print("No predictions were generated.")

if __name__ == "__main__":
    run_full_evaluation()