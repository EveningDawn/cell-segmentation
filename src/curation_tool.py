import cv2
import numpy as np
import matplotlib.pyplot as plt


def multi_stage_curation(image_path, low_threshold, maybe_threshold, high_threshold):
    
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)

    contour_image, contours = process_image(image, scaling_factor=10.0)
    cont_img, cont_low, cont_maybe, cont_mid, cont_high = contour_perimeter(image, contours, low_threshold, maybe_threshold, high_threshold)
    
    
    return cont_img, cont_low, cont_maybe, cont_mid, cont_high



def process_image(image, scaling_factor=10.0):
    """
    Process an image to detect and highlight contours.

    Parameters:
    - image: Input image (BGR format).
    - scaling_factor: Factor to enhance foreground intensity.

    Returns:
    - result_image: Image with detected contours drawn.
    - contours: List of detected contours.
    """
    # Convert to grayscale and apply Gaussian blur
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Compute histogram and find most frequent pixel intensity
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    max_freq_pixel_value = np.argmax(hist)

    # Create a background image with the most frequent pixel intensity
    background = np.full(gray.shape, max_freq_pixel_value, dtype=np.uint8)

    # Extract the foreground by subtracting the background
    foreground = cv2.absdiff(gray, background)

    thresh, binary = cv2.threshold(foreground, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_pixels = np.count_nonzero(binary == 255)
    total_pixels = binary.size
    white_pixel_percentage = (white_pixels / total_pixels) * 100

    # Scale the foreground intensity
    foreground_scaled = foreground.astype(np.float32) * scaling_factor
    foreground_scaled = np.clip(foreground_scaled, 0, 255).astype(np.uint8)

    # Detect edges using Canny edge detection
    edges = cv2.Canny(foreground_scaled, 50, 150)

    # Morphological closing to enhance edges
    kernel = np.ones((5, 5), np.uint8)
    morphed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    if white_pixel_percentage>10:
        # Find contours
        contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    else:

        # Another round of edge detection
        edges_2 = cv2.Canny(morphed, 50, 150)

        # Dilate edges for better contour detection
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_edges = cv2.dilate(edges_2, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw contours on a copy of the original image
    result_image = image.copy()
    cv2.drawContours(result_image, contours, -1, (0, 255, 0), 2)

    return result_image, contours


def contour_perimeter(image, all_contours, low_threshold, maybe_threshold, high_threshold):
    
    result_image = image.copy()

    # Calculate the perimeter of each contour
    contour_lengths = [cv2.arcLength(contour, False) for contour in all_contours]

    # Prepare three lists for filtered contours
    low_contours = []
    maybe_contours = []
    mid_contours = []
    high_contours = []

    # Classify and color contours based on their perimeter length
    for contour, perimeter in zip(all_contours, contour_lengths):
        if perimeter < low_threshold:
            color = (0, 0, 255)  # Red for low contours
            low_contours.append(contour)
        elif low_threshold <= perimeter < maybe_threshold:
            color = (0, 165, 255)  # Orange for maybe contours
            maybe_contours.append(contour)
        elif perimeter >= high_threshold:
            color = (255, 0, 0)  # Blue for high contours
            high_contours.append(contour)
        else:
            color = (0, 255, 0)  # Green for middle contours
            mid_contours.append(contour)

        # Draw the contour on the image
        cv2.drawContours(result_image, [contour], -1, color, 2)

    # Return the image and the three filtered lists of contours
    return result_image, low_contours, maybe_contours, mid_contours, high_contours
