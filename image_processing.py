import cv2
import numpy as np


def extract_features(image_path):
    """Extract basic image features from a medical image (breast cancer)."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Unable to read the image. Please upload a valid image file.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours detected in the image.")

    image_height, image_width = gray.shape[:2]
    image_area = float(image_width * image_height)

    contour_candidates = [
        cnt for cnt in contours
        if 0.0005 * image_area < cv2.contourArea(cnt) < 0.4 * image_area
    ]
    if contour_candidates:
        selected_contour = max(contour_candidates, key=cv2.contourArea)
    else:
        selected_contour = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(selected_contour))
    perimeter = float(cv2.arcLength(selected_contour, True))

    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [selected_contour], -1, 255, thickness=-1)
    masked_pixels = gray[mask == 255]
    if masked_pixels.size == 0:
        raise ValueError("Unable to compute texture from the image.")

    mean_intensity = float(np.mean(masked_pixels))
    texture = float(np.std(masked_pixels))

    moments = cv2.moments(selected_contour)
    if moments["m00"] != 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        distances = np.linalg.norm(selected_contour.reshape(-1, 2) - np.array([cx, cy]), axis=1)
        radius_pixels = float(np.mean(distances))
    else:
        radius_pixels = float(np.sqrt(area / np.pi))

    image_diagonal = np.sqrt(image_width**2 + image_height**2)

    avg_dataset_radius = 14.13
    avg_dataset_texture = 19.29
    avg_dataset_perimeter = 91.97
    avg_dataset_area = 654.89

    noise_radius = 2.0
    noise_texture = 4.0
    noise_perimeter = 24.0
    noise_area = 351.0

    radius = avg_dataset_radius + ((radius_pixels / (image_diagonal * 0.5)) - 0.5) * noise_radius * 4.0
    texture = avg_dataset_texture + ((texture / 255.0) - 0.5) * noise_texture * 4.0
    perimeter = avg_dataset_perimeter + ((perimeter / (2 * (image_width + image_height))) - 0.5) * noise_perimeter * 4.0
    area = avg_dataset_area + ((area / image_area) - 0.5) * noise_area * 4.0

    radius = max(7, min(28, radius))
    texture = max(10, min(40, texture))
    perimeter = max(44, min(189, perimeter))
    area = max(144, min(2501, area))

    return {
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "mean_intensity": round(mean_intensity, 2),
        "texture": round(texture, 2),
        "radius": round(radius, 2),
    }


def extract_skin_features(image_path):
    """Extract skin lesion features based on ABCD dermatoscopy rule."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Unable to read the image. Please upload a valid image file.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours detected in the image.")

    image_height, image_width = gray.shape[:2]
    image_area = float(image_width * image_height)

    selected_contour = max(contours, key=cv2.contourArea)
    cnt_area = float(cv2.contourArea(selected_contour))
    cnt_perimeter = float(cv2.arcLength(selected_contour, True))

    # Asymmetry: compare bounding rect aspect vs contour area to bounding area ratio
    x, y, w, h = cv2.boundingRect(selected_contour)
    bounding_area = w * h
    fill_ratio = cnt_area / bounding_area if bounding_area > 0 else 0
    aspect_ratio = min(w, h) / max(w, h) if max(w, h) > 0 else 1
    asymmetry = 1.0 - (fill_ratio * 0.5 + aspect_ratio * 0.5)
    asymmetry = max(0, min(1, asymmetry))

    # Border irregularity: circularity measure
    if cnt_perimeter > 0:
        circularity = 4 * np.pi * cnt_area / (cnt_perimeter ** 2)
    else:
        circularity = 1.0
    border_irregularity = max(0, min(1, 1.0 - circularity))

    # Color variance: analyze color channels within the lesion mask
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [selected_contour], -1, 255, thickness=-1)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masked_hsv = hsv_image[mask == 255]
    if masked_hsv.size > 0:
        hue_std = float(np.std(masked_hsv[:, 0])) / 90.0
        sat_std = float(np.std(masked_hsv[:, 1])) / 128.0
        color_variance = min(1.0, (hue_std + sat_std) / 2)
    else:
        color_variance = 0.5

    # Diameter: approximate in mm (assume typical dermatoscope image)
    equivalent_diameter_px = np.sqrt(4 * cnt_area / np.pi)
    image_diagonal = np.sqrt(image_width ** 2 + image_height ** 2)
    diameter = (equivalent_diameter_px / image_diagonal) * 25.0  # rough mm scale
    diameter = max(1, min(25, diameter))

    # Texture: intensity variance within lesion
    masked_gray = gray[mask == 255]
    if masked_gray.size > 0:
        texture_score = float(np.std(masked_gray)) / 128.0
        texture_score = min(1.0, texture_score)
    else:
        texture_score = 0.5

    return {
        "asymmetry": round(asymmetry, 3),
        "border_irregularity": round(border_irregularity, 3),
        "color_variance": round(color_variance, 3),
        "diameter": round(diameter, 2),
        "texture_score": round(texture_score, 3),
    }
