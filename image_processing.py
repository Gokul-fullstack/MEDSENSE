import cv2
import numpy as np


def extract_features(image_path):
    """Extract basic image features from a medical image."""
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
