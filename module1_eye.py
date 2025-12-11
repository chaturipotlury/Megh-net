import cv2
import numpy as np

def process_satellite_image(image_path):
    # 1. Load the Image
    image = cv2.imread(image_path)
    
    if image is None:
        print("Error: Could not load image. Check the path.")
        return None, 0

    # 2. Convert to Grayscale
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Apply Thresholding Logic
   
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # 4. Find the Cloud Clusters (Contours)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("No storm clusters detected.")
        return image, 0

    # 5. Identify the Largest Cluster
    # We must focus on the "largest White Cluster".
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)

    # 6. Draw the Bounding Box
    # We calculate the x, y, width, and height of the box.
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Draw a green rectangle on the original image.
    # (0, 255, 0) is Green color, 2 is thickness.
    output_image = image.copy()
    cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Optional: Draw the Centroid (Center of the storm) for Module 2 later
    cx = x + w // 2
    cy = y + h // 2
    cv2.circle(output_image, (cx, cy), 5, (0, 0, 255), -1)

    print(f"Cluster Detected! Area: {area} px, Centroid: ({cx}, {cy})")
    
    return output_image, area

# --- Main Execution ---

if __name__ == "__main__":
   
    dummy_img = np.zeros((500, 500, 3), dtype=np.uint8)
    cv2.circle(dummy_img, (250, 250), 50, (255, 255, 255), -1) 
    cv2.imwrite('cyclone_test.jpg', dummy_img)
    
    # Run the function
    result_img, cluster_area = process_satellite_image('cyclone_test.jpg')
    
    # Show the result
    cv2.imshow("Module 1: Cloud Segmentation", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()