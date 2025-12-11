import cv2
import numpy as np

def calculate_circularity(contour):
    """
    Calculates how circular a shape is.
    Formula: (4 * Pi * Area) / (Perimeter^2)
    Result: 1.0 is a perfect circle. Lower values are irregular shapes.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        return 0
    
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    return circularity

def classify_storm(areas_history, current_contour):
    """
    Input:
      - areas_history: List of cloud areas from previous frames [Area_T0, Area_T30, Area_T60]
      - current_contour: The contour of the storm in the latest frame
    Output:
      - Status: "WARNING" or "SAFE"
    """
    
    # 1. Analyze Area Trend (Is it growing?)
    # Compare latest area (T60) with initial area (T0)
    current_area = areas_history[-1]
    initial_area = areas_history[0]
    
    is_growing = current_area > initial_area

    # 2. Analyze Shape (Is it circular?)
    # We define a threshold: if circularity > 0.6, it's "Circular" enough.
    circularity = calculate_circularity(current_contour)
    is_circular = circularity > 0.6

    print(f"DEBUG: Growth={is_growing} (Start:{initial_area} -> Now:{current_area})")
    print(f"DEBUG: Circularity={circularity:.2f} (Threshold > 0.6)")

    # 3. Decision Logic 
    # DEVELOPING STORM: Area Increasing AND Shape Circular
    if is_growing and is_circular:
        return "WARNING: Developing Storm"
    
    # DISSIPATING SYSTEM: Area Decreasing AND Shape Irregular
    elif (not is_growing) and (not is_circular):
        return "SAFE: Dissipating System"
    
    # Ambiguous cases (e.g., Growing but irregular) - Default to Caution
    else:
        return "CAUTION: Monitoring"

# --- Main Execution (Test) ---
if __name__ == "__main__":
    # 1. Create a Dummy Storm Shape (A Circle)
    # This represents a dangerous storm
    image = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(image, (150, 150), 50, 255, -1) # White circle
    
    # Find contours for this shape
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    storm_contour = contours[0]
    
    # 2. Simulate History
    # Case A: Storm grew from 5000px to 7800px (Growing)
    history_growing = [5000, 6000, 7850] 
    
    print("--- TEST CASE A: Circular & Growing ---")
    status = classify_storm(history_growing, storm_contour)
    print(f"RESULT: {status}\n")

    # Case B: Storm shrank from 9000px to 7800px (Shrinking)
    # Even though it's circular, it's shrinking, so it's not a standard "Warning" yet, likely Caution.
    history_shrinking = [9000, 8500, 7850]
    
    print("--- TEST CASE B: Circular & Shrinking ---")
    status = classify_storm(history_shrinking, storm_contour)
    print(f"RESULT: {status}")