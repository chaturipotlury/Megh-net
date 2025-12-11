import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Project Megh-Net", layout="wide")
st.title("🌪️ Project Megh-Net: Cyclone Tracking Dashboard")
st.markdown("Automatic Identification, Tracking, and Prediction of Storm Clusters")

# --- MODULE 1: THE EYE (Image Processing) ---
def process_image(image_file):
    # Convert uploaded file to OpenCV format
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    
    # Convert to Grayscale & Threshold
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    # Find Contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return image, 0, None, None

    # Get Largest Cluster
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    x, y, w, h = cv2.boundingRect(largest_contour)
    centroid = (x + w//2, y + h//2)

    # Draw Bounding Box (Green)
    output_image = image.copy()
    cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.circle(output_image, centroid, 5, (0, 0, 255), -1)

    return output_image, area, centroid, largest_contour

# --- MODULE 2 & 3: PREDICTION & DECISION ---
def analyze_storm(current_centroid, current_area, current_contour):
    # SIMULATION DATA:
    # In a real app, you would load 3 actual images. 
    # For this demo, we simulate T0 and T30 based on the current T60 to show the math working.
    
    # Simulate that the storm was at different positions 1 hour ago
    t0_centroid = (current_centroid[0] - 20, current_centroid[1] - 20)
    t30_centroid = (current_centroid[0] - 10, current_centroid[1] - 10)
    t60_centroid = current_centroid
    
    # Simulate that the storm was smaller 1 hour ago (Growing)
    t0_area = current_area * 0.8
    t30_area = current_area * 0.9
    
    # --- CALCULATIONS ---
    # 1. Speed & Prediction
    displacement = np.array(t60_centroid) - np.array(t0_centroid)
    speed = np.linalg.norm(displacement) # px/hour
    
    # Predict T90 (Next 30 mins)
    prediction_step = displacement * 0.5
    t90_prediction = np.array(t60_centroid) + prediction_step
    
    # 2. Severity Classification
    # Calculate Circularity
    perimeter = cv2.arcLength(current_contour, True)
    circularity = (4 * np.pi * current_area) / (perimeter ** 2) if perimeter > 0 else 0
    
    # Logic: Growing Area AND Circular Shape
    is_growing = current_area > t0_area
    is_circular = circularity > 0.6
    
    if is_growing and is_circular:
        status = "WARNING"
        color = "red"
    elif not is_growing and not is_circular:
        status = "SAFE"
        color = "green"
    else:
        status = "MONITORING"
        color = "orange"
        
    return speed, t90_prediction, status, color, [t0_centroid, t30_centroid, t60_centroid]

# --- MAIN DASHBOARD LAYOUT ---
st.sidebar.header("Upload Satellite Feed")
uploaded_file = st.sidebar.file_uploader("Upload Image (T60)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Process the image
    processed_img, area, centroid, contour = process_image(uploaded_file)
    
    if centroid:
        # Run Analysis
        speed, predicted_pos, status, color, path_history = analyze_storm(centroid, area, contour)
        
        # --- COLUMNS LAYOUT ---
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("1. Live Visuals (The Eye)")
            # Convert BGR to RGB for Streamlit display
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption="Processed Satellite Feed", use_column_width=True)
            
            st.metric(label="Current Cloud Area", value=f"{int(area)} px")
            st.metric(label="Estimated Speed", value=f"{speed:.2f} px/hr")

        with col2:
            st.subheader("2. Trajectory Map (The Compass)")
            
            # Plotting the Graph
            fig, ax = plt.subplots()
            
            # Extract X and Y for past path
            x_vals = [p[0] for p in path_history]
            y_vals = [p[1] for p in path_history]
            
            # Plot Past
            ax.plot(x_vals, y_vals, 'bo-', label="Past Path (T0-T60)")
            
            # Plot Future
            ax.plot([x_vals[-1], predicted_pos[0]], [y_vals[-1], predicted_pos[1]], 'r--', label="Predicted (T90)")
            ax.scatter(predicted_pos[0], predicted_pos[1], color='red', marker='x', s=100)
            
            # Graph settings (Invert Y because image coordinates start from top-left)
            ax.invert_yaxis()
            ax.legend()
            ax.set_title("Storm Path Prediction")
            st.pyplot(fig)
            
            st.subheader("3. Severity Status (The Decision)")
            st.markdown(f"<h1 style='text-align: center; color: {color}; border: 2px solid {color};'>{status}</h1>", unsafe_allow_html=True)
            if status == "WARNING":
                st.write("Reason: Storm is Growing and Organizing (Circular).")
            else:
                st.write("Reason: System is stable or dissipating.")

    else:
        st.error("No storm cluster detected. Try an image with brighter white spots.")

else:
    st.info("Please upload a satellite image to begin analysis.")