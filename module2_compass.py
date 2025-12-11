import numpy as np
import matplotlib.pyplot as plt

def predict_next_position(centroids):
   
    
    # 1. Extract Coordinates
    # We have history for 0 min, 30 min, and 60 min.
    c_t0 = np.array(centroids[0])  # Time 0
    c_t60 = np.array(centroids[2]) # Time 60 (1 hour later)

    # 2. Calculate Displacement Vector (Change in 1 Hour)
    # Formula: Final Position - Initial Position
    displacement = c_t60 - c_t0
    dx_total = displacement[0]
    dy_total = displacement[1]
    
    # Speed magnitude (distance over time). Time = 1 hour.
    # Speed is pixels per hour in this context.
    speed_px_h = np.linalg.norm(displacement)

    # 3. Linear Extrapolation for T90
    # We need to predict the position 30 minutes from now (T60 -> T90).
    # Since 30 mins is 0.5 hours, we multiply the 1-hour velocity by 0.5.
    
    prediction_step = displacement * 0.5
    
    # New Position = Current Position (T60) + Prediction Step
    c_t90 = c_t60 + prediction_step
    
    # Round to nearest integer for pixel coordinates
    predicted_x = int(c_t90[0])
    predicted_y = int(c_t90[1])

    return (predicted_x, predicted_y), speed_px_h

# --- Main Execution (Test) ---
if __name__ == "__main__":
    # Simulation: Imagine the storm moving diagonal-right.
    # T0 (0 min): x=100, y=100
    # T30 (30 min): x=110, y=110
    # T60 (60 min): x=120, y=120
    past_centroids = [(100, 100), (110, 110), (120, 120)]
    
    print(f"Tracking Storm at: {past_centroids}")

    # Run Prediction
    prediction, speed = predict_next_position(past_centroids)
    
    print(f"--- RESULTS ---")
    print(f"Speed: {speed:.2f} px/hour")
    print(f"Predicted Position (T90): {prediction}")
    
    # Visualization (Optional: Plotting the path)
    x_val = [c[0] for c in past_centroids]
    y_val = [c[1] for c in past_centroids]
    
    # Plot Past Path (Blue)
    plt.plot(x_val, y_val, 'bo-', label='Past Path (T0-T60)')
    
    # Plot Predicted Point (Red)
    plt.plot([x_val[-1], prediction[0]], [y_val[-1], prediction[1]], 'r--', label='Projected Path')
    plt.scatter(prediction[0], prediction[1], c='red', marker='x', s=100, label='Prediction (T90)')
    
    plt.legend()
    plt.grid(True)
    plt.title("Module 2: Storm Trajectory Prediction")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.show()