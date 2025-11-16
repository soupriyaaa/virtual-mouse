import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize MediaPipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Screen dimensions
screen_width, screen_height = pyautogui.size()

# Camera dimensions
cam_width, cam_height = 640, 480

# Smoothing variables
smoothing = 7
prev_x, prev_y = 0, 0

# Click detection variables
click_threshold = 30  # Distance threshold for click detection
click_cooldown = 0
cooldown_frames = 10

# Scroll detection variables
scroll_mode = False
prev_scroll_y = 0
scroll_sensitivity = 2

def get_finger_distance(landmark1, landmark2):
    """Calculate distance between two landmarks"""
    return np.sqrt((landmark1.x - landmark2.x)**2 + (landmark1.y - landmark2.y)**2)

def count_fingers(landmarks):
    """Count number of extended fingers"""
    finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
    finger_pips = [6, 10, 14, 18]
    
    count = 0
    # Check each finger (except thumb)
    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            count += 1
    
    # Check thumb separately
    if landmarks[4].x < landmarks[3].x:  # For right hand
        count += 1
    
    return count

def main():
    global prev_x, prev_y, click_cooldown, scroll_mode, prev_scroll_y
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(3, cam_width)
    cap.set(4, cam_height)
    
    with mp_hands.Hands(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        max_num_hands=1
    ) as hands:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to read from camera")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            results = hands.process(rgb_frame)
            
            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks on frame
                    mp_drawing.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Get landmarks
                    landmarks = hand_landmarks.landmark
                    
                    # Count extended fingers
                    finger_count = count_fingers(landmarks)
                    
                    # Check for scroll mode (2 fingers up = scroll mode)
                    if finger_count == 2:
                        scroll_mode = True
                        middle_finger_tip = landmarks[12]
                        
                        # Get Y position
                        scroll_y = middle_finger_tip.y * cam_height
                        
                        # Calculate scroll amount
                        if prev_scroll_y != 0:
                            scroll_delta = (prev_scroll_y - scroll_y) * scroll_sensitivity
                            if abs(scroll_delta) > 5:  # Threshold to avoid jitter
                                pyautogui.scroll(int(scroll_delta))
                        
                        prev_scroll_y = scroll_y
                        
                        # Visual feedback for scroll mode
                        cv2.putText(frame, "SCROLL MODE", (10, 180),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        cv2.circle(frame, (50, 50), 30, (0, 255, 255), -1)
                        
                    else:
                        scroll_mode = False
                        prev_scroll_y = 0
                    
                    # Index finger tip (landmark 8)
                    index_finger_tip = landmarks[8]
                    
                    # Convert coordinates to screen space
                    x = int(index_finger_tip.x * screen_width)
                    y = int(index_finger_tip.y * screen_height)
                    
                    # Only move mouse if not in scroll mode
                    if not scroll_mode:
                        # Smooth mouse movement
                        curr_x = prev_x + (x - prev_x) / smoothing
                        curr_y = prev_y + (y - prev_y) / smoothing
                        
                        # Move mouse
                        pyautogui.moveTo(curr_x, curr_y)
                        
                        # Update previous position
                        prev_x, prev_y = curr_x, curr_y
                    
                    # Click detection: thumb tip and index finger tip distance
                    # Only detect clicks when not in scroll mode
                    if not scroll_mode:
                        thumb_tip = landmarks[4]
                        index_tip = landmarks[8]
                        
                        # Calculate distance between thumb and index finger
                        distance = get_finger_distance(thumb_tip, index_tip) * cam_width
                        
                        # Draw visual feedback for click gesture
                        if distance < click_threshold:
                            cv2.circle(frame, (50, 50), 30, (0, 255, 0), -1)
                            cv2.putText(frame, "CLICK", (10, 100), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            
                            # Perform click with cooldown
                            if click_cooldown == 0:
                                pyautogui.click()
                                click_cooldown = cooldown_frames
                        else:
                            cv2.circle(frame, (50, 50), 30, (0, 0, 255), -1)
                        
                        # Display distance value
                        cv2.putText(frame, f"Distance: {int(distance)}", (10, 150),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Decrease cooldown
            if click_cooldown > 0:
                click_cooldown -= 1
            
            # Display instructions
            cv2.putText(frame, "Move: Index Finger", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Click: Pinch Thumb & Index", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, cam_height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('Virtual Mouse', frame)
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Starting Virtual Mouse...")
    print("Controls:")
    print("- Move your index finger to control the mouse")
    print("- Pinch thumb and index finger together to click")
    print("- Press 'q' to quit")
    print("\nMake sure you have good lighting and your hand is visible to the camera.")
    main()