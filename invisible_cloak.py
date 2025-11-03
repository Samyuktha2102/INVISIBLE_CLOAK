import cv2
import numpy as np
import time
 
# ------------- SETTINGS -------------
WEBCAM_INDEX = 0          # Change to 1 if you use an external webcam
COLOR = "red"             # "red", or set custom HSV ranges below
SMOOTH_KERNEL = (7, 7)    # GaussianBlur kernel for noise reduction
MORPH_KERNEL = np.ones((5, 5), np.uint8)  # For morphological ops
CAPTURE_SECONDS = 2.5     # Seconds to capture a clean background
# ------------------------------------
 
def get_red_hsv_ranges():
    # Red wraps around HSV hue=0, so we use two ranges.
    # Tune if your lighting is tricky.
    lower1 = np.array([0, 120, 50])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 120, 50])
    upper2 = np.array([180, 255, 255])
    return (lower1, upper1, lower2, upper2)
 
def get_color_mask(hsv, color="red"):
    if color == "red":
        l1,u1,l2,u2 = get_red_hsv_ranges()
        mask1 = cv2.inRange(hsv, l1, u1)
        mask2 = cv2.inRange(hsv, l2, u2)
        mask = mask1 | mask2
    else:
        # Example for a single-range color (e.g., blue/green). Adjust as needed.
        # For blue (typical): lower = [100, 150, 50], upper = [140, 255, 255]
        # For green: lower = [40, 40, 40], upper = [80, 255, 255]
        lower = np.array([100, 150, 50])
        upper = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
    return mask
 
def main():
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("Error: Could not access webcam. Try changing WEBCAM_INDEX.")
        return
 
    # Warm-up camera
    for _ in range(10):
        _ = cap.read()
 
    print("Capturing background... Move out of frame.")
    bg_frames = []
    start = time.time()
    while time.time() - start < CAPTURE_SECONDS:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        frame = cv2.GaussianBlur(frame, SMOOTH_KERNEL, 0)
        bg_frames.append(frame)
 
    if not bg_frames:
        print("Error: Could not capture background.")
        cap.release()
        return
 
    background = np.median(np.array(bg_frames), axis=0).astype(np.uint8)
    print("Background captured. Step into frame with your cloak!")
 
    while True:
        ret, frame = cap.read()
        if not ret:
            break
 
        # Mirror for a natural webcam feel
        frame = cv2.flip(frame, 1)
 
        # Smooth to reduce noise
        smooth = cv2.GaussianBlur(frame, SMOOTH_KERNEL, 0)
 
        # Convert to HSV and make mask for target color
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
        mask = get_color_mask(hsv, COLOR)
 
        # Clean the mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=2)
        mask = cv2.dilate(mask, MORPH_KERNEL, iterations=1)
 
        # Inverse mask for non-cloak area
        mask_inv = cv2.bitwise_not(mask)
 
        # Segment out the cloak area from the background
        cloak_area = cv2.bitwise_and(background, background, mask=mask)
 
        # Segment out the non-cloak area from the current frame
        non_cloak_area = cv2.bitwise_and(frame, frame, mask=mask_inv)
 
        # Combine both to create the invisibility effect
        final = cv2.addWeighted(cloak_area, 1, non_cloak_area, 1, 0)
 
        cv2.putText(final, "Press 'q' to quit | 'b' to recapture background",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
 
        cv2.imshow("Invisibility Cloak", final)
 
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            # Re-capture background if lighting changed
            print("Recapturing background... Move out of frame.")
            bg_frames = []
            start = time.time()
            while time.time() - start < CAPTURE_SECONDS:
                ret2, fr = cap.read()
                if not ret2:
                    continue
                fr = cv2.flip(fr, 1)
                fr = cv2.GaussianBlur(fr, SMOOTH_KERNEL, 0)
                bg_frames.append(fr)
            if bg_frames:
                background = np.median(np.array(bg_frames), axis=0).astype(np.uint8)
                print("Background updated.")
 
    cap.release()
    cv2.destroyAllWindows()
 
if __name__ == "__main__":
    main()
 



