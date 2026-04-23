import cv2
import numpy as np

# =========================
# STEP 1: Load Image
# =========================
img = cv2.imread("images/car.jpg")
orig = img.copy()

# =========================
# STEP 2: Preprocessing
# =========================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.bilateralFilter(gray, 11, 17, 17)

# =========================
# STEP 3: Edge Detection
# =========================
edges = cv2.Canny(gray, 30, 200)
cv2.imshow("Edges", edges)

# =========================
# STEP 4: Find Contours
# =========================
contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

plate = None

for cnt in contours:
    approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
    if len(approx) == 4:
        plate = approx
        break

# =========================
# STEP 5: Draw Plate
# =========================
if plate is not None:
    cv2.drawContours(img, [plate], -1, (0, 255, 0), 3)

cv2.imshow("Detected Plate", img)

# =========================
# STEP 6: Extract Plate ROI
# =========================
mask = np.zeros(gray.shape, np.uint8)
cv2.drawContours(mask, [plate], 0, 255, -1)

new_image = cv2.bitwise_and(orig, orig, mask=mask)

(x, y) = np.where(mask == 255)
(x1, y1) = (np.min(x), np.min(y))
(x2, y2) = (np.max(x), np.max(y))

cropped = gray[x1:x2+1, y1:y2+1]

cv2.imshow("Cropped Plate", cropped)

# =========================
# STEP 7: Harris Corner Detection
# =========================
gray_plate = np.float32(cropped)

dst = cv2.cornerHarris(gray_plate, 2, 3, 0.04)
dst = cv2.dilate(dst, None)

cropped_color = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
cropped_color[dst > 0.01 * dst.max()] = [0, 0, 255]

cv2.imshow("Corners", cropped_color)

# =========================
# END
# =========================
cv2.waitKey(0)
cv2.destroyAllWindows()