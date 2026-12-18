import cv2
import numpy as np

# Create a sample image
image = np.zeros((500, 500, 3), dtype=np.uint8)

# Draw a rectangle
cv2.rectangle(image, (100, 100), (400, 400), (255, 255, 255), 3)

# Display image
cv2.imshow("OpenCV Test", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("OpenCV test successful!")