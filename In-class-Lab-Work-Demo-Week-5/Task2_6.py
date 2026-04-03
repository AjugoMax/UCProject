import cv2

image = cv2.imread('Assets/Insects/2_Sphaer 2021_1_2021_06_03-11-22-54-852.PNG')
print(f"Original pixel value at (50, 50): {image[50, 50]}")
image[50, 50] = [255, 255, 255]
cv2.imwrite('modified.png', image)