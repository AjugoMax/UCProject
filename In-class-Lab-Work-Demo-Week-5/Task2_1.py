# Import cv2 module
import cv2

image = cv2.imread('Assets/Insects/1_Limniu 2021_1_2021_06_02-13-08-37-958.PNG')
print(f"Type of the image: {type(image)}")
print(f"Shape of the image array:{image.shape}")