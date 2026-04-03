import cv2

image = cv2.imread('Assets/Insects/2_Sphaer 2021_1_2021_06_03-11-22-54-852.PNG')
resized_img = cv2.resize(image, (400, 300))
cv2.imshow('Resized Image', resized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()