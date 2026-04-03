import cv2

img1 = cv2.imread('Assets/Insects/1_Limniu 2021_1_2021_06_02-13-08-37-958.PNG')
img2 = cv2.imread('Assets/Insects/2_Sphaer 2021_1_2021_06_03-11-22-54-852.PNG')
img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
blended = cv2.addWeighted(img1, 0.6, img2_resized, 0.4, 0)
cv2.imshow('Blended Image', blended)

cv2.waitKey(0)
cv2.destroyAllWindows()