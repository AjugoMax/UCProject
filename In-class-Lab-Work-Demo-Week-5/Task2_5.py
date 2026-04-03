import cv2
image = cv2.imread('Assets/Insects/1_Limniu 2021_1_2021_06_02-13-08-37-958.PNG')
image_copy = image.copy()
cv2.circle(image_copy, (100, 100), 50, (0, 0,
255), 3) # BGR: Red
cv2.imshow('Image with Circle', image_copy)
cv2.waitKey(0)
cv2.destroyAllWindows()