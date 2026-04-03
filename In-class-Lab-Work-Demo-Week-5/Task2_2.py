import cv2

image = cv2.imread('Assets/Insects/1_Limniu 2021_1_2021_06_02-13-08-37-981.PNG')
b, g, r = cv2.split(image)
cv2.imshow('Blue Channel', b)
cv2.imshow('Green Channel', g)
cv2.imshow('Red Channel', r)
cv2.waitKey(0)
cv2.destroyAllWindows()