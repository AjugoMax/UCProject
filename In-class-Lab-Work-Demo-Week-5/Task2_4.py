import cv2

image = cv2.imread('Assets/Insects/1_Gammar 2021_1_2021_06_03-13-19-23-879.PNG')
gray_image = cv2.cvtColor(image,
cv2.COLOR_BGR2GRAY)
cv2.imwrite('gray_image.png', gray_image)