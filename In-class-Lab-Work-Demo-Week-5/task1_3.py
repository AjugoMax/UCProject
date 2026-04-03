# Import numpy and put in a variable np
import numpy as np

# Create the 2D numpy array.
arr = np.array([[10,20,30],[40,50,60],[70,80,90]])

# Extract & print the 2nd row, 3rd column, & submatrix
# consisting of the first 2 rows & columns.
print("Second row: ",arr[1])
print("Third column: ",arr[:,2])
print("Submatrix (first 2 rows & columns): ",arr[:2, :2])