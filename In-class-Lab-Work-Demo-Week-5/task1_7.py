# Import numpy and put in a variable np
import numpy as np

# Create the 2D array of shape (3,3) filled with values from 1 to 9
matrix = np.arange(1, 10).reshape(3,3)

# Create 1D numpy array of length 3 with values [1,0,-1]
vector = np.array([1,0,-1])

# Print result of broadcasting multiplication
print(matrix*vector)
