# Import numpy and put in a variable np
import numpy as np

# Create the array of 3x3 dimension filled with zeros
arr = np.zeros((3,3), dtype=int)

# Replace the center element (row=1,column=1) with 7
arr[1,1] = 7

# Print new 3x3 array
print(arr)
