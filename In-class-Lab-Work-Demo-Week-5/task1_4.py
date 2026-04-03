# Import numpy and put in a variable np
import numpy as np

# Create the 3D numpy array with shape (2,2,3)
arr = np.ones((2,2,3), dtype=int)

# Assign value 5 to element at position (1,0,2)
arr[1,0,2] = 5

#Print new array after value swapping at pos(1,0,2)
print(arr)