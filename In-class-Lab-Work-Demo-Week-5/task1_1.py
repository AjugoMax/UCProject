# Import numpy and put in a variable np
import numpy as np

# Create the array, getting a range of
# numbers starting from 10 to 19 inclusive.
arr = np.arange(10,20)

# Print the array, it's shape, dimension,
# and data type in order
print(f'Array: ',arr)
print(f'Shape: ',arr.shape)
print(f'Dimension: ',arr.ndim)
print(f'Data type: ',arr.dtype)