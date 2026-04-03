# Import numpy and put in a variable np
import numpy as np

# Create the array, getting a range of
# numbers starting from 0 to 15 inclusive.
arr = np.arange(0,16, step=3)

# Get the square root of each index and print it out in array format
sqrt_arr = np.sqrt(arr)

print(sqrt_arr)