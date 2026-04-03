# Import numpy and put in a variable np
import numpy as np

# Create a 3D numpy array of temperature
# below (shape: (2,2,3))

temps = np.array([
[[10, 15, 20], [25, 30, 35]],
[[11, 16, 21], [26, 31, 36]]
])

# Print the array, it's shape, dimension,
# and data type in order
print(temps[:,1,:])

