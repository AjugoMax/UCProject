# Import numpy as np
import numpy as np

# Create the array for the growth factors & rainfall
growth_factors = np.array([0.7, 0.2, 0.5])
rainfall = np.array([[40, 50, 60],
[20, 35, 25],
[30, 40, 55]])

# Calculate the height increase factor
height_increase = growth_factors[:, np.newaxis] * rainfall

# Print calculation results
print(height_increase)