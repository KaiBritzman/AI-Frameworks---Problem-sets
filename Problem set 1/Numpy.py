import numpy as np

#creates 5x5 array
arr = np.random.rand(5, 5)
print("Original array:")
print(arr)

#arr.ravel() returns a one dimensional view of the array. This is needed because arr.argmax() needs a one dimensional array to work, otherwise numpy gets confused and thinks your trying to get an entire row
#arr.argmax() returns the index of the maximum value
arr.ravel()[arr.argmax()] = 0
print("Modified array:")
print(arr)