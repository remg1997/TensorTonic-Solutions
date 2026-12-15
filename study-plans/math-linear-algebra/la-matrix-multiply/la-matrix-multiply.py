import numpy as np

def matrix_multiply(A: list, B: list) -> np.ndarray:
    """
    Returns the matrix product as a float64 array.
    """
    A = np.asarray(A)
    B=np.asarray(B)
    inner_A = len(A)
    inner_B = len(B[0])

    out = np.zeros([inner_A, inner_B])
    
    for i in range(inner_A):
      for j in range(inner_B):
        out[i,j] = (sum(A[i]*B[:,j]))
    return out