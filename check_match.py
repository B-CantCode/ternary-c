"""Do the C scores and the Python integer-mirror scores agree bit for bit?
   mnist_run weights/ data/mnist/t10k-images-idx3-ubyte data/mnist/t10k-labels-idx1-ubyte weights/c_scores_test.bin
   python check_match.py weights
"""
import sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "weights"
c = np.fromfile(f"{d}/c_scores_test.bin", dtype="<i4").reshape(-1, 10)
p = np.fromfile(f"{d}/py_scores_test.bin", dtype="<i4").reshape(-1, 10)
same = np.array_equal(c, p)
print(f"{c.shape[0]} images x {c.shape[1]} scores compared")
print("C == Python integer mirror, bit for bit:", same)
if not same:
    bad = np.argwhere(c != p)
    print("first mismatches (image, class, C, python):")
    for i, k in bad[:5]:
        print(i, k, c[i, k], p[i, k])
sys.exit(0 if same else 1)
