"""Direct Form I causal filtering, with persistent state between samples."""
import numpy as np

class IIRFilter:
    def __init__(self, b, a):
        self.b = np.asarray(b, dtype=float)
        self.a = np.asarray(a, dtype=float)
        if self.a.size == 0 or self.b.size == 0 or self.a[0] == 0:
            raise ValueError('Nonempty coefficients and nonzero a[0] required')
        self.x = np.zeros(len(self.b))
        self.y = np.zeros(len(self.a) - 1)

    def step(self, sample):
        self.x[1:] = self.x[:-1]
        self.x[0] = sample
        output = (self.b @ self.x - self.a[1:] @ self.y) / self.a[0]
        if self.y.size:
            self.y[1:] = self.y[:-1]
            self.y[0] = output
        return output

    def process(self, samples):
        return np.array([self.step(sample) for sample in samples])
