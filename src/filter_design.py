"""Low-pass designs with a shared order and nominal edge frequency."""
from scipy import signal


def design_filters(fs=500, edge=15, order=2):
    return {
        'Butterworth': signal.butter(order, edge, fs=fs),
        'Chebyshev I': signal.cheby1(order, 1, edge, fs=fs),
        'Chebyshev II': signal.cheby2(order, 40, edge, fs=fs),
        'Elliptic': signal.ellip(order, 1, 40, edge, fs=fs),
    }
