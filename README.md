# IIR Filter Design with Python

Digital low-pass filter design and causal sample-by-sample signal processing using NumPy and SciPy.

The project implements the recursive difference equation in Direct Form I and validates its output against `scipy.signal.lfilter`. It compares Butterworth, Chebyshev I, Chebyshev II and elliptic filters through frequency response, phase, impulse response, pole-zero analysis and a controlled signal experiment.

## Setup and execution

```bash
python -m pip install -r requirements.txt
python -m src.filter_analysis
python -m pytest -q
```

## Experiment

A 5 Hz sinusoid is combined with an 80 Hz sinusoidal interference of amplitude 0.4. The sampling frequency is 500 Hz; all filters have order 2 and a nominal edge of 15 Hz. Chebyshev I and elliptic use 1 dB passband ripple; Chebyshev II and elliptic use 40 dB stopband attenuation.

The nominal edge has different meanings across filter families (notably the Chebyshev II stopband edge). This comparison illustrates design trade-offs rather than matching identical passband and stopband specifications.

![Frequency response](results/frequency_response.png)

![Filtered signal](results/signal_filtering.png)

Additional outputs: [phase response](results/phase_response.png), [impulse response](results/impulse_response.png), [pole-zero diagrams](results/pole_zero.png), [numerical metrics](results/metrics.csv).

Metrics use the final three seconds of the five-second simulation to reduce startup transients. Output SNR separates the filtered clean and interference components by linearity. RMSE is intentionally unaligned and includes phase and amplitude distortion. Phase delay is measured at 5 Hz only. Sample-by-sample processing simulates streaming; it does not guarantee hardware real-time deadlines.

## Repository structure

- `src/filter_design.py`: filter coefficients
- `src/realtime_filter.py`: stateful Direct Form I implementation
- `src/filter_analysis.py`: experiment, reference validation and plots
- `tests/`: automated numerical and stability tests
- `results/`: generated figures and metrics
- `docs/`: original technical report (without university logo)

## Technical report

[Infinite Impulse Response (IIR) Filter Design with Python](docs/IIR_Filter_Design.pdf). The report is retained unchanged from the logo-free version; the repository extends its experiments and does not claim to reproduce every original figure exactly.

## Author

David Murado Gómez
