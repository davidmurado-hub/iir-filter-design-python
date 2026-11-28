"""Reproducible filter analysis and synthetic signal experiment."""
import csv
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from .filter_design import design_filters
from .realtime_filter import IIRFilter

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    fs = 500
    t = np.arange(5 * fs) / fs
    clean = np.sin(2 * np.pi * 5 * t)
    noise = 0.4 * np.sin(2 * np.pi * 80 * t)
    noisy = clean + noise
    filters = design_filters(fs)
    fig, ax = plt.subplots()
    phase_fig, phase_ax = plt.subplots()
    impulse_fig, impulse_ax = plt.subplots()
    poles_fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    wave_fig, wave_ax = plt.subplots(figsize=(10, 4))
    wave_ax.plot(t, noisy, alpha=.35, label='Noisy input')
    wave_ax.plot(t, clean, '--', label='Clean reference')
    rows = []
    for (name, (b, a)), pole_ax in zip(filters.items(), axes.flat):
        f, h = signal.freqz(b, a, worN=4096, fs=fs)
        ax.plot(f, 20*np.log10(np.maximum(abs(h), 1e-12)), label=name)
        phase_ax.plot(f, np.unwrap(np.angle(h)), label=name)
        impulse = np.r_[1., np.zeros(149)]
        impulse_ax.plot(np.arange(len(impulse)), IIRFilter(b,a).process(impulse), label=name)
        z, p, _ = signal.tf2zpk(b,a)
        theta = np.linspace(0, 2*np.pi, 400)
        pole_ax.plot(np.cos(theta), np.sin(theta), '--', color='gray')
        pole_ax.scatter(z.real,z.imag,facecolors='none',edgecolors='C0',label='Zeros')
        pole_ax.scatter(p.real,p.imag,marker='x',label='Poles')
        pole_ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),title=name,aspect='equal')
        pole_ax.legend(loc='lower left',fontsize=8)
        output = IIRFilter(b,a).process(noisy)
        ref = signal.lfilter(b,a,noisy)
        np.testing.assert_allclose(output,ref,rtol=1e-9,atol=1e-10)
        wave_ax.plot(t,output,label=name)
        # Evaluate steady state, excluding the first two seconds.
        sl = slice(2*fs,None)
        clean_out = signal.lfilter(b,a,clean)[sl]
        noise_out = signal.lfilter(b,a,noise)[sl]
        snr = lambda s,n: 10*np.log10(np.mean(s*s)/np.mean(n*n))
        _, gains = signal.freqz(b,a,worN=[5,80],fs=fs)
        rows.append(dict(filter=name, snr_input_db=snr(clean[sl],noise[sl]),
                         snr_output_db=snr(clean_out,noise_out),
                         attenuation_80hz_db=-20*np.log10(abs(gains[1])),
                         phase_delay_5hz_ms=-np.angle(gains[0])/(2*np.pi*5)*1000,
                         rmse_unaligned=np.sqrt(np.mean((output[sl]-clean[sl])**2)),
                         max_pole_magnitude=max(abs(p)), max_reference_error=max(abs(output-ref))))
    ax.set(xlabel='Frequency (Hz)',ylabel='Magnitude (dB)',xlim=(0,120),ylim=(-100,5),title='Low-pass magnitude response')
    phase_ax.set(xlabel='Frequency (Hz)',ylabel='Unwrapped phase (rad)',xlim=(0,120),title='Phase response')
    impulse_ax.set(xlabel='Sample',ylabel='Amplitude',title='Impulse response')
    wave_ax.set(xlabel='Time (s)',ylabel='Amplitude',xlim=(2,2.6),title='Causal sample-by-sample filtering')
    for a in (ax,phase_ax,impulse_ax,wave_ax):
        a.grid(alpha=.25); a.legend()
    for f,n in [(fig,'frequency_response.png'),(phase_fig,'phase_response.png'),(impulse_fig,'impulse_response.png'),(poles_fig,'pole_zero.png'),(wave_fig,'signal_filtering.png')]:
        save(f,n)
    with (RESULTS/'metrics.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('All four implementations match scipy.signal.lfilter.')
    print('Results saved to', RESULTS)

if __name__ == '__main__':
    main()
