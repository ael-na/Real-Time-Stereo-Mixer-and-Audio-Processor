import io
import base64
import numpy as np
from scipy.signal import iirfilter, lfilter, lfilter_zi, freqz
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server-side rendering
import matplotlib.pyplot as plt


class EqualizerEngine:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        nyquist = 0.5 * sample_rate
        
        low_cutoff = 250.0 / nyquist
        mid_low = 250.0 / nyquist
        mid_high = 4000.0 / nyquist
        high_cutoff = 4000.0 / nyquist

        # Design 2nd-order Butterworth filters
        self.b_low, self.a_low = iirfilter(2, low_cutoff, btype='lowpass', ftype='butter')
        self.b_mid, self.a_mid = iirfilter(2, [mid_low, mid_high], btype='bandpass', ftype='butter')
        self.b_high, self.a_high = iirfilter(2, high_cutoff, btype='highpass', ftype='butter')

        # State memory to prevent popping noise between live audio chunks
        self.zi_low = lfilter_zi(self.b_low, self.a_low)
        self.zi_mid = lfilter_zi(self.b_mid, self.a_mid)
        self.zi_high = lfilter_zi(self.b_high, self.a_high)

    @staticmethod
    def db_to_scale(db):
        return 10.0 ** (db / 20.0)

    def process_chunk(self, chunk, bass_db, mid_db, treble_db):
        g_low = self.db_to_scale(bass_db)
        g_mid = self.db_to_scale(mid_db)
        g_high = self.db_to_scale(treble_db)

        low_band, self.zi_low = lfilter(self.b_low, self.a_low, chunk, zi=self.zi_low)
        mid_band, self.zi_mid = lfilter(self.b_mid, self.a_mid, chunk, zi=self.zi_mid)
        high_band, self.zi_high = lfilter(self.b_high, self.a_high, chunk, zi=self.zi_high)

        out = (low_band * g_low) + (mid_band * g_mid) + (high_band * g_high)
        return np.clip(out, -1.0, 1.0)

    def generate_response_plot(self, bass_db=0.0, mid_db=0.0, treble_db=0.0):
        """Generates Bode response plot reflecting active slider gains."""
        g_low = self.db_to_scale(bass_db)
        g_mid = self.db_to_scale(mid_db)
        g_high = self.db_to_scale(treble_db)

        w_low, h_low = freqz(self.b_low, self.a_low, worN=4096, fs=self.sample_rate)
        w_mid, h_mid = freqz(self.b_mid, self.a_mid, worN=4096, fs=self.sample_rate)
        w_high, h_high = freqz(self.b_high, self.a_high, worN=4096, fs=self.sample_rate)

        # Scale magnitudes by current slider gains
        mag_low = 20 * np.log10(np.maximum(np.abs(h_low * g_low), 1e-5))
        mag_mid = 20 * np.log10(np.maximum(np.abs(h_mid * g_mid), 1e-5))
        mag_high = 20 * np.log10(np.maximum(np.abs(h_high * g_high), 1e-5))

        # Composite total response curve
        composite = (h_low * g_low) + (h_mid * g_mid) + (h_high * g_high)
        mag_composite = 20 * np.log10(np.maximum(np.abs(composite), 1e-5))

        plt.figure(figsize=(8, 4), facecolor='#1e1e1e')
        ax = plt.gca()
        ax.set_facecolor('#121212')

        plt.semilogx(w_low, mag_low, label=f'Bass ({bass_db} dB)', color='#00e676', linestyle='--')
        plt.semilogx(w_mid, mag_mid, label=f'Mid ({mid_db} dB)', color='#29b6f6', linestyle='--')
        plt.semilogx(w_high, mag_high, label=f'Treble ({treble_db} dB)', color='#ff5252', linestyle='--')
        plt.semilogx(w_low, mag_composite, label='Overall EQ Curve', color='#ffffff', linewidth=2)

        plt.title('Real-Time Frequency Response', color='white', fontsize=12, fontweight='bold')
        plt.xlabel('Frequency (Hz)', color='white', fontsize=10)
        plt.ylabel('Gain (dB)', color='white', fontsize=10)
        plt.grid(True, which="both", ls="--", color='#333333', alpha=0.7)
        plt.ylim(-25, 25)
        plt.xlim(20, self.sample_rate / 2)

        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#444444')

        plt.legend(loc='lower left', facecolor='#1e1e1e', edgecolor='#444444', labelcolor='white')
        plt.tight_layout()

        # Render plot to Base64 image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, facecolor='#1e1e1e')
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        return img_b64
