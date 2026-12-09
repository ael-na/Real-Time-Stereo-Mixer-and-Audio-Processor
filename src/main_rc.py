import numpy as np
from numba import njit #just-in-time-compiler

@njit
def process_compressor_core(x, fs, threshold_db, ratio, attack_s, release_s, knee_db, makeup_db, env_state):
    """
    x=incoming block , fs = sample rate , env_state = prv envelope memory state
    """
    n_samples, n_channels = x.shape #extracts no. of audio frames and channels (eg: 2 for stereo)
    y = np.zeros_like(x) #output array

    #calculation of single-pole IIR filter (smoothening) coefficient
    alpha_att = np.exp(-1.0 / (fs * attack_s)) # to catch sudden spikes
    alpha_rel = np.exp(-1.0 / (fs * release_s)) # to let volume recover naturally

    makeup_linear = 10.0 ** (makeup_db / 20.0)
    eps = 1e-12 #to prevent divide by log(0) due to pure silence

    '''stereo-linked peak detection - iterate sample by sample'''
    for n in range(n_samples):
        # Taking max(left,right) channels to ensure the stereo image does not shift sideways
        peak = 0.0
        for ch in range(n_channels):
            abs_val = abs(x[n, ch]) #energy is related to magnitude so we take the absolute value
            if abs_val > peak:
                peak = abs_val

        '''Envelope follower - Single pole IIR Filter
        y[n] = alpha*y[n-1] + (1 - alpha)*x[n]
        it tracks the smooth overall loudness profile
        '''

        if peak > env_state: #indicates volume is rising
            env_state = alpha_att * env_state + (1.0 - alpha_att) * peak #changes quickly via alpha-att
        else: 
            env_state = alpha_rel * env_state + (1.0 - alpha_rel) * peak #discharges slowly via alpha-rel

        '''Gain computer(Soft knee characteristics)'''
        env_db = 20.0 * np.log10(env_state + eps)

        # Soft-knee gain computation
        if 2.0 * (env_db - threshold_db) < -knee_db:
            gain_target_db = env_db #no compression needed
        elif 2.0 * abs(env_db - threshold_db) <= knee_db:
            diff = env_db - threshold_db + (knee_db / 2.0)
            gain_target_db = env_db + ((1.0 / ratio - 1.0) * (diff * diff)) / (2.0 * knee_db)
        else: #full compression is applied
            gain_target_db = threshold_db + (env_db - threshold_db) / ratio

        '''Gain attenuation and application'''
        gain_red_db = gain_target_db - env_db
        gain_linear = (10.0 ** (gain_red_db / 20.0)) * makeup_linear

        for ch in range(n_channels):
            y[n, ch] = x[n, ch] * gain_linear

    return y, env_state

@njit
def process_comb(x, buffer, idx, feedback, damp, filter_state):
    """Lowpass Feedback Comb Filter.
       x = monoblock , buffer = array representing delay length
       idx = pointer telling where we are in the circular buffer
       feedback = room decay time , damp = high freequency absorbtion factor    
    """
    n = len(x)
    buf_len = len(buffer)
    out = np.empty(n, dtype=np.float32)

    for i in range(n):
        buf_out = buffer[idx] #delayed echo - sound that was written to the memory slot D(buf_len) samples ago 
        filter_state = buf_out * (1.0 - damp) + filter_state * damp
        buffer[idx] = x[i] + filter_state * feedback #write back to delay line
        out[i] = buf_out #store in output array
        idx = (idx + 1) % buf_len

    return out, idx, filter_state

@njit
def process_allpass(x, buffer, idx, gain):
    """Schroeder Allpass Filter.
       -to remove the ringy and mettallic sound of the out of comb filters
       -it has a flat freq responce but scrambles and shifts the phase across diff frequencies.
       -hence it diffuses or smears the sharp echo transients
    """
    n = len(x)
    buf_len = len(buffer)
    out = np.empty(n, dtype=np.float32)

    for i in range(n):
        buf_out = buffer[idx] 
        buffer[idx] = x[i] + buf_out * gain
        '''feedforward substraction'''
        out[i] = -gain * buffer[idx] + buf_out #difference equation of canonical schroeder all pass filter
        idx = (idx + 1) % buf_len

    return out, idx

class Compressor:
    def __init__(self, fs=44100, threshold_db=-18.0, ratio=4.0, attack_ms=10.0, release_ms=100.0, knee_db=6.0, makeup_db=3.0):
        self.fs = fs
        self.threshold_db = threshold_db
        self.ratio = ratio
        self.attack_s = attack_ms / 1000.0
        self.release_s = release_ms / 1000.0
        self.knee_db = knee_db
        self.makeup_db = makeup_db
        self.env_state = 0.0

    def process(self, block):
        out, self.env_state = process_compressor_core(
            block, self.fs, self.threshold_db, self.ratio,
            self.attack_s, self.release_s, self.knee_db, self.makeup_db, self.env_state
        )
        return out


class SchroederReverb:
    def __init__(self, fs=44100, wet_level=0.3, dry_level=0.7, room_size=0.75, damp=0.25):
        self.wet = wet_level
        self.dry = dry_level

        # Mutually prime delay lengths tuned for standard Schroeder/Freeverb at 44.1 kHz
        scale = fs / 44100.0
        self.comb_delays = [int(d * scale) for d in [1116, 1188, 1277, 1356]] #these numbers corresponds to sound travelling around 8.5-10.5 metres
        self.ap_delays = [int(d * scale) for d in [225, 556]]

        self.comb_bufs = [np.zeros(d, dtype=np.float32) for d in self.comb_delays]
        self.comb_ptrs = [0] * 4
        self.comb_damps = [0.0] * 4
        self.feedback = room_size
        self.damp = damp

        self.ap_bufs = [np.zeros(d, dtype=np.float32) for d in self.ap_delays]
        self.ap_ptrs = [0] * 2
        self.ap_gain = 0.5

    def process(self, block):
        # Downmix input to mono for reverb tank injection
        mono_in = 0.5 * (block[:, 0] + block[:, 1])

        # 4 Parallel Comb Filters
        comb_sum = np.zeros_like(mono_in)
        for i in range(4):
            c_out, self.comb_ptrs[i], self.comb_damps[i] = process_comb(
                mono_in, self.comb_bufs[i], self.comb_ptrs[i], self.feedback, self.damp, self.comb_damps[i]
            )
            comb_sum += c_out

        # 2 Cascaded Allpass Filters
        ap_sig = comb_sum
        for i in range(2):
            ap_sig, self.ap_ptrs[i] = process_allpass(
                ap_sig, self.ap_bufs[i], self.ap_ptrs[i], self.ap_gain
            )

        # Output Wet/Dry Matrix
        out = np.zeros_like(block)
        out[:, 0] = block[:, 0] * self.dry + ap_sig * self.wet
        out[:, 1] = block[:, 1] * self.dry + ap_sig * self.wet
        return out
