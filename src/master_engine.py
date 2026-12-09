
import queue
import time
import numpy as np
import sounddevice as sd
from scipy.signal import lfilter

from main_rc import Compressor, SchroederReverb
from main_eq import EqualizerEngine
from main_pitch import jit_pitch_shift
from pitch_detector import detect_pitch_and_note


def find_usb_device(name_keyword="Plantronics"):
    """Find the device ID by matching the device name."""
    devices = sd.query_devices()

    for idx, dev in enumerate(devices):
        if (
            name_keyword.lower() in dev["name"].lower()
            and dev["max_input_channels"] > 0
            and dev["max_output_channels"] > 0
        ):
            print(
                f"Auto-detected headset '{dev['name']}' "
                f"at Device ID {idx}"
            )
            return idx

    for idx, dev in enumerate(devices):
        if (
            "usb" in dev["name"].lower()
            and dev["max_input_channels"] > 0
            and dev["max_output_channels"] > 0
        ):
            print(
                f"Fallback USB device '{dev['name']}' "
                f"at Device ID {idx}"
            )
            return idx

    print(
        "Warning: No matching USB headset found, "
        "using system default."
    )
    return None


class MasterAudioEngine:

    def __init__(
        self, sample_rate=44100, block_size=2048,
        device_id=None
    ):
        self.sr = sample_rate
        self.block_size = block_size

        if device_id is None:
            self.device_id = find_usb_device("Plantronics")
        else:
            self.device_id = device_id

        self.comp = Compressor(fs=sample_rate)
        self.eq = EqualizerEngine(sample_rate=sample_rate)
        self.reverb = SchroederReverb(fs=sample_rate)

        # Convert equalizer filter states for stereo processing
        self.eq.zi_low = np.column_stack(
            (self.eq.zi_low, self.eq.zi_low)
        )
        self.eq.zi_mid = np.column_stack(
            (self.eq.zi_mid, self.eq.zi_mid)
        )
        self.eq.zi_high = np.column_stack(
            (self.eq.zi_high, self.eq.zi_high)
        )

        self.params = {
            "pitch": 0.0,
            "volume": 1.0,
            "bass_db": 0.0,
            "mid_db": 0.0,
            "treble_db": 0.0,
            "comp_thresh": -20.0,
            "comp_ratio": 4.0,
            "rev_wet": 0.2,
            "rev_dry": 0.8,
            "rev_room": 0.75,
        }

        self.current_pitch = 0.0
        self.current_vol = 1.0

        self.last_onset_time = time.time()
        self.beat_intervals = []
        self.rms_history = np.zeros(43, dtype=np.float32)
        self.history_idx = 0
        self.current_bpm = 0.0

        self.telemetry_queue = queue.Queue()
        self.stream = None

    def update_params(self, new_data):
        """Thread-safe update of DSP state parameters."""
        for key, val in new_data.items():
            if key in self.params:
                self.params[key] = float(val)

        self.comp.threshold_db = self.params["comp_thresh"]
        self.comp.ratio = self.params["comp_ratio"]
        self.reverb.wet = self.params["rev_wet"]
        self.reverb.dry = self.params["rev_dry"]
        self.reverb.feedback = self.params["rev_room"]

    def audio_callback(
        self, indata, outdata, frames, time_info, status
    ):
        if status:
            print(f"Audio Stream Warning: {status}")

        self.current_pitch += (
            self.params["pitch"] - self.current_pitch
        ) * 0.1

        self.current_vol += (
            self.params["volume"] - self.current_vol
        ) * 0.1

        audio = indata.astype(np.float32)

        # 1. Numba Pitch Shifter
        audio = jit_pitch_shift(audio, self.current_pitch)

        # 2. Dynamic Compressor
        audio = self.comp.process(audio)

        # 3. Three-Band Equalizer
        g_low = self.eq.db_to_scale(self.params["bass_db"])
        g_mid = self.eq.db_to_scale(self.params["mid_db"])
        g_high = self.eq.db_to_scale(self.params["treble_db"])

        low_band, self.eq.zi_low = lfilter(
            self.eq.b_low,
            self.eq.a_low,
            audio,
            axis=0,
            zi=self.eq.zi_low
        )

        mid_band, self.eq.zi_mid = lfilter(
            self.eq.b_mid,
            self.eq.a_mid,
            audio,
            axis=0,
            zi=self.eq.zi_mid
        )

        high_band, self.eq.zi_high = lfilter(
            self.eq.b_high,
            self.eq.a_high,
            audio,
            axis=0,
            zi=self.eq.zi_high
        )

        audio = (
            (low_band * g_low)
            + (mid_band * g_mid)
            + (high_band * g_high)
        )

        # 4. Schroeder Reverb
        audio = self.reverb.process(audio)

        # 5. Volume Gain and Peak Level Calculation
        audio = audio * self.current_vol
        peak_level = float(np.max(np.abs(audio)))

        # 6. Peak Limiter / Hard Clipper Protection
        outdata[:] = np.clip(audio, -1.0, 1.0)

        # 7. Musical Note and Pitch Detector
        mono_input = np.mean(indata, axis=1)
        note_name, f0_hz, cents = detect_pitch_and_note(
            mono_input,
            sample_rate=self.sr
        )

        # 8. Onset Detection and BPM Estimation
        mono_track = np.mean(audio, axis=1)
        current_rms = float(
            np.sqrt(np.mean(mono_track ** 2))
        )
        avg_rms = np.mean(self.rms_history)

        if current_rms > (avg_rms * 1.5) and current_rms > 0.02:
            now = time.time()
            delta = now - self.last_onset_time

            if 0.25 < delta < 2.0:
                self.beat_intervals.append(delta)

                if len(self.beat_intervals) > 8:
                    self.beat_intervals.pop(0)

                self.current_bpm = round(
                    60.0 / np.mean(self.beat_intervals), 1
                )

            self.last_onset_time = now

        self.rms_history[self.history_idx] = current_rms
        self.history_idx = (
            self.history_idx + 1
        ) % len(self.rms_history)

        # 9. Queue Telemetry Frame
        if self.telemetry_queue.qsize() < 5:
            self.telemetry_queue.put(
                {
                    "bpm": self.current_bpm,
                    "peak": round(peak_level, 3),
                    "note": note_name if note_name else "--",
                    "freq": f0_hz,
                    "cents": cents,
                }
            )

    def start(self):
        print("Pre-compiling Numba JIT kernels ...")

        dummy_block = np.zeros(
            (self.block_size, 2), dtype=np.float32
        )

        jit_pitch_shift(dummy_block, 2.0)
        _ = self.comp.process(dummy_block)
        _ = self.reverb.process(dummy_block)

        print(
            f"DSP kernels ready. Starting audio stream "
            f"on Device ID {self.device_id}..."
        )

        device_target = (
            (self.device_id, self.device_id)
            if self.device_id is not None
            else None
        )

        self.stream = sd.Stream(
            device=device_target,
            channels=2,
            samplerate=self.sr,
            blocksize=self.block_size,
            dtype="float32",
            callback=self.audio_callback,
        )

        self.stream.start()
