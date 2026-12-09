
import queue
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import scipy.signal
from numba import njit


@njit(fastmath=True)
def jit_pitch_shift(audio_block, semitones):
    block_f32 = audio_block.astype(np.float32)

    if abs(semitones) < 0.01:
        return block_f32.copy()

    factor = 2.0 ** (semitones / 12.0)
    frames_in = len(block_f32)

    if frames_in == 0:
        return block_f32

    x_original = np.arange(frames_in, dtype=np.float32)
    x_resampled = np.linspace(
        0.0,
        float(frames_in - 1),
        int(frames_in / factor)
    )

    left_shifted = np.interp(
        x_resampled, x_original, block_f32[:, 0]
    ).astype(np.float32)

    right_shifted = np.interp(
        x_resampled, x_original, block_f32[:, 1]
    ).astype(np.float32)

    resampled_stereo = np.stack(
        (left_shifted, right_shifted), axis=-1
    )

    out = np.zeros((frames_in, 2), dtype=np.float32)
    res_len = len(resampled_stereo)

    if res_len >= frames_in:
        out[:frames_in] = resampled_stereo[:frames_in]

        fade_len = min(64, frames_in)
        fade_in = np.linspace(
            0.0, 1.0, fade_len, dtype=np.float32
        )[:, None]
        fade_out = np.linspace(
            1.0, 0.0, fade_len, dtype=np.float32
        )[:, None]

        out[-fade_len:] = (
            out[-fade_len:] * fade_out
            + resampled_stereo[
                frames_in:frames_in + fade_len
            ] * fade_in
        )

    else:
        out[:res_len] = resampled_stereo

        fade_len = min(64, res_len)
        if fade_len > 0:
            fade_out = np.linspace(
                1.0, 0.0, fade_len, dtype=np.float32
            )[:, None]

            out[res_len - fade_len:res_len] *= fade_out

    return out


class RealTimeStereoProcessor:
    def __init__(self, sample_rate=44100, block_size=2048):
        self.sr = sample_rate
        self.block_size = block_size

        self.target_pitch = 0.0
        self.target_volume = 1.0
        self.current_pitch = 0.0
        self.current_volume = 1.0

        self.source_mode = "mic"
        self.file_path = None
        self.file_data = None
        self.file_index = 0

        self.current_bpm = 0.0
        self.last_onset_time = time.time()
        self.beat_intervals = []
        self.rms_history = np.zeros(43, dtype=np.float32)
        self.history_index = 0

        self.telemetry_queue = queue.Queue()
        self.stream = None

    def update_parameters(self, data):
        if "pitch" in data:
            self.target_pitch = float(data["pitch"])

        if "volume" in data:
            self.target_volume = float(data["volume"])

    def set_source_mode(self, mode, file_path=None):
        self.source_mode = mode

        if mode == "file" and file_path:
            self.file_path = file_path
            data, file_sr = sf.read(
                file_path, always_2d=True
            )
            data = data.astype(np.float32)

            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)

            if file_sr != self.sr:
                num_samples = int(
                    len(data) * self.sr / file_sr
                )
                data = scipy.signal.resample(
                    data, num_samples
                ).astype(np.float32)

            self.file_data = data
            self.file_index = 0

    def audio_callback(
        self, indata, outdata, frames, time_info, status
    ):
        if status:
            print(f"Audio Status: {status}")

        self.current_pitch += (
            self.target_pitch - self.current_pitch
        ) * 0.1

        self.current_volume += (
            self.target_volume - self.current_volume
        ) * 0.1

        current_input = np.zeros(
            (frames, 2), dtype=np.float32
        )

        if self.source_mode == "mic":
            if indata is not None and indata.shape[1] >= 2:
                current_input = indata[:, :2].astype(
                    np.float32
                )

        elif (
            self.source_mode == "file"
            and self.file_data is not None
        ):
            file_len = len(self.file_data)

            if file_len > 0:
                for i in range(frames):
                    current_input[i] = self.file_data[
                        self.file_index
                    ]
                    self.file_index = (
                        self.file_index + 1
                    ) % file_len

        # Pitch processing
        processed_data = jit_pitch_shift(
            current_input, self.current_pitch
        )

        # Apply output volume and write to hardware speakers
        final_output = processed_data * self.current_volume
        outdata[:] = np.clip(final_output, -1.0, 1.0)

    def start_stream(self):
        if self.stream and self.stream.active:
            return

        print("Warm-compiling DSP engine ...")
        dummy_block = np.zeros(
            (self.block_size, 2), dtype=np.float32
        )
        jit_pitch_shift(dummy_block, 2.0)

        # Open explicit output/input audio stream
        self.stream = sd.Stream(
            samplerate=self.sr,
            blocksize=self.block_size,
            channels=(2, 2),
            dtype="float32",
            callback=self.audio_callback
        )

        self.stream.start()
        print(
            "Audio Stream successfully outputting to system speakers."
        )
