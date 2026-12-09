# Real-Time Stereo Mixer and Audio Processor

A Raspberry Pi 4-based real-time stereo audio processing platform featuring multiple digital signal processing effects and a web-based control dashboard.

## Project Overview

This project implements a multi-effects stereo audio processor using Python and digital signal processing techniques. It is designed to capture stereo audio through a USB headset, process the audio in blocks, and provide real-time control through a browser-based dashboard.

The processing chain combines equalization, dynamic range compression, pitch shifting, reverberation, and master volume control.

## Features

- **Three-Band Equalizer:** Adjustable bass, midrange, and treble using second-order Butterworth IIR filters.
- **Dynamic Range Compressor:** Linked-stereo compression with soft-knee characteristics, attack and release control, and makeup gain.
- **Pitch Shifting:** Semitone-based pitch adjustment using linear interpolation and block-based crossfading.
- **Schroeder Reverb:** Four parallel feedback comb filters followed by two cascaded all-pass filters.
- **Master Volume and Peak Limiting:** Output gain adjustment and clipping protection.
- **Pitch and Note Analysis:** Fundamental-frequency estimation and musical note identification.
- **BPM Tracking:** Beat estimation using changes in signal energy.
- **Web Dashboard:** Browser-based controls and live visualisation using HTML, JavaScript, and WebSockets.

## System Architecture

The audio processing pipeline follows this sequence:

1. Stereo audio capture through a USB headset.
2. Pitch shifting.
3. Dynamic range compression.
4. Three-band equalization.
5. Schroeder reverberation.
6. Master volume adjustment and peak limiting.
7. Stereo audio output.

Pitch and note analysis and beat tracking operate alongside the audio-processing chain. A FastAPI backend communicates with the web dashboard through a WebSocket connection.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming language | Python 3 |
| Numerical processing | NumPy, SciPy |
| DSP optimisation | Numba |
| Audio input/output | SoundDevice, PortAudio |
| Audio file handling | SoundFile |
| Visualisation | Matplotlib |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML5, CSS, JavaScript, Tailwind CSS |
| Hardware platform | Raspberry Pi 4 Model B |
| Audio interface | USB stereo headset |

## Repository Structure

```text
Real-Time-Stereo-Mixer-and-Audio-Processor/
│
├── src/
│   ├── main_rc.py
│   ├── main_eq.py
│   ├── main_pitch.py
│   ├── master_engine.py
│   └── app.py
│
├── dashboard/
│   └── index.html
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ael-na/Real-Time-Stereo-Mixer-and-Audio-Processor.git
cd Real-Time-Stereo-Mixer-and-Audio-Processor
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Current Development Status

The source files and dashboard have been organised into the repository. Integration checks, dependency completion, and execution testing are still pending.

The pitch and note detection function referenced by the master engine requires its implementation to be added before the complete application can run.

## Hardware Platform

The project is designed around:

- Raspberry Pi 4 Model B
- Poly Blackwire C3220 USB stereo headset

## Project Documentation

Project report and presentation documents will be added to the `docs/` directory.

---

**Project:** Real-Time Stereo Mixer and Audio Processor  
**Platform:** Raspberry Pi 4  
**Domain:** Digital Signal Processing, Audio Processing, Embedded Systems
