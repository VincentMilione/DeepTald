# DeepTald

DeepTald is a Python-based backend for the automatic analysis of speech and the computation of selected items from the **Thought and Language Disorder (TALD) scale**.

The project combines automatic speech transcription, speaker diarization, and rule-based linguistic analysis to support the assessment of speech and thought-related phenomena. It exposes its functionality through a Flask REST API, allowing an external Flutter frontend to interact with the backend.

The system processes audio recordings, generates diarized transcripts, computes selected TALD scale items, and produces HTML reports containing the results.

## Features

- **Audio transcription:** Converts audio recordings into text using pretrained speech recognition models.
- **Speaker diarization:** Identifies and distinguishes speakers in the recording, associating transcript segments with their respective speakers.
- **Automatic TALD assessment:** Implements the computation of selected TALD scale items through linguistic and textual analysis.
- **Configurable metrics:** Supports configurable thresholds and weights for metrics that require them.
- **Report generation:** Generates HTML reports for individual assessment items and consolidated reports.
- **REST API:** Provides a Flask-based API for communication with an external frontend.
- **Testing:** Includes automated tests for the implemented assessment items.

## Project Structure

```text
DeepTald/
│
├── config/
│   └── metrics_thresholds.json
│
├── data/
│   ├── audios/
│   │   └── interview.wav
│   │
│   └── transcriptions/
│       └── transcription.json
│
├── pytest.ini
├── requirements.txt
│
├── source/
│   ├── scale_items.py
│   ├── schemas.py
│   ├── server.py
│   ├── utils.py
│   │
│   └── transcriber/
│       ├── audio_transcript.py
│       └── audio_transcript_ad_hoc_whisper.py
│
├── templates/
│   └── reports/
│       ├── logorrhea.html
│       ├── perseverance.html
│       ├── rumination.html
│       ├── slowed_thinking.html
│       └── summary.html
│
└── tests/
    ├── logorrhea_test.py
    ├── loss_of_thought_test.py
    ├── narrow_thinking_test.py
    ├── perseverance_test.py
    ├── pressure_to_speech_test.py
    ├── slowed_thinking_test.py
    │
    └── resources/
```

## Architecture

### 1. Automatic TALD Scale Items (`source/scale_items.py`)

This module contains the implementations of the TALD scale items that can be computed automatically from a transcript.

Each item is implemented as a strategy that processes the transcription and returns an assessment score along with additional information (byproducts) that can be used to generate reports.

The implemented strategies can be extended independently.

Not every TALD item can be computed automatically. The project focuses exclusively on items for which an automated computation was considered feasible.

### 2. Metrics Configuration (`config/metrics_thresholds.json`)

Some assessment strategies require thresholds and weights to calculate their scores.

These parameters are stored in `metrics_thresholds.json` and loaded when the Flask server starts.

The configuration allows the assessment parameters to be modified without changing the underlying implementation.

Thresholds and weights can also be updated through the API.

### 3. Audio Transcription and Speaker Diarization (`source/transcriber/`)

The transcriber component implements the audio processing pipeline.

It contains two alternative transcription pipelines:

- `audio_transcript.py`: Implements the Whisper and pyannote-based transcription and speaker diarization pipeline.
- `audio_transcript_ad_hoc_whisper.py`: Implements an alternative ad hoc Whisper transcription pipeline.

Both pipelines are used to obtain a diarized transcript from an input audio recording.

The resulting transcription contains segments associated with speakers and their corresponding timestamps. An optional word-level representation can also be requested.

Both pipelines rely on pretrained models hosted on Hugging Face.

### 4. Flask Server (`source/server.py`)

The Flask application exposes the backend functionality through a REST API.

It provides endpoints for:

- Retrieving and modifying assessment thresholds.
- Uploading audio recordings.
- Starting audio transcription.
- Retrieving previously generated transcriptions.
- Computing individual TALD scale items.
- Generating individual and consolidated HTML reports.
- Collecting frontend feedback.

The server was designed to communicate with a separate Flutter frontend, which is not included in this repository.

**Concurrency limitation:** The original implementation was not designed to handle multiple concurrent sessions. Concurrent usage is therefore not guaranteed. This was an accepted limitation during the original development, as concurrent sessions were outside the project's scope.

### 5. Report Templates (`templates/reports/`)

The project uses Jinja-compatible HTML templates to generate assessment reports.

Individual templates are available for the implemented assessment items, while `summary.html` is used to assemble a consolidated report.

Some assessment items also produce graphical representations of their results.

### 6. Tests (`tests/`)

The repository includes automated tests for the implemented assessment strategies.

The tests cover several linguistic phenomena, including:

- Logorrhea
- Loss of thought
- Narrow thinking
- Perseveration
- Pressure of speech
- Slowed thinking

Test resources and example transcriptions are stored in `tests/resources/`.

---

## Requirements and Installation

### Prerequisites

Before installing the Python dependencies, make sure the following requirements are satisfied:

1. **Python:** A compatible Python environment.
2. **NVIDIA CUDA 12.1:** The project uses PyTorch with CUDA 12.1. CUDA must be installed separately before installing the Python dependencies.
3. **Hugging Face account:** An account is required to authenticate and access the pretrained models used by the transcription pipelines.
4. **NVIDIA GPU:** Recommended for running the transcription models efficiently.

> **Important:** The project was developed using PyTorch with CUDA 12.1. Make sure your NVIDIA driver and CUDA environment are compatible with this configuration.

### 1. Clone the repository

```bash
git clone https://github.com/VincentMilione/DeepTald.git

cd DeepTald
```

### 2. Install CUDA 12.1

Install the NVIDIA CUDA 12.1 environment separately.

You can find the installation instructions on the official NVIDIA website:

https://developer.nvidia.com/cuda-12-1-0-download-archive

Verify that your NVIDIA driver is correctly installed:

```bash
nvidia-smi
```

### 3. Create a Python virtual environment

```bash
python -m venv venv
```

Activate it:

**Linux/macOS:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install PyTorch with CUDA 12.1

Install the CUDA 12.1-compatible PyTorch distribution:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify that PyTorch can access CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The expected output when CUDA is available is:

```text
True
```

### 5. Install the remaining dependencies

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

If necessary, ensure that the installed PyTorch version remains the CUDA 12.1-compatible version specified in the previous step.

### 6. Configure Hugging Face authentication

The transcription pipelines use pretrained models hosted on Hugging Face.

You must have a Hugging Face account to access these models.

1. Create an account at https://huggingface.co/join.
2. Generate an access token from https://huggingface.co/settings/tokens.
3. Make sure the token has the permissions required to access the models used by the transcription pipelines.
4. Accept the relevant model licenses and access conditions if required.

The server reads the Hugging Face token from an environment variable named `HF_TOKEN`.

Create a `.env` file containing:

```env
HF_TOKEN=your_huggingface_token
```

**Note:** Never commit your Hugging Face access token to the repository.

---

## Configuration

The backend uses environment variables to locate configuration files, recordings, transcriptions, and report templates.

The following variables are read by `server.py`:

| Variable | Description |
|---|---|
| `HF_TOKEN` | Hugging Face access token used by the transcription pipelines. |
| `METRICS_THRESHOLDS` | Path to `metrics_thresholds.json`. |
| `RECORDINGS_FOLDER` | Directory where uploaded audio recordings are stored. |
| `TRANSCRIPTIONS_FOLDER` | Directory where generated transcriptions are stored. |
| `REPORT_TEMPLATES` | Directory containing the HTML report templates. |
| `FEEDBACK_FOLDER` | Directory containing the frontend feedback data. |

Make sure all paths point to the appropriate locations in your local installation.

For example, assuming the server is launched from the `source/` directory, the paths could be configured as follows:

```env
HF_TOKEN=your_huggingface_token

METRICS_THRESHOLDS=../config/metrics_thresholds.json
RECORDINGS_FOLDER=../data/audios
TRANSCRIPTIONS_FOLDER=../data/transcriptions
REPORT_TEMPLATES=../templates/reports
FEEDBACK_FOLDER=../data/feedback
```

The corresponding directories must exist before starting the server.

---

## Running the Application

Once all dependencies and environment variables have been configured, start the Flask server.

From the project root:

```bash
cd source
python server.py
```

The server will be available at:

```text
http://localhost:5000
```

The API is intended to be consumed by the external Flutter frontend, which is not part of this repository.

---

## API Endpoints

The following endpoints are exposed by the Flask server.

### Thresholds

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/thresholds` | Retrieves the current assessment strategies and their configuration. |
| POST | `/api/thresholds` | Updates multiple assessment strategies. |
| POST | `/api/thresholds/<item>` | Updates the thresholds and weights of a specific assessment item. |

### Audio Recording

| Method | Endpoint | Description |
|---|---|---|
| PUT | `/api/recording` | Uploads an audio recording. |

The uploaded audio file must be provided using the `audio_file` form-data field.

### Transcription

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/transcription/<filename>` | Starts the transcription process for an uploaded recording. |
| GET | `/api/transcription/<name>` | Retrieves an existing transcription. |

The transcription endpoint accepts an optional JSON body:

```json
{
    "pipeline": "whisper_pyannote",
    "word_level": false
}
```

The `pipeline` parameter selects the transcription implementation:

- `whisper_ad_hoc`: Uses the alternative ad hoc Whisper pipeline.
- `whisper_pyannote`: Uses the Whisper and pyannote pipeline.
- If omitted, the ad hoc Whisper pipeline is used by default.

The `word_level` parameter determines whether the returned transcription should be grouped into word-level speaker segments.

### Assessment Computation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/transcription/<name>/<strategy>` | Computes a specific TALD scale item using an existing transcription. |

The response contains the computed score and additional information generated by the selected assessment strategy.

### Report Generation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/transcription/<name>/report/<strategy>` | Generates an HTML report for an individual assessment item. |
| GET | `/transcription/<name>/report` | Generates a consolidated HTML report. |

### Feedback

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/feedback` | Collects feedback submitted by the frontend. |

---

## Running the Tests

The repository includes automated tests for the implemented assessment strategies.

From the project root, activate the virtual environment and run:

```bash
pytest
```

Alternatively, individual test files can be executed:

```bash
pytest tests/logorrhea_test.py
pytest tests/perseverance_test.py
pytest tests/slowed_thinking_test.py
```

The test resources are available under `tests/resources/`.

## Acknowledgements

This project builds upon pretrained speech recognition and speaker diarization models made available through Hugging Face.

Special thanks to the developers and researchers behind the open-source tools and models used throughout the project.

---

## Disclaimer

DeepTald is a research and software development project intended to support the analysis of speech and language phenomena.

Automatically computed scores should not be interpreted as standalone clinical diagnoses or as a replacement for assessment by qualified professionals.
