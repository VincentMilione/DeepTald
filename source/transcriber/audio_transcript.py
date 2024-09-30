from functools import reduce
from torch.cuda import is_available 
import whisperx


batch_size = 16 # reduce if low on GPU mem
compute_type = "int8" # change to "int8" if low on GPU mem (may reduce accuracy)

def transcribe_audio(audio_file):
    # 1. Transcribe with original whisper (batched)
    device = "cuda" if is_available() else "cpu" 
    model = whisperx.load_model("medium", device)
    
    # save model to local path (optional)
    # model = whisperx.load_model("large-v2", device, compute_type=compute_type, download_root=model_dir)

    audio = whisperx.load_audio(audio_file)
    result = model.transcribe(audio)

    # delete model if low on GPU resources
    # import gc; gc.collect(); torch.cuda.empty_cache(); del model

    # 2. Align whisper output
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # delete model if low on GPU resources
    # import gc; gc.collect(); torch.cuda.empty_cache(); del model_a

    # 3. Assign speaker labels
    diarize_model = whisperx.DiarizationPipeline(model_name="pyannote/speaker-diarization-3.1", use_auth_token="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", device=device)

    # add min/max number of speakers if known
    # diarize_model(audio, min_speakers=min_speakers, max_speakers=max_speakers)
    diarize_segments = diarize_model(audio, min_speakers=2, max_speakers=2)

    #map first speaker to clinician and second to patient
    diarize_segments["speaker"] =  diarize_segments['speaker'].replace({'SPEAKER_00': 'CLINICIAN', 'SPEAKER_01': 'PATIENT'}) \
        if diarize_segments.iloc[0]['speaker'] == "SPEAKER_00" else \
        diarize_segments['speaker'].replace({'SPEAKER_00': 'PATIENT', 'SPEAKER_01': 'CLINICIAN'})

    result = whisperx.assign_word_speakers(diarize_segments, result)
    segments = result['segments']

    return segments

#### TEST WITH MAIN ####

import json
from datetime import timedelta

def _merge_segments(result, segment):
        if result and result[-1][0] == segment[0]:
            result[-1] = (result[-1][0], result[-1][1], segment[2], result[-1][3] + " " + segment[3])
        else:
            result.append(segment)
        return result

if __name__ == "__main__":
  try:
    transcription,duration,result,word_count,n_words_doctor,n_words_patient,first=transcribe_audio("./AudioTest/DeFilippisTagliato_WNoise_Test.wav")
    
    with open('results/result.json', 'w') as fp:
      json.dump(transcription, fp)
    
    transcription_feed = [(segment["speaker"], timedelta(seconds=round(segment["start"])),  \
                           timedelta(seconds=round(segment["end"])), segment["text"]) for segment in transcription]
    compact_transcription_feed = reduce(_merge_segments, transcription_feed, [])
    
    with open('results/transcription.txt', 'w', encoding="utf-8") as file:
        for speaker, start, end, text in compact_transcription_feed:
            file.write(f"{speaker} {start} {end}\n")
            file.write(f"{text.strip()}\n")

    with open('results/transcription-original.txt', 'w', encoding="utf-8") as file:
        for speaker, start, end, text in transcription_feed:
            file.write(f"{speaker} {start} {end}\n")
            file.write(f"{text.strip()}\n")
  except Exception as e:
    print(e)