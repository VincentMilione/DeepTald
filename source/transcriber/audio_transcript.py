from itertools import groupby
import whisper
import diarization as dz
from pyannote.audio import Audio
from pyannote.core import Segment, Annotation
import numpy as np
import json
from vad import VAD, VAD_Silero

audio = Audio()
num_speakers = 2 #@param {type:"integer"}
model_size = 'medium' #@param ['tiny', 'base', 'small', 'medium', 'large']
model_name = model_size

def _get_closest_segment(diary:Annotation, target_segment:Segment):
    closest_segment = None
    min_distance = float('inf')

    for segment in diary.itersegments():
        distance = distance = min(
            abs(target_segment.start - segment.end),
            abs(target_segment.end - segment.start),
            abs(target_segment.start - segment.start),
            abs(target_segment.end - segment.end)
        )

        if distance < min_distance:
            min_distance = distance
            closest_segment = segment

    return diary.crop(closest_segment).argmax()

def _assign_speaker(diary:Annotation, segment:Segment):
  speaker = diary.crop(segment).argmax()
  return speaker if speaker is not None else _get_closest_segment(diary, segment)

def transcribe_audio(path):
  duration = audio.get_duration(path)
  model = whisper.load_model(model_size, device = 'cpu')
  
  #eseguo la diarization con la pipeline realizzata e la trascrizione con whisper
  duration, embeddings, vad_timestamps, diary = dz.diarize(path, vad_model=VAD_Silero())
  result = model.transcribe(path, word_timestamps = 'true', language="it")

  #combinazione diarization e trascrizione (vengono ricostruiti i segmenti per matchare speaker - segmento)
  result["segments"] =  [
    {**segment_data, 
     "speaker": _assign_speaker(diary, Segment(segment_data["start"], segment_data["end"])), 
     "words": [{**word, "speaker":  _assign_speaker(diary, Segment(word["start"], word["end"]))} 
               for word in segment_data["words"]]
    } 
    for segment_data in result["segments"]
  ]
  
  return result["segments"]

######## TEST ############

from datetime import timedelta
import json
import subprocess

def send_ntfy_message(message):
    url = "http://192.168.1.9/Dev"  # Replace with your actual ntfy server URL and topic
    curl_command = [
        "curl", "-d", message, url
    ]
    subprocess.run(curl_command)

if __name__ == "__main__":
  try:
    transcription,duration,result,word_count,n_words_doctor,n_words_patient=transcribe_audio("./AudioTest/DeFilippisTagliato_WNoise_Test.wav")
    
    with open('results/result.json', 'w') as fp:
      json.dump(transcription, fp)
    
    transcription_feed = [(segment["speaker"], timedelta(seconds=round(segment["start"])),  \
                           timedelta(seconds=round(segment["end"])), segment["text"]) for segment in transcription]

    with open('results/transcription-original.txt', 'w', encoding="utf-8") as file:
        for speaker, start, end, text in transcription_feed:
            file.write(f"{speaker} {start} {end}\n")
            file.write(f"{text.strip()}\n")
    send_ntfy_message("Go ahead")
  except Exception as e:
    print(e)
    send_ntfy_message("qualcosa è andata male!!")