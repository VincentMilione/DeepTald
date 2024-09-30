import numpy as np
from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
from pyannote.audio import Audio
from pyannote.core import Segment, Annotation
from sklearn.cluster import KMeans
from vad import VAD, VAD_Silero

audio = Audio ()

'''Questo generatore prende in input un segmento audio (ed altri elementi necessari) e restituisce l'embedding corrispondente
  utilizzando un modello di speaker embedding pre-allenato (ECAPA-TDNN). Gli embedding sono necessari per creare
  dei cluster in base allo speaker corrispondente
  '''
def _embedding_gen(embedding_model, path, duration, seq, interval):
  for clip in seq:
    waveform, sample_rate = audio.crop(path, clip)
    
    tensor = waveform.to('cpu')[None]
    output = embedding_model(tensor)
    
    yield output
    
def diarize(file:str, num_speakers:int = 2, vad_model:VAD = VAD_Silero(), interval:float = 0.5):
  duration = audio.get_duration(file)
  embedding_model = PretrainedSpeakerEmbedding("speechbrain/spkrec-ecapa-voxceleb", device = "cpu")
  vad_chunks:list[list[Segment]] = vad_model.chunkize(file)
  
  vad_timestamps = [Segment(sublist[0].start, sublist[-1].end) for sublist in vad_chunks]
  tmp_chunks = [np.arange(segment.start,segment.end,interval) for segment in vad_timestamps]
  tmp_chunks = [[Segment(segments[i], segments[i+1]) for i in range(len(segments) - 1)] for segments in tmp_chunks]
  chunks = np.concatenate(tmp_chunks)
  
  #Genera embeddings
  embeddings = [embedding for embedding in _embedding_gen(embedding_model, file, duration, chunks, interval)]
  embeddings = np.vstack(embeddings)
  embeddings = np.nan_to_num(embeddings)

  #effettua il clustering degli embeddings generati
  kmeans = KMeans(n_clusters=num_speakers, random_state=0).fit(embeddings)
  labels = ["SPEAKER_01" if label == 1 else f"SPEAKER_00" for label in kmeans.labels_]
  first_speaker = labels[0]
  label_mapping = {"SPEAKER_00" : "CLINICIAN", "SPEAKER_01" : "PATIENT"} if first_speaker == "SPEAKER_00" else \
                  {"SPEAKER_00" : "PATIENT", "SPEAKER_01" : "CLINICIAN"}

  diary:Annotation = Annotation()
  for segment, label in zip(chunks, labels): diary[segment] = label_mapping.get(label)

  return duration, embeddings, vad_timestamps, diary 

if __name__ == "__main__":
  duration, labels =diarize('./AudioTest/output.wav')
  print(labels)