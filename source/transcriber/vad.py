import torch
from pyannote.audio import Audio
from pyannote.core import Segment

class VAD: 
    def __init__ (self):
        pass

    def chunkize (self, file:str) -> list[list[Segment]]:
        audio = Audio()
        return [[Segment(0, audio.get_duration(file))]]

class VAD_Silero (VAD):
    
    def __init__(self, vad_threshold:float = 0.4, chunk_threshold:float = 0.4):
        self.VAD_SR = 16000
        self.vad_threshold = vad_threshold
        self.chunk_threshold = chunk_threshold
        self.model, self.utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad", model="silero_vad", onnx=False)
        
    def _convert_to_seconds(self, t):
        u = [[]]
        for i in range(len(t)):
            if i > 0 and t[i]["start"] > t[i - 1]["end"] + (self.chunk_threshold * self.VAD_SR):
                u.append([])
            u[-1].append(t[i])
        # Convert timestamps to seconds

        return [[Segment(x['start'] / self.VAD_SR, x['end'] / self.VAD_SR) for x in sublist] for sublist in u]

    def chunkize(self, file:str) -> list[list[Segment]]:
        # Generate VAD timestamps
        (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = self.utils

        wav = read_audio(file, sampling_rate=self.VAD_SR)
        lst = get_speech_timestamps(wav, self.model, sampling_rate=self.VAD_SR, threshold=self.vad_threshold)
        segs_lst = self._convert_to_seconds(lst)

        return segs_lst

if __name__ == "__main__":
    vad_model  = VAD_Silero()
    print(vad_model.chunckize("./AudioTest/output.wav"))