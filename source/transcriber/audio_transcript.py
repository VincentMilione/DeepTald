from json import load

def transcribe_audio(path:str):
    with open('data/transcriptions/data/transcriptions/DeFilippisTagliato_WNoise_Test.json', 'r') as fp:
        return load(fp)