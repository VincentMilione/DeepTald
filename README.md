In questo branch, è contenuto il file per generare le trascrizioni transcription_script.py - usando il conversational dataset. Per poterlo usare, seguire le seguenti:
# Ambiente
- Python version: 3.9.13
- Librerie: pyTorch v.2.3.1 con CUDA 12.1 e Whisper
```
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```
```
pip openai-whisper git+https://github.com/openai/whisper.git@6dea21fd7f7253bfe450f1e2512a0fe47ee2d258
```
# Istruzioni
Una volta configurato l'ambiente, effettuare il download del dataset "mls_conversation_italian_wav" dal drive. Estrarre
la cartella alla root del progetto ed eseguire il commando:
```
python -W ignore transcription_script.py
```
Maggiori informazioni riguardo il funzionamento dello script sono state inserite in commento nel modulo stesso. 
A scopo di sintesi riporto gli aspetti rilevanti:

- Implementato meccanismo di checkpoint
- Errori durante una trascrizione sono catturati ed inseriti in appositi file di log
- Per semplicità è possibile solo specificare la cartella di destinazione dell'output... quindi assicurarsi che il dataset è posto alla root del progetto come specificato e che non siano effettuate alterazioni al modo in cui il dataset è presentato.
