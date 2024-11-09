from torch.cuda import empty_cache 
from glob import glob
from torch import manual_seed
from os.path import join, exists
from tqdm import tqdm
from os import makedirs, _exit
from pathlib import Path
from json import dump, load
import sys
import traceback
import whisper

def _save_state(state):
    with open(CHECKPOINT_FILE, 'w') as file:
        dump(state, file)

def _load_state():
    if not exists(CHECKPOINT_FILE): return None
    with open(CHECKPOINT_FILE, 'r') as file:
        return load(file)

def transcribe(path):
    model = whisper.load_model("medium", device = "cuda")
    result = model.transcribe(path, word_timestamps = 'true', language="it")
    return result["segments"]

manual_seed(45)
CHECKPOINT_FILE = 'checkpoint.json'
checkpoint = _load_state() or { 'computed' : 0 }


'''

Il programma prende in input unicamente la cartella di destinazione delle trascrizioni 
generate. Assume che la cartella di input abbia il nome della cartella scaricata dal drive
(mls_conversation_italian_wav) e che questa sia localizzata nella cartella del progetto.

Qualora non venga specificato un percorso di destinazione il programma genera una cartella
'transcripts' all'interno della cartella 'mls_conversation_italian_wav' e depositerà
le trascrizioni al suo interno.

Il programma è dotato della capacità di riprendere l'esecuzione dal momento in cui viene fermato,
con CTRL + C. Se qualcosa dovesse succedere e bisogna rieseguire tutte le trascrizioni da capo,
elimina il file 'checkpoint.json' generato alla root del progetto. Se invece si deve rieseguire 
da un i-essima trascrizione in poi allora modificare la variabile computed all'interno del 
file json.

ATTENZIONE: E' altamente consigliato eseguire il commando python nel seguente modo:
 
        python -W ignore transcription_script.py

Durante l'esecuzione, moduli di whiper potrebberò generare UserWarnings relativi al tentativo
fallito del loading dei moduli Triton. Indagando la questione è irrisolvibile se CUDA è stato 
installato su Windows... se CUDA è installato sulla WSL non dovrebberò esserci problemi.

IN CASO DI ERRORI: durante una trascrizione, se dovesse essere lanciata una qualsiasi eccezione,
essa viene catturata e riportata in un file di log, custodita in una cartella logs generata 
automaticamente.
'''

if "__main__" == __name__:
    log_folder = "logs"
    input_base_path = "mls_conversation_italian_wav"
    output_base_path = join(input_base_path, "transcripts") if len(sys.argv) == 1 else sys.argv[1]

    if not exists(output_base_path): makedirs(output_base_path)
    if not exists(log_folder): makedirs(log_folder)

    files = [path for path in glob( join(input_base_path, "*", "*.wav"))]
    files = files[checkpoint['computed']:]

    for wav_file in tqdm(files):            
        basename = Path(wav_file).stem
        trascript_out = join(output_base_path, f'{basename}.json')

        try: 
            segments = transcribe(wav_file)
            with open(trascript_out, "w") as fp: dump(segments, fp, indent=5)
        except KeyboardInterrupt:
            print("Bye Bye! See you soon iui")
            empty_cache()
            _exit(0)
        except Exception as e:
            message = f'Error occured: {e}\n {traceback.format_exc()}'
            with open(join(log_folder, f'{basename}.log'), "w") as log_file: print(message, file=log_file)
        finally:
            empty_cache()
            checkpoint['computed'] += 1
            _save_state(checkpoint)