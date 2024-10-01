from flask import Flask, abort, make_response, request, jsonify, render_template  
from inflection import underscore
from transcriber.audio_transcript import transcribe_audio
from scale_items import Strategy
from os.path import join, exists
from pathlib import Path
from dotenv import dotenv_values
from json import loads, load, dump

app = Flask(__name__, template_folder="../templates")

env = dotenv_values()
strategies = {}

@app.route("/strategies", methods = ["GET"])
def initialize(): return jsonify(strategies)

@app.route("/upload", methods=["POST"])
def upload_file():
    if 'audio' not in request.files: return make_response(jsonify({'message' : 'Nessun file audio caricato'}, 400))
    
    file = request.files['audio']
    
    # Verifica se il file è stato effettivamente caricato
    if file.filename == '': return make_response(jsonify({'message' : 'Nessun file selezionato'}, 400))
    
    # Salva il file audio
    file.save(join(env['RECORDINGS_FOLDER'], file.filename))
    return jsonify({'message': 'File audio caricato con successo'})

@app.route("/start_transcription", methods=["POST"])
def start_transcription():
    # Verifica se il parametro 'audioFileName' è presente nella richiesta
    if 'audioFileName' not in request.form: return make_response(jsonify({'message' : 'Nome del file audio mancante'}, 400))
    
    # Recupera il nome del file audio dalla richiesta
    audio_file_name = request.form['audioFileName']
    path_to_recording = join(env['RECORDINGS_FOLDER'], audio_file_name)
    path_to_transcription = join(env['TRANSCRIPTIONS_FOLDER'], f'{Path(audio_file_name).stem}.json')

    if not exists(path_to_recording): return make_response(jsonify({'message' : 'Recording has not been added'}, 400))
    if exists(path_to_transcription): return make_response(jsonify({'message' : 'Transcription already exists'}, 400))
    
    # Esegui la trascrizione dell'audio con il nome del file fornito
    segments = transcribe_audio(path_to_recording)
    with open(path_to_transcription, "w") as transcription_file: dump(segments, transcription_file)

    # Restituisci il risultato della trascrizione al frontend
    return jsonify({'transcription': segments, 'message' : "Trascrizione completata"})

@app.route("/get_transcription", methods=["GET"])
def get_transcription():
    # Verifica se il parametro 'audioFileName' è presente nella richiesta
    if 'audioFileName' not in request.json: return make_response(jsonify({'message' : 'Nome del file audio mancante'}, 400))

    # Recupera il nome del file audio dalla richiesta
    audio_file_name = request.json['audioFileName']
    audio_file_name = Path(audio_file_name).stem
    path_to_transcription = join(env['TRANSCRIPTIONS_FOLDER'], f'{audio_file_name}.json')

    if not exists(path_to_transcription): return make_response(jsonify({'message' : 'Transcription does not exist'}, 400))
    with open(path_to_transcription, "r") as transcription_file: segments = load(transcription_file)
    
    return jsonify({'transcription': segments, 'message' : 'Trascrizione trovata'})

@app.route("/modify_thresholds", methods = ["POST"] )
def modify_thresholds():
    data = request.json
    strategy:Strategy = strategies[data["item"]]
    weights, thresholds = data["thresholds"].values()

    strategy.setValues(weights, thresholds)
    with open(env["METRICS_THRESHOLDS"], "w") as file: dump(thresholds, file, indent=5)

    return jsonify({'message' : "thresholds sono stati modificati"})

@app.route("/compute_item", methods = ["POST"] )
def compute_scale_item():
    if 'item' not in request.json: return make_response(jsonify({'message' : 'item non è specificato'}) , 400)
    if request.json['item'] not in strategies: return make_response(jsonify({'message' : 'item selezionato non esiste'}), 400)
    if (response := get_transcription()).status_code != 200: return response

    scale_item = request.json['item']
    message, transcription = loads(response.data).values()
    
    strategy:Strategy = strategies.get(scale_item) 
    result = strategy.execute(transcription, "CLINICIAN", "PATIENT")  

    return jsonify({'risultati' : result, 'message' : 'Computazione Terminata'})

@app.route("/generate_report", methods = ["POST"] )
def generate_report():
    if (response := compute_scale_item()).status_code != 200: return response
    
    strategy = request.json["item"]
    score, byproducts = loads(response.data)
    path_to_file = Path(join(env["REPORT_TEMPLATES"], f'{strategy}.html')).as_posix()

    return render_template(path_to_file, score=score, **byproducts)

@app.route("/add_feedback", methods = ["POST"] )
def feedback_addition():
    if 'item' not in request.json: return make_response(jsonify({'message' : 'item non è specificato'}, 400))
    if 'first' not in request.json: return make_response(jsonify({'message' :'prima domanda non è stata riempita'}, 400))
    if 'second' not in request.json: return make_response(jsonify({'message' :'seconda domanda non è stata riempita'}, 400))
    if 'third' not in request.json: return make_response(jsonify({'message' :'terza domanda non è stata riempita'}, 400))

    item_checked = request.json['item']
    response_first = request.json['first']
    response_second = request.json['second']
    response_third = request.json['third']

    # Carica il file JSON
    folder = env['FEEDBACK_FOLDER']
    with open(join(folder, 'feedback.json'), 'r') as json_file:
        data = load(json_file)

    #Aggiorna i counter associati a ciascuna domanda e il numero di sottomissioni
    responses = [response_first, response_second, response_third]
    questions = data.get(item_checked, {}).get('domande', [])

    for idx, (question, response) in enumerate(zip(questions, responses)):
        if not 0 <= response < len(question["risposte"]): return f"Risposta '{response}' non trovata per la domanda {idx + 1}", 400
        
        answers = question.get('risposte', {})
        answers[response]['contatore'] = answers[response].get('contatore', 0) + 1
            
    # Increment submission counter
    data["submissions"] = data.get("submissions", 0) + 1

    # Scrivi le modifiche nel file JSON
    with open(join(folder, 'feedback.json'), 'w') as json_file:
        dump(data, json_file, indent=4)

    return jsonify({'message':'Feedback aggiunto correttamente'})


if __name__ == "__main__":
    with open(env["METRICS_THRESHOLDS"], "r") as config: metrics_options:dict[str, dict] = load(config)
    for x in Strategy.__subclasses__():
        weights, thresholds = metrics_options[underscore(x.__name__)].values()
        instance = x(**weights, **thresholds)
        dict_obj = instance.__dict__
        dict_obj.pop("schema")

        strategies[underscore(x.__name__)] = instance

    app.run(port=5000)