from flask import Flask, request, jsonify, render_template
from inflection import underscore
from scale_items import Strategy
from os.path import join
from pathlib import Path
from dotenv import dotenv_values
from json import loads, load, dump

app = Flask(__name__, template_folder="../templates")

env = dotenv_values()
with open("tests/resources/test_transcription_1.json", "r") as fp: segments = load(fp)
with open(env["METRICS_THRESHOLDS"], "r") as config: thresholds:dict[str, dict] = load(config) 
strategies = {}

@app.route("/init", methods = ["GET"])
def initialize():
    return jsonify(strategies)

@app.route("/modify_thresholds", methods = ["POST"] )
def modify_thresholds():
    data = request.json
    strategy:Strategy = strategies[data["item"]]
    weights, thresholds = data["thresholds"].values()

    strategy.setValues(weights, thresholds)
    with open(env["METRICS_THRESHOLDS"], "w") as file: dump(thresholds, file, indent=5)

    return {"message": "thresholds have been modified"}, 200

@app.route("/compute_item", methods = ["POST"] )
def compute_scale_item():
    strategy:Strategy = strategies.get(request.json["item"]) 
    result = strategy.execute(segments, "CLINICIAN", "PATIENT")  

    return jsonify(result)

@app.route("/generate_report", methods = ["POST"] )
def generate_report():

    strategy = request.json["item"]
    path_to_file = Path(join(env["REPORT_TEMPLATES"], f'{strategy}.html')).as_posix()
    response = compute_scale_item()

    if response.status_code != 200 : return response
    score, byproducts = loads(response.data)

    return render_template(path_to_file, score=score, **byproducts)

@app.route("/add_feedback", methods = ["POST"] )
def feedback_addition():
    pass

if __name__ == "__main__":
    for x in Strategy.__subclasses__():
        with open(env["METRICS_THRESHOLDS"], "r") as config: metrics_options:dict[str, dict] = load(config) 
        weights, thresholds = metrics_options[underscore(x.__name__)].values()
        instance = x(**weights, **thresholds)
        dict_obj = instance.__dict__
        dict_obj.pop("schema")

        strategies[underscore(x.__name__)] = dict_obj
    app.run(port=5000)