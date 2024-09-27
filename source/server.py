from flask import Flask, request, jsonify, render_template
from scale_items import StrategyMeta
from os.path import join
from pathlib import Path
from dotenv import dotenv_values
from json import loads, load, dump

app = Flask(__name__, template_folder="../templates")

# interruptions_weight:float,response_length_weight:float, max_value_avg_response_length:int, min_value_avg_response_length:int


env = dotenv_values()
with open("tests/resources/test_transcription_1.json", "r") as fp: segments = load(fp)
with open(env["METRICS_THRESHOLDS"], "r") as config: thresholds:dict[str, dict] = load(config) 


@app.route("/init", methods = ["GET"])
def initialize():
    strategies = list(StrategyMeta.strategies.keys())
    return jsonify(strategies)

@app.route("/compute_item", methods = ["POST"] )
def compute_scale_item():
    strategy = request.json["item"]

    item_thresholds = thresholds[strategy]
    strategy_class = StrategyMeta.get_strategy(strategy)
    instance = strategy_class()

    result = instance.execute(segments, "CLINICIAN", "PATIENT", **item_thresholds)  

    return jsonify(result)

@app.route("/modify_thresholds", methods = ["POST"] )
def modify_thresholds():
    data = request.json
    strategy = data["item"]
    modified_values:dict = data["thresholds"]

    if modified_values.keys() != thresholds[strategy].keys(): return {"message": "indicated thresholds are not part of this metric"}, 422
    thresholds[strategy] = modified_values

    with open(env["METRICS_THRESHOLDS"], "w") as file: dump(thresholds, file, indent=5)

    return {"message": "thresholds have been modified"}, 200


@app.route("/generate_report", methods = ["POST"] )
def generate_report():

    strategy = request.json["item"]
    path_to_file = Path(join(env["REPORT_TEMPLATES"], f'{strategy}.html')).as_posix()
    response = compute_scale_item()

    if response.status_code != 200 : return response
    score, byproducts = loads(response.data)

    return render_template(path_to_file, score=score, **byproducts)

if __name__ == "__main__":
    app.run(port=5000)