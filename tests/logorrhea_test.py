from scale_items import Logorrhea
from pytest import mark, fixture, raises
from json import load

#################### CATEGORY PARTITION PARAMETERS #########################
# segments - Whisper transcription segments (constant)
# weights - R^2 space parameter containing all possible combinations of (interruptions_weight, response_length_weight)
# min_value_avg_response_length - minimum average of the patient spoken time
# max_value_avg_response_length - maximum average of the patient spoken time 
###################### CATEGORY PARTITION CHOICES ##########################
# 
# min_value_avg_response_length -> ranges: negative (error), [50 - 80] words, [0 - 50] words
# max_value_avg_response_length -> ranges: negative (error), [0 - 50] words, [50 - 80] words
# weights -> sum_of_weights: w1 + w2 = 1, w1 + w2 != 1 (error) 
#
# property for min_value_avg_response_length.[50 - 80] -> range_check
# constraint for max_value_avg_response_length.[0 - 50]: if range_check == True
############################ TEST FRAMES ####################################
# TF1 : negative, [0-50], sum = 1
# TF2 : [50-80],  [0-50], sum = 1
# TF3 : [50-80],  [50-80], sum = 1
# TF4 : [0-50],  [50-80], sum = 1
# TF5 : [0-50], negative, sum = 1
# TF6 : [0-50], [50-80], not sum = 1

@fixture
def transcription_1():
    with open("tests/resources/test_transcription_1.json", "r") as fp:
        return load(fp)
    
def test_01 ():
    with raises(ValueError):
        Logorrhea(0.5, 0.5, -1, 50)

def test_02 ():
    with raises(ValueError):
        Logorrhea(0.5, 0.5, 50, 40)

def test_03 (transcription_1):
    segments = transcription_1
    scale_item = Logorrhea(0.5, 0.5, 25, 80)

    result = scale_item.execute(segments, "CLINICIAN", "PATIENT")
    assert result[0] == 0

def test_04 (transcription_1):
    segments = transcription_1
    scale_item = Logorrhea(0.5, 0.5, 0, 80)

    result = scale_item.execute(segments, "CLINICIAN", "PATIENT")
    assert result[0] == 1


def test_05 ():
    with raises(ValueError):
        Logorrhea(0.5, 0.5, 25, -5)

def test_06 ():
    with raises(ValueError):
        Logorrhea(0.5, 0.4, 50, 80)