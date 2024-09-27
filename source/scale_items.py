from utils import counter_interruption, calculate_speaking_time, avg_response_length
from abc import ABCMeta, abstractmethod
from sorcery import dict_of
from inflection import underscore

class StrategyMeta(ABCMeta):
    """
    A metaclass that tracks all strategy subclasses and stores them in a dictionary.
    Inherits from ABCMeta to be compatible with abstract base classes.
    """
    strategies = {}

    def __new__(cls, name, bases, attrs):
        new_class = super().__new__(cls, name, bases, attrs)
        if not new_class.__abstractmethods__:
            key = underscore(new_class.__name__)
            StrategyMeta.strategies[key] = new_class
        return new_class

    @classmethod
    def get_strategy(cls, strategy_name):
        """
        Retrieve the strategy class from the registered strategies.
        """
        strategy = cls.strategies.get(strategy_name)
        if not strategy:
            raise ValueError(f"Strategy {strategy_name} not found.")
        return strategy


class Strategy(metaclass=StrategyMeta):
    """
    Abstract base class for strategies.
    This class uses StrategyMeta as its metaclass.
    """
    @abstractmethod
    def execute(self, segments:list[any], 
                speaker_1:str, speaker_2:str, **thresholds) -> tuple[int, dict]:
        pass

# Concrete Strategies
class Logorrhea(Strategy):

    def execute(self, segments:list[any], speaker_1:str, speaker_2:str,
                interruptions_weight:float,response_length_weight:float, 
                max_value_avg_response_length:int, min_value_avg_response_length:int) -> tuple[int, dict]:

        normalize_interruption_score, question_count, interruption_count = counter_interruption(segments, speaker_1, speaker_2)
        speaking_time_patient = calculate_speaking_time(segments, speaker_2)   
        avg_respons_length = avg_response_length(segments, speaker_2)

        normalize_avg_respons_length = (avg_respons_length - min_value_avg_response_length) / (max_value_avg_response_length - min_value_avg_response_length)
        final_score = (interruptions_weight * normalize_interruption_score) + (response_length_weight * normalize_avg_respons_length)


        intermediate_score = final_score * 4
        final_score = 4 if intermediate_score > 4 else round(intermediate_score)

        return final_score, dict_of(question_count, interruption_count, avg_respons_length, speaking_time_patient)