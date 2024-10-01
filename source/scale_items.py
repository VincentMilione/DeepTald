from sentence_transformers import SentenceTransformer
from torch import nn, tensor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics.pairwise import cosine_similarity
from utils import *
from abc import ABC, abstractmethod
from cerberus import Validator
from sorcery import dict_of
from inflection import underscore
from json import load
from schemas import *

class Strategy(ABC):

    """
    Abstract base class for strategies.
    """
    def __init__(self, schema, weights:dict, thresholds:dict) -> None:
        self.schema = Validator(schema)
        self.weights = {}
        self.thresholds = {}

        self.setValues(weights, thresholds)
        
    def execute(self, segments:list[any], 
                speaker_1:str, speaker_2:str):
        if segments is None: raise ValueError("segments cannot be None")
        if len(segments) == 0: raise ValueError("segments cannot be Empty")
        if not speaker_1 or not speaker_2: raise ValueError("speakers must be defined")

        return self._execute_impl(segments, speaker_1, speaker_2)

    def setValues(self, weights:dict, thresholds:dict):
        data = dict_of(weights, thresholds)
        if not self.schema.validate(data): 
            raise ValueError(f"Validation failed: {self.schema.errors}, given are inamissable")
        
        self.weights = weights
        self.thresholds = thresholds

    @abstractmethod
    def _execute_impl(self, segments:list[any], 
                speaker_1:str, speaker_2:str) -> tuple[int, dict]:
        pass

# Concrete Strategies
class Logorrhea(Strategy):

    def __init__(self, interruptions_weight:float, response_length_weight:float, 
                 min_value_avg_response_length:int, max_value_avg_response_length:int) -> None:

        weights = dict_of(interruptions_weight, response_length_weight)
        thresholds = dict_of(min_value_avg_response_length, max_value_avg_response_length)
        super().__init__(logorrea_schema, weights, thresholds)

    def _execute_impl(self, segments:list[any], speaker_1:str, speaker_2:str) -> tuple[int, dict]:
        interruptions_weight, response_length_weight = self.weights.values()
        min_value_avg_response_length, max_value_avg_response_length = self.thresholds.values()

        normalize_interruption_score, question_count, interruption_count = counter_interruption(segments, speaker_1, speaker_2)
        speaking_time_patient = calculate_speaking_time(segments, speaker_2)
        speaking_time_doctor = calculate_speaking_time(segments, speaker_1)   
        avg_respons_length = avg_response_length(segments, speaker_2)

        normalize_avg_respons_length = (avg_respons_length - min_value_avg_response_length) / (max_value_avg_response_length - min_value_avg_response_length)
        final_score = (interruptions_weight * normalize_interruption_score) + (response_length_weight * normalize_avg_respons_length)

        intermediate_score = final_score * 4
        final_score = 4 if intermediate_score > 4 else round(intermediate_score)

        return final_score, dict_of(question_count, interruption_count, avg_respons_length, speaking_time_patient, speaking_time_doctor)

class SlowedThinking(Strategy):
    def __init__(self, pause_time_weight:float, response_time_weight:float, 
                 min_value_response_time:int, max_value_response_time:int) -> None:
        weights = dict_of(pause_time_weight, response_time_weight)
        thresholds = dict_of(min_value_response_time, max_value_response_time)
        super().__init__(slowed_thinking_schema, weights, thresholds)
    
    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        pause_time_weight, response_time_weight = self.weights.values()
        min_value_response_time, max_value_response_time = self.thresholds.values()

        interruption_score, question_count, interruption_count = counter_interruption(segments, speaker_1, speaker_2)
        pause_between_words = pause_time_between_words(segments, speaker_2)
        time_response = response_time(segments, speaker_1, speaker_2)
        speaking_time_patient = calculate_speaking_time(segments, speaker_2)
        speaking_time_doctor = calculate_speaking_time(segments, speaker_2)


        #Percentuale di pause nei segmenti di parlato rispetto al discorso totale del paziente
        normmalized_score_pause = pause_between_words / speaking_time_patient
        normalized_time_response = (time_response - min_value_response_time) / (max_value_response_time - min_value_response_time)

        final_score = (pause_time_weight * normmalized_score_pause) + (response_time_weight * normalized_time_response)
        intermediate_score = final_score * 4
        score = 4 if intermediate_score > 4 else round(intermediate_score)

        return score, dict_of(question_count, pause_between_words, time_response, speaking_time_patient, speaking_time_doctor)

class LossOfThought(Strategy):
    def __init__(self, pause_threshold:float, min_num_pause:int, max_num_pause:int) -> None:
        thresholds = dict_of(pause_threshold, min_num_pause, max_num_pause)
        super().__init__(loss_of_thought_schema, {}, thresholds)
    
    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        pause_threshold, min_num_pause, max_num_pause = self.thresholds.values()
        segmenti_paziente = [obj["words"] for obj in segments if obj ["speaker"] == speaker_2] 
        identified = []
        counter = 0 

        for words in segmenti_paziente:
            if not words: continue

            word_iter = words.__iter__()
            parola = word_iter.__next__()
            inital_time = parola["end"]

            for parola_new in word_iter:
                start_time = parola_new["start"]
                end_time = parola_new["end"]

                if start_time - inital_time > pause_threshold: 
                    counter = counter + 1
                    identified.append({"segment": sum(words), "word": parola_new})
                inital_time = end_time

        norm_score = round((counter - min_num_pause) / (max_num_pause - min_num_pause) * 4)
        score = 4 if norm_score > 4 else 0 if norm_score < 0 else norm_score

        return score, dict_of(identified)

class NarrowThinking(Strategy):
    def __init__(self) -> None:
        super().__init__(narrow_thinking_schema, {}, {})
    
    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        threshold = 0.3
        pairs_genertor = ((segments[i], segments[i+1]) for i in range(len(segments) - 1))
        model = SentenceTransformer('efederici/sentence-BERTino')

        # inizializzazione delle variabili per il conteggio degli argomenti
        counter:int = 0
        counter_question:int = 1
        topics_dict = {(speaker_1, segments[0]["text"]): [segments[0]["text"]]}

        # ricerca delle coppie di frasi simili
        for previous_el, current_el in pairs_genertor:
            # confronto la frase corrente con la successiva
            last_topic = list(topics_dict.keys())[-1][-1]
            current_speaker = current_el["speaker"]
            current_clean_el = current_el["text"]
            previous_clean_el = previous_el["text"]
            counter_question = counter_question + 1 if current_speaker == speaker_1 else counter_question


            sentence_embedding_current = model.encode([current_clean_el])
            similarity_to_last_topic = cosine_similarity(sentence_embedding_current, model.encode([last_topic]))[0][0]
            similarity = cosine_similarity(sentence_embedding_current, model.encode([previous_clean_el]))[0][0]

            if (similarity >= threshold or similarity_to_last_topic >= threshold) and previous_clean_el in last_topic:
                # se la similarità supera la soglia, aggiungo la frase corrente alla lista del topic corrispondente
                new_sentence_embedding = model.encode([current_clean_el])
                keys_list = list(topics_dict.keys())

                for initiator, key  in keys_list:
                    similarity = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]

                    if similarity >= threshold: topics_dict[(initiator, key)].append(current_clean_el)
            else:
                # se la similarità è inferiore alla soglia, cerco prima se la frase corrente appartiene ad un topic esistente
                related = False
                referenced_topic_initiator = None
                key_list = list(topics_dict.keys())
                keys_gen = ((initiator, key) for (initiator, key) in key_list if not related)
                new_sentence_embedding = model.encode([current_clean_el])

                for initiator, key in keys_gen:

                    similarity = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]

                    if similarity >= threshold:
                        # se la frase corrente appartiene ad un topic esistente, la aggiungo alla lista del topic
                        topics_dict[(initiator, key)].append(current_clean_el )
                        referenced_topic_initiator = initiator
                        related = True

                # se la frase corrente non appartiene ad alcun topic esistente, creo un nuovo topic con la frase come chiave
                if not related: topics_dict[(current_speaker, current_clean_el)] = [current_clean_el]; referenced_topic_initiator = current_speaker
                # se il topic su cui ritorna il paziente è generato da lui allora incrementa il contatore
                counter = counter + 1 if referenced_topic_initiator and referenced_topic_initiator == speaker_2 else counter
        
        if counter_question == 1: raise RuntimeError("conversation is too small to evaluate")
        score = (counter) / (counter_question - 1)
        normalized_score = round(score * 4)

        score = 4 if normalized_score > 4 else normalized_score

        return score, dict_of( counter_question, topics_dict, counter )

class Perseverance(Strategy): 
    
    def __init__(self) -> None:
        super().__init__(perseverance_schema, {}, {})

    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        corpus_cleaned = [segment["text"] for segment in segments]
        similarity_threshold = 0.3

        model = SentenceTransformer('efederici/sentence-BERTino')
        sentence_embeddings = model.encode(corpus_cleaned)


        # inizializzazione delle variabili per il conteggio degli argomenti
        counter = 0
        topics_dict = {}
        counter_question = 0
        topics_dict = {corpus_cleaned[0]: [corpus_cleaned[0]]}

        # ricerca delle coppie di frasi simili
        for i in range(len(corpus_cleaned) - 1):
            #print(corpus[i] + '-' + corpus[i+1])
            # confronto la frase corrente con la successiva

            if segments[i]["speaker"] == speaker_1:
                counter_question += 1

            similarity = cosine_similarity([sentence_embeddings[i]], [sentence_embeddings[i+1]])[0][0]
            #print('1:',corpus_cleaned[i],'2:',corpus_cleaned[i+1],'Simil: ',similarity)

            last_topic = list(topics_dict.keys())[-1]
            #last_topic_sentences = topics_dict[last_topic]

            sentence_embedding_current = model.encode([corpus_cleaned[i+1]])

            similarity_1 = cosine_similarity(sentence_embedding_current, model.encode([last_topic]))[0][0]

            #print('1*:',corpus_cleaned[i+1],'2*:',last_topic,'Simil*: ',similarity_1)

            if similarity >= similarity_threshold or similarity_1 >= similarity_threshold:
                # se la similarità supera la soglia, aggiungo la frase corrente alla lista del topic corrispondente
                new_sentence_embedding = model.encode([corpus_cleaned[i+1]])
                keys_list = list(topics_dict.keys())
                for key in keys_list:
                    similarity = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]

                    if similarity >= similarity_threshold:
                        topics_dict[key].append(corpus_cleaned[i+1])

            else:
                # se la similarità è inferiore alla soglia, cerco prima se la frase corrente appartiene ad un topic esistente
                new_sentence_embedding = model.encode([corpus_cleaned[i+1]])
                #print('Sono nell\'else', corpus[i+1])
                keys_list = list(topics_dict.keys())
                for key in keys_list:

                    similarity = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]
                    #print("Frase 1:",corpus_cleaned[i+1]," Frase 2:",key," Similarity:",similarity)


                    if similarity >= similarity_threshold:
                        # se la frase corrente appartiene ad un topic esistente, la aggiungo alla lista del topic ed incremento il counter per indicare che c'è stata perseveranza (ritorno ad un argomento trattato in precedenza)

                        #print("Faccio l'append della frase", corpus[i+1])
                        topics_dict[key].append(corpus_cleaned[i+1] + ' ->  +1')
                        #print('Sono nell\'if dentro l\'else', corpus[i+1])
                        if segments[i + 1]["speaker"] == speaker_1: 
                            # se la frase corrente è una domanda, non la considero come ritorno al vecchio argomento
                            pass
                        else:
                            #print('Questa è la frase che incrementa il counter:', corpus_cleaned[i+1])
                            counter = counter + 1
                            #print(counter)
                            break

                    else:

                        # se la frase corrente non appartiene ad alcun topic esistente, creo un nuovo topic con la frase come chiave
                        if key == keys_list[-1]:
                            new_topic = corpus_cleaned[i+1]
                            topics_dict[new_topic] = [corpus_cleaned[i+1]]
                            #print("New topic")    
                            #print('Sono nell\'else dentro l\'if', corpus[i+1])
                        else:
                            continue
        
        if counter_question == 1: raise RuntimeError("conversation is too small to evaluate")
        final_score = (counter) / (counter_question - 1)
        intermediate_score = final_score * 4
        score = 4 if intermediate_score > 4 else round(intermediate_score)        
         
        return score, dict_of(counter_question, topics_dict, counter)

class PressureToSpeech(Strategy):
    def __init__(self, min_num_per_min:int, max_num_per_min:int) -> None:
        thresholds = dict_of(min_num_per_min, max_num_per_min)
        super().__init__(pressure_to_speech_schema, {}, thresholds)

    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        min_num_per_min, max_num_per_min = self.thresholds.values()
        #per ciascun segmento di speaker raccogli total_words_segment e total_seconds_segment
        words_and_durations = [(len(obj["words"]), (obj["end"] - obj["start"])) 
                               for obj in segments if obj ["speaker"] == speaker_2] 
        word_counts, time_counters = zip(*words_and_durations)

        word_count = sum(word_counts) #somma tutti total_words_segment -> total_words
        time_duration = sum(time_counters) #somma tutti total_seconds_segment -> total_seconds

        avg_speaker_time = round(word_count / (time_duration / 60))
        norm_score = round((avg_speaker_time - min_num_per_min) / (max_num_per_min - min_num_per_min)* 4)
        score = 4 if norm_score > 4 else 0 if norm_score < 0 else norm_score

        return score, dict_of(avg_speaker_time)

class Rumination(Strategy):
    
    def __init__(self) -> None:
        super().__init__(rumination_schema, {}, {})
    
    def _execute_impl(self, segments: list, speaker_1: str, speaker_2: str) -> tuple[int, dict]:
        
        corpus_cleaned = [segment["text"] for segment in segments]


        #metodo per la verifica del sentiment del paziente
        def verifyNegativity(sentence):
            tokenizer = AutoTokenizer.from_pretrained("neuraly/bert-base-italian-cased-sentiment")
            model = AutoModelForSequenceClassification.from_pretrained("neuraly/bert-base-italian-cased-sentiment")
            input_ids = tokenizer.encode(sentence, add_special_tokens=True)
            
            tensor_val = tensor(input_ids).long()
            tensor_val = tensor_val.unsqueeze(0)
            logits = model(tensor_val).logits
            proba = nn.functional.softmax(logits, dim=1)
            negative, neutral, positive = proba[0]

            max_value_sentiment = max(negative.item(),neutral.item(),positive.item())

            if max_value_sentiment == negative.item():
                    result = "Negative"
                    #counter_negative_sentence += 1
            elif max_value_sentiment == neutral.item():
                    result = "Neutral"
            else:
                    result = "Positive"

            return result
        
        model = SentenceTransformer('efederici/sentence-BERTino')
        sentence_embeddings = model.encode(corpus_cleaned)

        # impostazione di una soglia per la similarità
        threshold = 0.3

        # inizializzazione delle variabili per il conteggio degli argomenti
        counter = 0
        topics_dict = {}
        counter_question = 0
        #previous_counter_value = 0
        sentiment_dict = {}


        topics_dict = {corpus_cleaned[0]: [corpus_cleaned[0]]}

        sentiment_first_phrase = verifyNegativity(corpus_cleaned[0])
        sentiment_dict[corpus_cleaned[0]] = sentiment_first_phrase

        # ricerca delle coppie di frasi simili
        for i in range(len(corpus_cleaned) - 1):

            sentiment_1 = verifyNegativity(corpus_cleaned[i+1])
            sentiment_dict[corpus_cleaned[i+1]] = sentiment_1

            if segments[i]["speaker"] == speaker_1:
                counter_question += 1

            similarity = cosine_similarity([sentence_embeddings[i]], [sentence_embeddings[i+1]])[0][0]
            last_topic = list(topics_dict.keys())[-1]
            sentence_embedding_current = model.encode([corpus_cleaned[i+1]])

            similarity_1 = cosine_similarity(sentence_embedding_current, model.encode([last_topic]))[0][0]

            if similarity >= threshold or similarity_1 >= threshold: 
                # se la similarità supera la soglia, aggiungo la frase corrente alla lista del topic corrispondente
                new_sentence_embedding = model.encode([corpus_cleaned[i+1]])
                keys_list = list(topics_dict.keys())
                for key in keys_list:
                    similarity = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]

                    if similarity >= threshold:
                        topics_dict[key].append(corpus_cleaned[i+1])
                #Se ho identificato una frase che incrementa il counter e la frase subito successiva a sua volta somiglia a quella precedente, allora incremento nuovamente il counter direttamente qui        
            else:
                # se la similarità è inferiore alla soglia, cerco prima se la frase corrente appartiene ad un topic esistente
                new_sentence_embedding = model.encode([corpus_cleaned[i+1]])
                keys_list = list(topics_dict.keys())

                sentiment = verifyNegativity(corpus_cleaned[i+1])

                for key in keys_list:
                    topic_sentence = topics_dict[key][1] # Prima frase associata alla chiave
                    topic_sentence_embedding = model.encode([topic_sentence])

                    similarity_with_key = cosine_similarity(new_sentence_embedding, model.encode([key]))[0][0]
                    similarity_with_topic_sentence = cosine_similarity(new_sentence_embedding, topic_sentence_embedding)[0][0]

                    if (similarity_with_key >= threshold and sentiment == 'Negative') or (similarity_with_topic_sentence >= threshold and sentiment == 'Negative'):
                        # se la frase corrente appartiene ad un topic esistente, la aggiungo alla lista del topic ed incremento il counter per indicare che c'è stata perseveranza (ritorno ad un argomento trattato in precedenza)
                        topics_dict[key].append(corpus_cleaned[i+1] + ' ->  +1')
                        
                        if segments[i+1]["speaker"] == speaker_1: 
                            # se la frase corrente è una domanda dello SPEAKER 1 (medico), non la considero come ritorno al vecchio argomento
                            pass
                        else:
                            counter = counter + 1
                            break

                    else:

                        # se la frase corrente non appartiene ad alcun topic esistente, creo un nuovo topic con la frase come chiave
                        if key == keys_list[-1]:
                            new_topic = corpus_cleaned[i+1]
                            topics_dict[new_topic] = [corpus_cleaned[i+1]]
                        else:
                            continue
        
        if counter_question == 1: raise RuntimeError("conversation is too small to evaluate")
        final_score = (counter) / (counter_question - 1)
        intermediate_score = final_score * 4
        score = 4 if intermediate_score > 4 else round(intermediate_score)    

        return score, dict_of(counter_question, counter, topics_dict, sentiment_dict)

#class Tangentiality(Strategy):
#   pass
