def counter_interruption(segments, speaker_1, speaker_2):

  interruption_count = 0
  question_count = 0

  for i in range(len(segments) - 1):
      current_segment = segments[i]
      next_segment = segments[i + 1]

      current_speaker = current_segment['speaker']
      next_speaker = next_segment['speaker']

      if current_speaker == speaker_1 and next_speaker == speaker_2:
          question_count += 1

          if current_segment['end'] >= (next_segment['start'] - 0.20):
              interruption_count += 1

  # Aggiungi il controllo per l'ultimo segmento se necessario
  if segments and segments[-1]['speaker'] == speaker_1:
        question_count += 1

  interruption_score = interruption_count / question_count

  return interruption_score, question_count, interruption_count

def calculate_speaking_time(segments, speaker):

    total_speaking_time_speaker1 = 0

    for i, current_segment in enumerate(segments):
        if current_segment['speaker'] == speaker:
            start_time = current_segment['words'][0]['start']

            if i < len(segments) - 1:
                next_segment = segments[i + 1]
                end_time = next_segment['words'][0]['start']
            else:
                end_time = current_segment['words'][-1]['end']

            speaking_time = end_time - start_time
            total_speaking_time_speaker1 += speaking_time

    return total_speaking_time_speaker1

def avg_response_length(segments, speaker):
    patient_responses = 0
    segments_length = len(segments)

    for i in range(segments_length):
        current_segment = segments[i]

        if current_segment['speaker'] == speaker:
            if i == segments_length - 1 or segments[i+1]['speaker'] != speaker:
                patient_responses += 1

    total_words = sum(word["speaker"] == speaker for segment in segments for word in segment["words"])
    average_response_length = total_words / patient_responses

    return average_response_length / 10
