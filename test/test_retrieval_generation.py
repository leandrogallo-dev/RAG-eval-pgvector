import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.retrieval import retrieve_hybrid
from app.services.llm import generate_answer

for q in [
    'What was the total revenue?',
    'Who won the 2022 FIFA World Cup?'
]:
    print('\n====================================')
    print('PREGUNTA:', q)
    chunks, ret_ms = retrieve_hybrid(q, top_k=3)
    answer, gen_ms = generate_answer(q, chunks)
    print(f'Tiempos -> retrieval: {ret_ms:.1f} ms | generation: {gen_ms:.1f} ms')
    print('RESPUESTA:\n', answer)
