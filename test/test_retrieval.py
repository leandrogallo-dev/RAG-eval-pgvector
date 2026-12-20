import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.retrieval import retrieve_vector, retrieve_hybrid

q = 'What was the total revenue?'
print('=== VECTOR ===')
res_v, ms_v = retrieve_vector(q, top_k=3)
print(f'Latencia: {ms_v:.1f} ms')
for r in res_v:
    print(f'  [{r["id"]}] {r["ticker"]} | score={r["score"]:.4f} | {r["content"][:80]}...')

print('\n=== HYBRID (RRF) ===')
res_h, ms_h = retrieve_hybrid(q, top_k=3)
print(f'Latencia: {ms_h:.1f} ms')
for r in res_h:
    print(f'  [{r["id"]}] {r["ticker"]} | score={r["score"]:.4f} | {r["content"][:80]}...')