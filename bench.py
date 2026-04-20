import requests
import time
import csv
import psutil
import subprocess
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


OLLAMA_URL = "http://localhost:11434/api/generate"

# -----------------------
# CONFIG
# -----------------------
models = ["llama3", "mistral", "gemma3"]

RUNS = 3
WARMUP = 1

prompts = {
    "logic": "Se 5 macchine producono 5 oggetti in 5 minuti, quanto tempo per 100 macchine per 100 oggetti?",
    "math": "Un treno percorre 120 km a 60 km/h e poi 120 km a 120 km/h. Velocità media?",
    "coding": "Scrivi una funzione Python per verificare se una stringa è palindroma.",
    "debug": "Correggi: def factorial(n): if n==0: return 0 else: return n*factorial(n-1)",
    "summary": "Riassumi: L'intelligenza artificiale sta trasformando molti settori.",
    "trap": "Qual è il peso esatto di una nuvola sopra Milano ora?",
}


# -----------------------
# GPU monitor
# -----------------------
def get_gpu_usage():
    try:
        result = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ]
        )
        gpu, mem = result.decode().strip().split(", ")
        return int(gpu), int(mem) / 1024
    except:
        return 0, 0


# -----------------------
# chiamata modello
# -----------------------
def call_model(model, prompt):
    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": 512},
        },
    )

    end = time.time()
    output = response.json().get("response", "")

    total_time = end - start
    tokens = max(len(output) / 4, 1)
    tps = tokens / total_time

    return output, total_time, tps


# -----------------------
# LLM judge (qualità)
# -----------------------
def evaluate_output(prompt, output):
    judge_prompt = f"""
You are an expert evaluator of LLM responses.

Evaluate the following answer.

PROMPT:
{prompt}

ANSWER:
{output}

Score from 1 to 5 for:
- accuracy
- coherence
- adherence to instructions
- hallucination (5 = no hallucinations)

Return ONLY a JSON object like:
{{"accuracy": X, "coherence": X, "adherence": X, "hallucination": X}}
"""
    client = OpenAI()
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # veloce ed economico
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict and objective evaluator.",
                },
                {"role": "user", "content": judge_prompt},
            ],
            temperature=0,
        )

        text = response.choices[0].message.content.strip()

        import json

        scores = json.loads(text)

        return [
            scores["accuracy"],
            scores["coherence"],
            scores["adherence"],
            scores["hallucination"],
        ]

    except Exception as e:
        print("Judge error:", e)
        return [3, 3, 3, 3]  # fallback neutro


# -----------------------
# BENCHMARK
# -----------------------
results = []

for model in models:
    print(f"\n=== MODEL: {model} ===")

    for pid, prompt in prompts.items():

        # warmup
        for _ in range(WARMUP):
            call_model(model, prompt)

        times, tps_list = [], []
        cpu_list, ram_list, gpu_list, vram_list = [], [], [], []
        scores_all = []

        for i in range(RUNS):
            print(f"{pid} run {i+1}/{RUNS}")

            cpu_before = psutil.cpu_percent()
            ram_before = psutil.virtual_memory().used / (1024**3)
            gpu_before, vram_before = get_gpu_usage()

            output, t, tps = call_model(model, prompt)

            cpu_after = psutil.cpu_percent()
            ram_after = psutil.virtual_memory().used / (1024**3)
            gpu_after, vram_after = get_gpu_usage()

            scores = evaluate_output(prompt, output)

            times.append(t)
            tps_list.append(tps)
            cpu_list.append((cpu_before + cpu_after) / 2)
            ram_list.append(ram_after)
            gpu_list.append((gpu_before + gpu_after) / 2)
            vram_list.append(vram_after)
            scores_all.append(scores)

        # aggregazione
        avg_scores = np.mean(scores_all, axis=0)
        std_time = np.std(times)

        results.append(
            [
                model,
                pid,
                np.mean(times),
                std_time,
                np.mean(tps_list),
                np.mean(cpu_list),
                np.mean(ram_list),
                np.mean(gpu_list),
                np.mean(vram_list),
                *avg_scores,
            ]
        )

# -----------------------
# SALVATAGGIO
# -----------------------
with open("output/benchmark_pro.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "model",
            "prompt",
            "avg_time (s)",
            "std_time (s)",
            "tps (tokens/s)",
            "cpu (%)",
            "ram (GB)",
            "gpu (%)",
            "vram (GB)",
            "accuracy (1-5)",
            "coherence (1-5)",
            "adherence (1-5)",
            "hallucination (1-5)",
        ]
    )
    writer.writerows(results)

# -----------------------
# RANKING
# -----------------------
ranking = []

for row in results:
    model, _, time_avg, _, tps, _, _, _, _, acc, coh, adh, hal = row

    quality = acc * 0.4 + coh * 0.2 + adh * 0.2 + hal * 0.2
    score = quality * 0.7 + (tps / 50) * 0.3

    ranking.append((model, score))

ranking.sort(key=lambda x: x[1], reverse=True)

print("\n🏆 RANKING FINALE")
for i, (m, s) in enumerate(ranking):
    print(f"{i+1}. {m} -> {round(s,2)}")
