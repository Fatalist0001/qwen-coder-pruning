import torch
import time
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# Путь к вашей обрезанной модели
model_path = "./qwen-1.5b-pruned-python"
device = "cuda"

print(f"Загрузка модели из {model_path}...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    torch_dtype=torch.float16, 
    device_map=device
)

# Список тестовых сценариев (от простых к сложным)
test_prompts = [
    "def factorial(n):",
    "def find_max(numbers):",
    "import json\ndef parse_config(config_str):",
    "class DatabaseConnector:",
    "# Quick sort implementation\ndef quick_sort(arr):",
    "def filter_even_numbers(l):"
]

results_file = "benchmark_results.txt"

def run_test():
    with open(results_file, "w", encoding="utf-8") as f:
        f.write(f"Benchmark for pruned model: {model_path}\n")
        f.write("="*50 + "\n\n")
        
        for i, prompt in enumerate(test_prompts):
            print(f"Тест {i+1}/{len(test_prompts)}...")
            
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            input_len = inputs["input_ids"].shape[1]
            
            # Замеряем время
            start_time = time.time()
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=64,
                    do_sample=True,      # Включаем сэмплирование, чтобы было меньше повторов
                    temperature=0.7,     # Добавляем немного вариативности
                    top_p=0.9,
                    repetition_penalty=1.1, # Штраф за повторы
                    pad_token_id=tokenizer.eos_token_id
                )
            
            end_time = time.time()
            
            # Считаем метрики
            generated_tokens = outputs[0][input_len:]
            num_tokens = len(generated_tokens)
            duration = end_time - start_time
            tps = num_tokens / duration if duration > 0 else 0
            
            decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Записываем в файл
            result_block = (
                f"TEST {i+1}\n"
                f"Prompt: {prompt}\n"
                f"Time: {duration:.2f}s | Speed: {tps:.2f} tokens/sec\n"
                f"Generated Output:\n{'-'*20}\n{decoded_output}\n{'-'*20}\n\n"
            )
            f.write(result_block)
            
    print(f"Готово! Результаты сохранены в {results_file}")

if __name__ == "__main__":
    run_test()