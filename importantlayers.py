import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F

model_name = "Qwen/Qwen2.5-Coder-1.5B"
device = "cuda"

print(f"Загрузка модели {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)

# Реальный Python код для теста
python_test_code = """
import math

def complex_function(a, b):
    result = []
    for i in range(a):
        val = math.sqrt(i) + b
        if val > 10:
            result.append(val)
    return result

class Tester:
    def __init__(self, x):
        self.x = x
    def run(self):
        return self.x ** 2
"""

inputs = tokenizer(python_test_code, return_tensors="pt").to(device)

# Словарь для хранения "важности" слоев
layer_contributions = {}

def make_hook(layer_idx):
    def hook(module, input, output):
        # input[0] - это тензор до слоя, output[0] - после слоя
        hidden_in = input[0]
        hidden_out = output[0]
        
        # Считаем "расстояние" между входом и выходом. 
        # Чем меньше это число, тем меньше слой изменил данные.
        with torch.no_grad():
            # Мы измеряем косинусное сходство: 1.0 означает, что данные идентичны
            cos_sim = F.cosine_similarity(hidden_in.flatten(), hidden_out.flatten(), dim=0)
            diff = (hidden_out - hidden_in).norm().item() / hidden_in.norm().item()
            
            if layer_idx not in layer_contributions:
                layer_contributions[layer_idx] = []
            layer_contributions[layer_idx].append(diff)
    return hook

# Регистрируем хуки для всех слоев
hooks = []
for i, layer in enumerate(model.model.layers):
    hooks.append(layer.register_forward_hook(make_hook(i)))

print("Прогон данных через модель...")
with torch.no_grad():
    model(**inputs)

# Снимаем хуки
for h in hooks:
    h.remove()

# Обработка результатов
results = []
for idx, diffs in layer_contributions.items():
    avg_diff = sum(diffs) / len(diffs)
    results.append((idx, avg_diff))

# Сортируем: вверху самые "бесполезные" слои (которые вносят минимальный вклад)
results.sort(key=lambda x: x[1])

print("\n--- РЕЗУЛЬТАТЫ АНАЛИЗА ---")
print("Слои, которые вносят МЕНЬШЕ ВСЕГО изменений (кандидаты на удаление):")
print(f"{'ID слоя':<10} | {'Вклад (относительный)':<20}")
print("-" * 35)
for idx, score in results:
    print(f"Слой {idx:<5} | {score:.6f}")

print("\nСовет: Выбирайте 4-6 слоев из верхней части списка (с наименьшим вкладом) для удаления.")