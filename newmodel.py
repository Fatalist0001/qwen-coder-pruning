import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

model_name = "Qwen/Qwen2.5-Coder-1.5B"
save_path = "./qwen-1.5b-pruned-python"

# Слои, которые мы удаляем
layers_to_remove = [12, 13, 14, 15, 16]

print(f"Загрузка оригинальной модели {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float16, 
    device_map="cpu",
    trust_remote_code=True
)

# 1. Индексы слоев
total_layers = len(model.model.layers)
layers_to_keep = [i for i in range(total_layers) if i not in layers_to_remove]
new_num_layers = len(layers_to_keep)

# 2. Создаем новый список слоев
new_layers = torch.nn.ModuleList([model.model.layers[i] for i in layers_to_keep])

# --- ВАЖНОЕ ИСПРАВЛЕНИЕ: ПЕРЕНАЗНАЧАЕМ ИНДЕКСЫ ---
for i, layer in enumerate(new_layers):
    layer.layer_idx = i  # Устанавливаем новый индекс для слоя
    # Также нужно обновить индекс внутри блока внимания (Self Attention)
    if hasattr(layer, "self_attn"):
        layer.self_attn.layer_idx = i

# Подменяем слои в модели
model.model.layers = new_layers

# 3. Обновляем конфиг
model.config.num_hidden_layers = new_num_layers

# Исправляем списки в конфиге (layer_types и прочие)
for key, value in model.config.__dict__.items():
    if isinstance(value, list) and len(value) == total_layers:
        print(f"Исправляем параметр конфига: {key}")
        setattr(model.config, key, [value[i] for i in layers_to_keep])

# 4. Сохраняем
if not os.path.exists(save_path):
    os.makedirs(save_path)

print(f"Сохранение в {save_path}...")
model.save_pretrained(save_path, safe_serialization=True)
tokenizer.save_pretrained(save_path)

print("\n--- ПРОВЕРКА НА GPU ---")
model.to("cuda")
# Важно: используем use_cache=True, чтобы проверить работу KV-кеша
prompt = "def hello_world():\n    print(\"Hello"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

try:
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=20, 
            do_sample=False, 
            use_cache=True # Проверяем то, на чем упало в прошлый раз
        )
    print("Результат генерации:")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
except Exception as e:
    print(f"Ошибка при тесте: {e}")