import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-Coder-1.5B"

print(f"Начинаю загрузку модели {model_name}...")

# Загрузка токенизатора
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Загрузка модели сразу на GPU
# torch_dtype="auto" выберет bfloat16 или float16, что экономит память
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="cuda" 
)

print("-" * 30)
print(f"Модель успешно загружена на устройство: {model.device}")

# Проверка выделенной памяти
if torch.cuda.is_available():
    vram_used = torch.cuda.memory_allocated() / 1024**3
    print(f"Занято видеопамяти: {vram_used:.2f} GB")

# Тестовая генерация для проверки
prompt = "def fibonacci(n):"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=20)

print("-" * 30)
print("Тестовый вывод (код):")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))