import torch

from src.model import load_v5_checkpoint, count_parameters

CHECKPOINT_PATH = "models/neural_network_real_data/best_model.pth"

model, checkpoint = load_v5_checkpoint(CHECKPOINT_PATH, "cpu")

print("Архитектура:", checkpoint["config"]["architecture"])
print("Количество параметров:", count_parameters(model))
print("Модель успешно загружена!")

num_features = len(checkpoint["numeric_features"])
category_sizes = checkpoint["category_sizes"]
cat_features = checkpoint["categorical_features"]

x_num = torch.randn(4, num_features)

x_cat = torch.stack([
    torch.randint(0, category_sizes[name], (4,))
    for name in cat_features
], dim=1)

with torch.no_grad():
    predictions = model(x_num, x_cat)

print("Размерность прогноза:", predictions.shape)
print("Прогнозы:", predictions.flatten().tolist())
