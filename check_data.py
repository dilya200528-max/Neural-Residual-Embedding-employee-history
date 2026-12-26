from src.data import load_dataset, prepare_model_inputs
from src.model import load_v5_checkpoint

CHECKPOINT_PATH = "models/neural_network_real_data/best_model.pth"
DATA_PATH = "data/inference_test.csv"

_, ck = load_v5_checkpoint(CHECKPOINT_PATH, "cpu")
df = load_dataset(DATA_PATH)

X_num, X_cat, prepared_df = prepare_model_inputs(df, ck)

print("Данные успешно подготовлены!")
print("Размер датасета:", prepared_df.shape)
print("Числовые признаки:", X_num.shape)
print("Категориальные признаки:", X_cat.shape)
print("Тип числовых данных:", X_num.dtype)
print("Тип категориальных данных:", X_cat.dtype)
