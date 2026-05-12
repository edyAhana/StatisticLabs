import numpy as np
from scipy import stats

def get_stats(data, confidence=0.95):
    n = len(data)
    mean = np.mean(data)
    var = np.var(data, ddof=1)
    alpha = 1 - confidence
    
    # Доверительный интервал для m (t-распределение)
    t_crit = stats.t.ppf(1 - alpha/2, n - 1)
    m_error = t_crit * (np.sqrt(var) / np.sqrt(n))
    m_interval = (mean - m_error, mean + m_error)
    
    # Доверительный интервал для sigma^2 (chi2-распределение)
    chi2_low = stats.chi2.ppf(1 - alpha/2, n - 1)
    chi2_high = stats.chi2.ppf(alpha/2, n - 1)
    var_interval = ((n - 1) * var / chi2_low, (n - 1) * var / chi2_high)
    
    return mean, m_interval, var, var_interval

# 1. Генерация выборок
np.random.seed(42)
n1, n2 = 20, 100
sample1 = np.random.normal(0, 1, n1)
sample2 = np.random.normal(0, 1, n2)

# 2. Расчет характеристик
res1 = get_stats(sample1)
res2 = get_stats(sample2)

# Вывод таблицы (4.1 Доверительные интервалы)
print("4.1 Доверительные интервалы\n")
header = f"{'Размер n':<10} | {'m (Выборочное)':<15} | {'m (Дов. интервал)':<22} | {'s^2 (Выборочное)':<15} | {'s^2 (Дов. интервал)':<22}"
print(header)
print("-" * len(header))

for n, res in zip([n1, n2], [res1, res2]):
    m, m_int, v, v_int = res
    print(f"{n:<10} | {m:>15.2f} | ({m_int[0]:>6.2f}, {m_int[1]:>5.2f})    | {v:>15.2f} | ({v_int[0]:>6.2f}, {v_int[1]:>5.2f})")

print(f"\nТаблица 1: Расчёт доверительных интервалов для m и σ² с доверительной вероятностью γ = 0.95")

# 3. Тест Фишера (4.2 Тест Фишера)
print("\n4.2 Тест Фишера\n")
s1_2 = np.var(sample1, ddof=1)
s2_2 = np.var(sample2, ddof=1)
F = s1_2 / s2_2
alpha = 0.05
# Квантиль для двустороннего теста (как в примере 1 - alpha/2)
F_crit = stats.f.ppf(1 - alpha/2, n1 - 1, n2 - 1)

print(f"Было получено значение F = s₁²/s₂² = {F:.2f}.")
print(f"Так же, был посчитан F_{{1-0.05/2}}({n1-1}, {n2-1}) = {F_crit:.2f}.")

status = "не отвергается" if F < F_crit else "отвергается"
sign = "<" if F < F_crit else ">"
print(f"Гипотеза σ₁² = σ₂² {status}, так как F = {F:.2f} {sign} {F_crit:.2f} = F_{{1-0.05/2}}({n1-1}, {n2-1})")