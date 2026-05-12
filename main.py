import numpy as np
from scipy import stats

def perform_chi2_test(data, n, dist_name, hypothesis_num):
    # 2. Оценка параметров ММП
    mu_hat = np.mean(data)
    sigma_hat = np.std(data)
    
    # Определение количества интервалов k (как в примере таблицы)
    # Используем правило: k ≈ sqrt(n) или близкое к нему для группировки
    if n == 20:
        k = 3 if "U" in dist_name else 2
    elif n == 100:
        k = 5
    else: # n = 200
        k = 11 if "U" in dist_name else 7
        
    counts, bin_edges = np.histogram(data, bins=k)
    
    # Ожидаемые частоты для N(mu_hat, sigma_hat)
    expected_counts = []
    for i in range(len(bin_edges) - 1):
        p = stats.norm.cdf(bin_edges[i+1], loc=mu_hat, scale=sigma_hat) - \
            stats.norm.cdf(bin_edges[i], loc=mu_hat, scale=sigma_hat)
        expected_counts.append(p * n)
    
    expected_counts = np.array(expected_counts)
    # Нормировка, чтобы сумма ожидаемых частот была равна n
    expected_counts *= (n / np.sum(expected_counts))
    
    # Статистика хи-квадрат
    # В примере из задания df = k - 1
    chi2_stat, _ = stats.chisquare(f_obs=counts, f_exp=expected_counts)
    df = k - 1
    chi2_crit = stats.chi2.ppf(0.95, df)
    
    return {
        "num": hypothesis_num,
        "dist": dist_name,
        "n": n,
        "mu": mu_hat,
        "sigma": sigma_hat,
        "k": k,
        "chi2": chi2_stat,
        "df": df,
        "crit": chi2_crit
    }

# Параметры для генерации
np.random.seed(42)
sqrt3 = np.sqrt(3)

configs = [
    (100, "N(0,1)", lambda n: np.random.normal(0, 1, n)),
    (20, f"U(-√3,√3)", lambda n: np.random.uniform(-sqrt3, sqrt3, n)),
    (200, f"U(-√3,√3)", lambda n: np.random.uniform(-sqrt3, sqrt3, n)),
    (20, f"L(0,1/√2)", lambda n: np.random.laplace(0, 1/np.sqrt(2), n)),
    (200, f"L(0,1/√2)", lambda n: np.random.laplace(0, 1/np.sqrt(2), n))
]

results = []
for i, (n, name, gen_func) in enumerate(configs, 1):
    data = gen_func(n)
    results.append(perform_chi2_test(data, n, name, i))

# Вывод таблицы
print(f"{'№':<3} | {'Настоящее распр.':<15} | {'n':<4} | {'mu':<7} | {'sigma':<7} | {'k':<3} | {'chi2':<7}")
print("-" * 65)
for r in results:
    print(f"{r['num']:<3} | {r['dist']:<15} | {r['n']:<4} | {r['mu']:>7.2f} | {r['sigma']:>7.2f} | {r['k']:<3} | {r['chi2']:>7.2f}")

print("\nВыводы:")
for r in results:
    status = "не отвергается" if r['chi2'] < r['crit'] else "отвергается"
    sign = "<" if r['chi2'] < r['crit'] else ">"
    print(f"{r['num']}. χ²_0.95({r['df']}) = {r['crit']:.2f}. {r['chi2']:.2f} {sign} {r['crit']:.2f} - гипотеза {status}.")