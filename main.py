import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stat

distributions = {
    "Normal N(0,1)" : lambda n : stat.norm(loc=0, scale=1).rvs(size=n),
    "Cauchy C(0,1)" : lambda n : stat.cauchy(loc=0, scale=1).rvs(size=n),
    "Laplace L(0, 1/√2)" : lambda n : stat.laplace(loc=0, scale=1/np.sqrt(2)).rvs(size=n),
    "Poisson P(k,5)" : lambda n : stat.poisson(mu=5).rvs(size=n),
    "Uniform U(-√3, √3)" : lambda n : stat.uniform(loc=-np.sqrt(3), scale=2*np.sqrt(3)).rvs(size=n)
}

sizes = [20, 100]

# отдельно задаём
plot_trials = 10       # для графиков (мало)
estimate_trials = 1000  # для статистики (много)


def compute_outliers(sample):
    q1 = np.percentile(sample, 25)
    q3 = np.percentile(sample, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return sample[(sample < lower) | (sample > upper)]


def plot_boxplots_per_distribution(trials):
    for name, dist in distributions.items():
        plt.figure(figsize=(6, 6))
        
        data = []
        labels = []
        
        for n in sizes:
            combined_sample = np.array([])
            
            for _ in range(trials):
                sample = dist(n)
                combined_sample = np.concatenate([combined_sample, sample])
            
            data.append(combined_sample)
            labels.append(f"n={n}")
        
        plt.boxplot(data, tick_labels=labels, showfliers=True)
        plt.title(f"{name} (trials={trials})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def estimate_outlier_fraction(trials):
    results = {}
    
    for name, dist in distributions.items():
        results[name] = {}
        
        for n in sizes:
            fractions = []
            
            for _ in range(trials):
                sample = dist(n)
                outliers = compute_outliers(sample)
                fractions.append(len(outliers) / n)
            
            results[name][n] = np.mean(fractions)
    
    return results


def main():
    # 📊 графики (мало повторов)
    plot_boxplots_per_distribution(trials=plot_trials)
    
    # 📈 оценка (много повторов)
    results = estimate_outlier_fraction(trials=estimate_trials)
    
    print("\n=== Средняя доля выбросов ===")
    for name in results:
        for n in sizes:
            value = results[name][n]
            print(f"{name}, n={n}: {value:.4f} ({value*100:.2f}%)")
        print()


if __name__ == '__main__':
    main()