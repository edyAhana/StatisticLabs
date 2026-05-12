import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stat

# ТВОЙ словарь (НЕ МЕНЯЕМ)
distributions = {
    "Normal N(0,1)" : lambda n : stat.norm(loc=0, scale=1).rvs(size=n),
    "Cauchy C(0,1)" : lambda n : stat.cauchy(loc=0, scale=1).rvs(size=n),
    "Laplace L(0, 1/√2)" : lambda n : stat.laplace(loc=0, scale=1/np.sqrt(2)).rvs(size=n),
    "Poisson P(k,5)" : lambda n : stat.poisson(mu=10).rvs(size=n),
    "Uniform U(-√3, √3)" : lambda n : stat.uniform(loc=-np.sqrt(3), scale=2*np.sqrt(3)).rvs(size=n)
}

# Теоретические функции
theoretical_cdf = {
    "Normal N(0,1)": lambda x: stat.norm.cdf(x),
    "Cauchy C(0,1)": lambda x: stat.cauchy.cdf(x),
    "Laplace L(0, 1/√2)": lambda x: stat.laplace(loc=0, scale=1/np.sqrt(2)).cdf(x),
    "Poisson P(k,5)": lambda x: stat.poisson(mu=10).cdf(x),
    "Uniform U(-√3, √3)": lambda x: stat.uniform(loc=-np.sqrt(3), scale=2*np.sqrt(3)).cdf(x)
}

theoretical_pdf = {
    "Normal N(0,1)": lambda x: stat.norm.pdf(x),
    "Cauchy C(0,1)": lambda x: stat.cauchy.pdf(x),
    "Laplace L(0, 1/√2)": lambda x: stat.laplace(loc=0, scale=1/np.sqrt(2)).pdf(x),
    "Poisson P(k,5)": lambda x: stat.poisson(mu=10).pmf(np.round(x)),
    "Uniform U(-√3, √3)": lambda x: stat.uniform(loc=-np.sqrt(3), scale=2*np.sqrt(3)).pdf(x)
}

sample_sizes = [20, 60, 100]

for name, generator in distributions.items():
    for n in sample_sizes:
        sample = np.sort(generator(n))

        x = []
        if "Poisson" in name:
            x = np.linspace(6, 15, 500)
        else:
            x = np.linspace(-4, 4, 500)

        plt.figure(figsize=(8, 5))
        if "Poisson" in name:
            plt.xlim(6,15)

        y = np.arange(1, n+1) / n
        plt.step(sample, y, where='post', label="ЭФР")

        plt.plot(x, theoretical_cdf[name](x), 'r', label="Теоретическая CDF")

        plt.title(f"{name}, n={n} — ЭФР")
        plt.legend()
        plt.grid()
        plt.show()

        plt.figure(figsize=(8, 5))

        # plt.hist(sample, bins='auto', density=True, alpha=0.5, label="Гистограмма")

        # if "Poisson" not in name:
        kde = stat.gaussian_kde(sample)
        plt.plot(x, kde(x), label="KDE")

        
        plt.plot(x, theoretical_pdf[name](x), 'r', label="Теоретическая плотность")

        plt.title(f"{name}, n={n} — Плотность")
        plt.legend()
        plt.grid()
        plt.show()