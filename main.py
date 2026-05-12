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

pdfs = {
    "Normal N(0,1)": lambda x: stat.norm(loc=0, scale=1).pdf(x),
    "Cauchy C(0,1)": lambda x: stat.cauchy(loc=0, scale=1).pdf(x),
    "Laplace L(0, 1/√2)": lambda x: stat.laplace(loc=0, scale=1 / np.sqrt(2)).pdf(x),
    "Uniform U(-√3, √3)": lambda x: stat.uniform(loc=-np.sqrt(3), scale=2 * np.sqrt(3)).pdf(x)
}

sizes = [10, 100, 1000]

def __main__():
    for name, func in distributions.items():
        fg, axs = plt.subplots(1, 3, figsize=(18, 7))
        indexs = (i for i in range(3))

        for size in sizes:
            sample = func(size)
            ax = axs[next(indexs)]

            # ax.hist(sample, bins="sturges", density=True, alpha=0.5, label=name)
            ax.hist(sample, bins="auto", density=True, alpha=0.5, label=name)

            if name in pdfs.keys():
                x = np.linspace(min(sample), max(sample), )
                ax.plot(x, pdfs[name](x), label=name)
            else:
                k = np.arange(0, max(sample)+1)
                y = stat.poisson.pmf(k, mu=5)
                ax.plot(k ,y , 'o-')

        plt.show()

if __name__ == "__main__":
    __main__()




