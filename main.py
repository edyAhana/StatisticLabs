import numpy as np
import scipy.stats as stat

distributions = {
    "Normal N(0,1)" : lambda n : stat.norm(loc=0, scale=1).rvs(size=n),
    "Cauchy C(0,1)" : lambda n : stat.cauchy(loc=0, scale=1).rvs(size=n),
    "Laplace L(0, 1/√2)" : lambda n : stat.laplace(loc=0, scale=1/np.sqrt(2)).rvs(size=n),
    "Poisson P(k,5)" : lambda n : stat.poisson(mu=5).rvs(size=n),
    "Uniform U(-√3, √3)" : lambda n : stat.uniform(loc=-np.sqrt(3), scale=2*np.sqrt(3)).rvs(size=n)
}

estimators = {
    "mean" : lambda sample : stat.tmean(sample),
    "median" : lambda sample : stat.scoreatpercentile(sample, 50),
    "z_R" : lambda sample : (stat.tmin(sample) + stat.tmax(sample)) / 2,
    "z_Q" : lambda sample : (stat.scoreatpercentile(sample, 25) + stat.scoreatpercentile(sample, 75)) / 2,
    "z_Tr" : lambda sample :  stat.trim_mean(sample, proportiontocut=0.1),
}

sizes = [10, 100, 1000]

experement_size = 1000


def __main__ ():
    for name, distribution in distributions.items():

        print(f"*** DISTRIBUTION : {name} ***", end="\n\n")
        for size in sizes:

            results = {name:[] for name in estimators.keys()}

            for i in range(experement_size):

                sample = distribution(size)

                for name, estimator in estimators.items():
                    results[name].append(estimator(sample))

            print(f"*** SIZE OF SAMPLE = {size} ***", end="\n\n")

            for name, res in results.items() :
                math_excp = stat.tmean(res)
                disp = stat.tmean(np.array(res)**2) - stat.tmean(res)**2
                print(f"{name} =  {math_excp:.4f} +- {np.sqrt(disp):.4f}")

            print("\n\n")
if __name__ == "__main__":
    __main__()



